// Native data-plane transport, pinned staging buffers, and wire codecs for densor.
//
// This extension implements !QQ frame I/O (GIL released for socket syscalls),
// a reusable staged host-buffer pool, zero-copy WirePayload views over tensor
// storage, and optional LZ4 / BF16 / FP8 wire conversion helpers.

#include <torch/extension.h>
#include <ATen/ATen.h>
#include <ATen/Context.h>
#include <c10/util/BFloat16.h>
#include <c10/util/Half.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <Python.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <errno.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <unistd.h>

namespace py = pybind11;

namespace densor_net {

// Custom GIL release guard. CPython abruptly terminates daemon threads during
// interpreter finalization by calling pthread_exit() from take_gil(); that
// forced unwinding passes through this destructor. Marking it noexcept(false)
// avoids std::terminate in forced unwind (pybind11's gil_scoped_release
// destructor is noexcept and aborts the process in that shutdown race).
class GilRelease {
 public:
  PyThreadState* state_;

  GilRelease() : state_(PyEval_SaveThread()) {}

  ~GilRelease() noexcept(false) {
    if (state_ != nullptr) {
      PyEval_RestoreThread(state_);
      state_ = nullptr;
    }
  }

  GilRelease(const GilRelease&) = delete;
  GilRelease& operator=(const GilRelease&) = delete;
};

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

enum class NetErrKind { EOF_ERROR, TIMEOUT_ERROR, OS_ERROR, VALUE_ERROR, CONNECTION_ERROR };

struct NetError {
  NetErrKind kind;
  int err;
  std::string msg;
};

[[noreturn]] static void raise_net_error(const NetError& e) {
  switch (e.kind) {
    case NetErrKind::EOF_ERROR:
      PyErr_SetString(PyExc_EOFError, e.msg.c_str());
      break;
    case NetErrKind::TIMEOUT_ERROR:
      PyErr_SetString(PyExc_TimeoutError, e.msg.c_str());
      break;
    case NetErrKind::VALUE_ERROR:
      PyErr_SetString(PyExc_ValueError, e.msg.c_str());
      break;
    case NetErrKind::CONNECTION_ERROR:
      PyErr_SetString(PyExc_ConnectionError, e.msg.c_str());
      break;
    case NetErrKind::OS_ERROR:
      errno = e.err;
      PyErr_SetFromErrno(PyExc_OSError);
      break;
  }
  throw py::error_already_set();
}

// ---------------------------------------------------------------------------
// Limits & Staging buffer pool
// ---------------------------------------------------------------------------

static constexpr uint64_t kMaxHeaderBytes = 64ULL * 1024ULL * 1024ULL;
static constexpr size_t kMaxPayloadBytes = static_cast<size_t>(16ULL * 1024ULL * 1024ULL * 1024ULL);

class StagingPool;

struct Block {
  at::Tensor storage;
  uint8_t* data = nullptr;
  size_t capacity = 0;
  size_t size_class = 0;
  StagingPool* pool = nullptr;
  bool pooled = false;
};

class StagingPool {
 public:
  explicit StagingPool(size_t budget) : budget_bytes_(budget), can_pin_(at::hasCUDA()) {}

  void set_budget(size_t budget) {
    std::vector<Block*> evicted;
    {
      std::lock_guard<std::mutex> lock(mu_);
      budget_bytes_ = budget;
      for (auto it = free_lists_.begin();
           it != free_lists_.end() && (budget_bytes_ == 0 || allocated_bytes_ > budget_bytes_);) {
        auto& vec = it->second;
        while (!vec.empty() && (budget_bytes_ == 0 || allocated_bytes_ > budget_bytes_)) {
          Block* victim = vec.back();
          vec.pop_back();
          allocated_bytes_ = allocated_bytes_ >= victim->capacity ? allocated_bytes_ - victim->capacity : 0;
          freed_++;
          evicted.push_back(victim);
        }
        if (vec.empty()) {
          it = free_lists_.erase(it);
        } else {
          ++it;
        }
      }
    }
    for (Block* victim : evicted) {
      delete victim;
    }
  }

  size_t budget() const {
    std::lock_guard<std::mutex> lock(mu_);
    return budget_bytes_;
  }

  static size_t size_class_for(size_t requested) {
    constexpr size_t kAlign = 1024 * 1024;
    if (requested > kMaxPayloadBytes || requested > std::numeric_limits<size_t>::max() - kAlign + 1) {
      throw std::invalid_argument("requested payload size exceeds maximum limit");
    }
    size_t cls = 0;
    if (requested <= 4096) {
      cls = 4096;
    } else {
      constexpr size_t kPow2Limit = 8 * 1024 * 1024;
      if (requested <= kPow2Limit) {
        size_t c = 1;
        while (c < requested) {
          c <<= 1;
        }
        cls = c;
      } else {
        cls = ((requested + kAlign - 1) / kAlign) * kAlign;
      }
    }
    if (cls > static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
      throw std::invalid_argument("size class exceeds int64_t limit");
    }
    return cls;
  }

  std::shared_ptr<Block> acquire(size_t requested) {
    if (requested > kMaxPayloadBytes) {
      throw std::invalid_argument("requested payload size exceeds maximum limit");
    }
    size_t cls = size_class_for(requested == 0 ? 1 : requested);
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (budget_bytes_ > 0) {
        auto it = free_lists_.find(cls);
        if (it != free_lists_.end() && !it->second.empty()) {
          Block* cached = it->second.back();
          it->second.pop_back();
          if (it->second.empty()) {
            free_lists_.erase(it);
          }
          in_use_bytes_ += cached->capacity;
          reuse_hits_++;
          return std::shared_ptr<Block>(cached, [](Block* ptr) { ptr->pool->release(ptr); });
        }
      }
    }

    auto b = std::make_unique<Block>();
    b->pool = this;
    b->capacity = cls;
    b->size_class = cls;
    bool allocate_pooled = false;
    std::vector<Block*> evicted;
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (budget_bytes_ > 0 && cls <= budget_bytes_ && allocated_bytes_ > budget_bytes_ - cls) {
        // Reclaim idle cached blocks from other size classes so a large
        // transfer can use the budget instead of leaking it to small blocks.
        for (auto it = free_lists_.begin();
             it != free_lists_.end() && allocated_bytes_ > budget_bytes_ - cls;) {
          auto& vec = it->second;
          while (!vec.empty() && allocated_bytes_ > budget_bytes_ - cls) {
            Block* victim = vec.back();
            vec.pop_back();
            allocated_bytes_ = allocated_bytes_ >= victim->capacity ? allocated_bytes_ - victim->capacity : 0;
            freed_++;
            evicted.push_back(victim);
          }
          if (vec.empty()) {
            it = free_lists_.erase(it);
          } else {
            ++it;
          }
        }
      }
      allocate_pooled = budget_bytes_ > 0 && cls <= budget_bytes_ && allocated_bytes_ <= budget_bytes_ - cls;
      if (allocate_pooled) {
        allocated_bytes_ += cls;
        in_use_bytes_ += cls;
        allocations_++;
      } else {
        fallbacks_++;
        allocations_++;
      }
    }
    for (Block* victim : evicted) {
      delete victim;
    }

    b->pooled = allocate_pooled;
    try {
      if (can_pin_.load(std::memory_order_relaxed)) {
        try {
          b->storage = at::empty({static_cast<int64_t>(cls)},
                                 at::TensorOptions().dtype(at::kByte).pinned_memory(true));
        } catch (...) {
          can_pin_.store(false, std::memory_order_relaxed);
          b->storage = at::empty({static_cast<int64_t>(cls)},
                                 at::TensorOptions().dtype(at::kByte));
        }
      } else {
        b->storage = at::empty({static_cast<int64_t>(cls)},
                               at::TensorOptions().dtype(at::kByte));
      }
      b->data = b->storage.data_ptr<uint8_t>();
    } catch (...) {
      if (allocate_pooled) {
        std::lock_guard<std::mutex> lock(mu_);
        allocated_bytes_ = allocated_bytes_ >= cls ? allocated_bytes_ - cls : 0;
        in_use_bytes_ = in_use_bytes_ >= cls ? in_use_bytes_ - cls : 0;
      }
      throw;
    }

    if (allocate_pooled) {
      std::lock_guard<std::mutex> lock(mu_);
      // If the budget was lowered concurrently, re-check and demote if over.
      if (budget_bytes_ == 0 || allocated_bytes_ > budget_bytes_) {
        allocated_bytes_ = allocated_bytes_ >= cls ? allocated_bytes_ - cls : 0;
        in_use_bytes_ = in_use_bytes_ >= cls ? in_use_bytes_ - cls : 0;
        b->pooled = false;
      }
    }
    Block* raw_b = b.release();
    return std::shared_ptr<Block>(raw_b, [](Block* ptr) { ptr->pool->release(ptr); });
  }

  void release(Block* b) {
    if (b == nullptr) {
      return;
    }
    if (!b->pooled) {
      delete b;
      return;
    }
    bool should_free = false;
    {
      std::lock_guard<std::mutex> lock(mu_);
      in_use_bytes_ = in_use_bytes_ >= b->capacity ? in_use_bytes_ - b->capacity : 0;
      releases_++;
      if (budget_bytes_ == 0 || allocated_bytes_ > budget_bytes_) {
        allocated_bytes_ = allocated_bytes_ >= b->capacity ? allocated_bytes_ - b->capacity : 0;
        freed_++;
        should_free = true;
      } else {
        free_lists_[b->size_class].push_back(b);
      }
    }
    if (should_free) {
      delete b;
    }
  }

  py::dict stats() const {
    size_t budget_bytes = 0;
    size_t allocated_bytes = 0;
    size_t in_use_bytes = 0;
    size_t free_bytes = 0;
    size_t free_blocks = 0;
    size_t allocations = 0;
    size_t reuse_hits = 0;
    size_t releases = 0;
    size_t fallbacks = 0;
    size_t freed = 0;
    {
      std::lock_guard<std::mutex> lock(mu_);
      budget_bytes = budget_bytes_;
      allocated_bytes = allocated_bytes_;
      in_use_bytes = in_use_bytes_;
      allocations = allocations_;
      reuse_hits = reuse_hits_;
      releases = releases_;
      fallbacks = fallbacks_;
      freed = freed_;
      for (const auto& kv : free_lists_) {
        free_blocks += kv.second.size();
        free_bytes += kv.second.size() * kv.first;
      }
    }
    py::dict d;
    d["budget_bytes"] = budget_bytes;
    d["allocated_bytes"] = allocated_bytes;
    d["in_use_bytes"] = in_use_bytes;
    d["free_bytes"] = free_bytes;
    d["free_blocks"] = free_blocks;
    d["allocations"] = allocations;
    d["reuse_hits"] = reuse_hits;
    d["releases"] = releases;
    d["fallbacks"] = fallbacks;
    d["freed"] = freed;
    return d;
  }

 private:
  mutable std::mutex mu_;
  size_t budget_bytes_;
  std::atomic<bool> can_pin_{false};
  size_t allocated_bytes_ = 0;
  size_t in_use_bytes_ = 0;
  size_t allocations_ = 0;
  size_t reuse_hits_ = 0;
  size_t releases_ = 0;
  size_t fallbacks_ = 0;
  size_t freed_ = 0;
  std::map<size_t, std::vector<Block*>> free_lists_;
};

static StagingPool* g_pool = new StagingPool(64ULL * 1024ULL * 1024ULL);

// ---------------------------------------------------------------------------
// WirePayload / Buffer
// ---------------------------------------------------------------------------

struct Buffer {
  uint8_t* data = nullptr;
  size_t size = 0;
  bool writable = false;
  // Keeps either a pooled Block or an at::Tensor alive.
  std::shared_ptr<void> owner;
};

static uint8_t g_empty_byte = 0;

class WirePayload {
 public:
  WirePayload() {
    auto buf = std::make_shared<Buffer>();
    buf->data = &g_empty_byte;
    buf->size = 0;
    buf->writable = false;
    buf_ = std::move(buf);
  }

  explicit WirePayload(std::shared_ptr<Buffer> b) : buf_(std::move(b)) {
    if (!buf_) {
      buf_ = std::make_shared<Buffer>();
      buf_->data = &g_empty_byte;
    }
    if (buf_->data == nullptr) {
      buf_->data = &g_empty_byte;
    }
  }

  uint8_t* data() const { return buf_->data; }
  size_t size() const { return buf_->size; }
  bool writable() const { return buf_->writable; }
  const std::shared_ptr<Buffer>& buffer() const { return buf_; }

  WirePayload slice(size_t start, size_t length) const {
    if (start > buf_->size) {
      start = buf_->size;
    }
    size_t available = buf_->size - start;
    if (length > available) {
      length = available;
    }
    auto sub = std::make_shared<Buffer>();
    sub->data = buf_->data + start;
    sub->size = length;
    sub->writable = buf_->writable;
    sub->owner = buf_->owner ? buf_->owner : buf_;
    return WirePayload(std::move(sub));
  }

 private:
  std::shared_ptr<Buffer> buf_;
};

static WirePayload payload_from_block(const std::shared_ptr<Block>& block, size_t nbytes) {
  auto buf = std::make_shared<Buffer>();
  buf->data = block->data;
  buf->size = nbytes;
  buf->writable = true;
  buf->owner = block;
  return WirePayload(std::move(buf));
}

static WirePayload payload_from_bytes(const py::bytes& data) {
  char* ptr = nullptr;
  Py_ssize_t len = 0;
  if (PyBytes_AsStringAndSize(data.ptr(), &ptr, &len) != 0) {
    throw py::error_already_set();
  }
  if (len == 0) {
    return WirePayload();
  }
  auto block = g_pool->acquire(static_cast<size_t>(len));
  std::memcpy(block->data, ptr, static_cast<size_t>(len));
  return payload_from_block(block, static_cast<size_t>(len));
}

static WirePayload payload_from_tensor(const at::Tensor& input) {
  if (!input.defined()) {
    return WirePayload();
  }
  at::Tensor t = input.detach();
  if (t.numel() == 0) {
    return WirePayload();
  }
  const size_t nbytes = static_cast<size_t>(t.numel()) * static_cast<size_t>(t.element_size());
  if (t.device().is_cpu() && t.is_contiguous() && !t.is_neg() && !t.is_conj()) {
    auto owner_t = std::make_shared<at::Tensor>(t);
    auto buf = std::make_shared<Buffer>();
    buf->data = static_cast<uint8_t*>(t.data_ptr());
    buf->size = nbytes;
    buf->writable = false;
    buf->owner = owner_t;
    return WirePayload(std::move(buf));
  }
  // Copy into a pooled host (pinned on CUDA builds) staging buffer.
  auto block = g_pool->acquire(nbytes);
  auto options = at::TensorOptions().dtype(t.dtype()).device(at::kCPU);
  at::Tensor dst = at::from_blob(block->data, t.sizes(), [](void*) {}, options);
  {
    GilRelease release;
    dst.copy_(t, /*non_blocking=*/false);
  }
  return payload_from_block(block, nbytes);
}

static WirePayload payload_copy_from_tensor(const at::Tensor& input) {
  if (!input.defined()) {
    return WirePayload();
  }
  at::Tensor t = input.detach();
  if (t.numel() == 0) {
    return WirePayload();
  }
  const size_t nbytes = static_cast<size_t>(t.numel()) * static_cast<size_t>(t.element_size());
  auto block = g_pool->acquire(nbytes);
  if (t.device().is_cpu() && t.is_contiguous() && !t.is_neg() && !t.is_conj()) {
    GilRelease release;
    std::memcpy(block->data, t.data_ptr(), nbytes);
    return payload_from_block(block, nbytes);
  }
  auto options = at::TensorOptions().dtype(t.dtype()).device(at::kCPU);
  at::Tensor dst = at::from_blob(block->data, t.sizes(), [](void*) {}, options);
  {
    GilRelease release;
    dst.copy_(t, /*non_blocking=*/false);
  }
  return payload_from_block(block, nbytes);
}

static at::Tensor tensor_from_payload(const WirePayload& payload) {
  auto buf = payload.buffer();
  auto options = at::TensorOptions().dtype(at::kByte).device(at::kCPU);
  if (buf->size == 0) {
    return at::empty({0}, options);
  }
  // Capture shared_ptr in the deleter to keep the staging lease alive as long
  // as the returned tensor.
  auto holder = std::make_shared<std::shared_ptr<Buffer>>(buf);
  auto deleter = [holder](void*) { holder->reset(); };
  return at::from_blob(buf->data, {static_cast<int64_t>(buf->size)}, deleter, options);
}

static WirePayload concat_payloads(const std::vector<WirePayload>& payloads) {
  size_t total = 0;
  for (const auto& p : payloads) {
    if (p.size() > kMaxPayloadBytes - total) {
      throw std::invalid_argument("concatenated payload exceeds maximum payload limit");
    }
    total += p.size();
  }
  if (total == 0) {
    return WirePayload();
  }
  auto block = g_pool->acquire(total);
  size_t off = 0;
  for (const auto& p : payloads) {
    if (p.size() > 0) {
      std::memcpy(block->data + off, p.data(), p.size());
      off += p.size();
    }
  }
  return payload_from_block(block, total);
}

// ---------------------------------------------------------------------------
// Socket I/O with poll timeouts and GIL released
// ---------------------------------------------------------------------------

static double monotonic_seconds() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

static void poll_fd(int fd, short events, double deadline) {
  while (true) {
    int timeout_ms = -1;
    if (deadline >= 0.0) {
      double rem = deadline - monotonic_seconds();
      if (rem <= 0.0) {
        throw NetError{NetErrKind::TIMEOUT_ERROR, 0, "socket operation timed out"};
      }
      double ms = std::ceil(rem * 1000.0);
      if (ms > static_cast<double>(std::numeric_limits<int>::max())) {
        timeout_ms = std::numeric_limits<int>::max();
      } else {
        timeout_ms = std::max(1, static_cast<int>(ms));
      }
    }
    pollfd pfd;
    pfd.fd = fd;
    pfd.events = events;
    pfd.revents = 0;
    int rc = ::poll(&pfd, 1, timeout_ms);
    if (rc < 0) {
      if (errno == EINTR) {
        continue;
      }
      throw NetError{NetErrKind::OS_ERROR, errno, "poll failed"};
    }
    if (rc == 0) {
      throw NetError{NetErrKind::TIMEOUT_ERROR, 0, "socket operation timed out"};
    }
    return;
  }
}

static double make_deadline(double timeout) {
  if (std::isnan(timeout)) {
    throw NetError{NetErrKind::VALUE_ERROR, 0, "socket timeout cannot be NaN"};
  }
  if (timeout < 0.0 || std::isinf(timeout)) {
    return -1.0;
  }
  return monotonic_seconds() + timeout;
}

static void recv_exact_nogil(int fd, uint8_t* dst, size_t n, double deadline) {
  size_t off = 0;
  while (off < n) {
    size_t remain = n - off;
    ssize_t got = ::recv(fd, dst + off, remain, MSG_DONTWAIT);
    if (got > 0) {
      off += static_cast<size_t>(got);
      continue;
    }
    if (got == 0) {
      throw NetError{NetErrKind::EOF_ERROR, 0, "Socket closed while reading frame"};
    }
    if (errno == EINTR) {
      continue;
    }
    if (errno == EAGAIN || errno == EWOULDBLOCK) {
      poll_fd(fd, POLLIN, deadline);
      continue;
    }
    throw NetError{NetErrKind::OS_ERROR, errno, "socket recv failed"};
  }
}

static size_t send_frame_nogil(int fd, const uint8_t* hdr, size_t hdr_len,
                               const uint8_t* payload, size_t payload_len,
                               double deadline) {
  struct Cursor {
    const uint8_t* data[2];
    size_t len[2];
    size_t off[2];
    int idx;
  } cur{{hdr, payload}, {hdr_len, payload_len}, {0, 0}, 0};

  const int send_flags = MSG_DONTWAIT
#ifdef MSG_NOSIGNAL
                         | MSG_NOSIGNAL
#endif
      ;

  while (cur.idx < 2) {
    if (cur.len[cur.idx] == 0 || cur.off[cur.idx] >= cur.len[cur.idx]) {
      cur.idx++;
      continue;
    }
    struct iovec iov[2];
    int iov_count = 0;
    for (int i = cur.idx; i < 2; ++i) {
      if (cur.len[i] == 0 || cur.off[i] >= cur.len[i]) {
        continue;
      }
      iov[iov_count].iov_base = const_cast<uint8_t*>(cur.data[i] + cur.off[i]);
      iov[iov_count].iov_len = cur.len[i] - cur.off[i];
      iov_count++;
    }
    struct msghdr msg;
    std::memset(&msg, 0, sizeof(msg));
    msg.msg_iov = iov;
    msg.msg_iovlen = static_cast<decltype(msg.msg_iovlen)>(iov_count);
    ssize_t sent = ::sendmsg(fd, &msg, send_flags);
    if (sent > 0) {
      size_t remaining = static_cast<size_t>(sent);
      while (remaining > 0 && cur.idx < 2) {
        size_t avail = cur.len[cur.idx] - cur.off[cur.idx];
        if (avail == 0) {
          cur.idx++;
          continue;
        }
        size_t take = std::min(avail, remaining);
        cur.off[cur.idx] += take;
        remaining -= take;
        if (cur.off[cur.idx] >= cur.len[cur.idx]) {
          cur.idx++;
        }
      }
      continue;
    }
    if (sent == 0) {
      throw NetError{NetErrKind::CONNECTION_ERROR, 0, "Connection closed while writing frame"};
    }
    if (errno == EINTR) {
      continue;
    }
    if (errno == EAGAIN || errno == EWOULDBLOCK) {
      poll_fd(fd, POLLOUT, deadline);
      continue;
    }
    throw NetError{NetErrKind::OS_ERROR, errno, "socket send failed"};
  }
  return hdr_len + payload_len;
}

static uint64_t read_be64(const uint8_t* p) {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) {
    v = (v << 8) | p[i];
  }
  return v;
}

static void write_be64(uint8_t* p, uint64_t v) {
  for (int i = 0; i < 8; ++i) {
    p[7 - i] = static_cast<uint8_t>(v & 0xff);
    v >>= 8;
  }
}

struct RecvFrameResult {
  std::vector<uint8_t> header;
  WirePayload payload;
};

static RecvFrameResult recv_frame_nogil(int fd, double deadline) {
  uint8_t prefix[16];
  recv_exact_nogil(fd, prefix, 16, deadline);
  uint64_t header_len = read_be64(prefix);
  uint64_t payload_len = read_be64(prefix + 8);
  if (header_len > kMaxHeaderBytes) {
    throw NetError{NetErrKind::VALUE_ERROR, 0, "frame header length exceeds limit"};
  }
  if (payload_len > static_cast<uint64_t>(kMaxPayloadBytes)) {
    throw NetError{NetErrKind::VALUE_ERROR, 0, "frame payload length exceeds limit"};
  }
  RecvFrameResult result;
  result.header.resize(static_cast<size_t>(header_len));
  if (header_len > 0) {
    recv_exact_nogil(fd, result.header.data(), static_cast<size_t>(header_len), deadline);
  }
  if (payload_len > 0) {
    auto block = g_pool->acquire(static_cast<size_t>(payload_len));
    result.payload = payload_from_block(block, static_cast<size_t>(payload_len));
    recv_exact_nogil(fd, block->data, static_cast<size_t>(payload_len), deadline);
  }
  return result;
}

// ---------------------------------------------------------------------------
// LZ4 block codec (minimal block-format compatible encoder/decoder)
// ---------------------------------------------------------------------------

static inline uint32_t lz4_read32(const uint8_t* p) {
  uint32_t v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

static inline uint32_t lz4_hash(uint32_t seq) {
  return (seq * 2654435761u) >> (32 - 14);
}

static size_t lz4_compress_bound(size_t n) {
  return n + n / 255 + 16;
}

static WirePayload lz4_compress_payload(const WirePayload& in) {
  const size_t src_size = in.size();
  if (src_size == 0) {
    return WirePayload();
  }
  if (src_size > kMaxPayloadBytes) {
    throw std::invalid_argument("lz4 input exceeds maximum payload limit");
  }
  const uint8_t* src = in.data();
  const size_t bound = lz4_compress_bound(src_size);
  auto block = g_pool->acquire(bound);
  uint8_t* dst = block->data;
  size_t op = 0;

  auto emit_last_literals = [&](const uint8_t* lit, size_t lit_len) {
    if (op >= bound) {
      throw std::runtime_error("lz4 output overflow");
    }
    uint8_t* token = dst + op++;
    if (lit_len >= 15) {
      *token = 0xF0;
      size_t rem = lit_len - 15;
      while (rem >= 255) {
        if (op >= bound) throw std::runtime_error("lz4 output overflow");
        dst[op++] = 255;
        rem -= 255;
      }
      if (op >= bound) throw std::runtime_error("lz4 output overflow");
      dst[op++] = static_cast<uint8_t>(rem);
    } else {
      *token = static_cast<uint8_t>(lit_len << 4);
    }
    if (lit_len > 0) {
      if (lit_len > bound - op) throw std::runtime_error("lz4 output overflow");
      std::memcpy(dst + op, lit, lit_len);
      op += lit_len;
    }
  };

  if (src_size < 13) {
    emit_last_literals(src, src_size);
    return payload_from_block(block, op);
  }

  std::vector<int64_t> table(1u << 14, -1);
  const size_t mf_limit = src_size - 12;
  const size_t match_limit = src_size - 5;
  size_t anchor = 0;
  size_t ip = 1;
  while (ip < mf_limit) {
    uint32_t seq = lz4_read32(src + ip);
    uint32_t h = lz4_hash(seq);
    int64_t ref = table[h];
    table[h] = static_cast<int64_t>(ip);
    if (ref < 0 || ip - static_cast<size_t>(ref) > 65535 ||
        lz4_read32(src + static_cast<size_t>(ref)) != seq) {
      ip++;
      continue;
    }
    size_t match_len = 4;
    const size_t ref_u = static_cast<size_t>(ref);
    while (ip + match_len + 8 <= match_limit) {
      uint64_t a = 0, b = 0;
      std::memcpy(&a, src + ref_u + match_len, 8);
      std::memcpy(&b, src + ip + match_len, 8);
      if (a != b) {
        break;
      }
      match_len += 8;
    }
    while (ip + match_len < match_limit && src[ref_u + match_len] == src[ip + match_len]) {
      match_len++;
    }
    const size_t lit_len = ip - anchor;
    if (op >= bound) throw std::runtime_error("lz4 output overflow");
    uint8_t* token = dst + op++;
    if (lit_len >= 15) {
      *token = 0xF0;
      size_t rem = lit_len - 15;
      while (rem >= 255) {
        if (op >= bound) throw std::runtime_error("lz4 output overflow");
        dst[op++] = 255;
        rem -= 255;
      }
      if (op >= bound) throw std::runtime_error("lz4 output overflow");
      dst[op++] = static_cast<uint8_t>(rem);
    } else {
      *token = static_cast<uint8_t>(lit_len << 4);
    }
    if (lit_len > 0) {
      if (lit_len > bound - op) throw std::runtime_error("lz4 output overflow");
      std::memcpy(dst + op, src + anchor, lit_len);
      op += lit_len;
    }
    size_t offset = ip - static_cast<size_t>(ref);
    if (bound - op < 2) throw std::runtime_error("lz4 output overflow");
    dst[op++] = static_cast<uint8_t>(offset & 0xff);
    dst[op++] = static_cast<uint8_t>((offset >> 8) & 0xff);
    size_t ml = match_len - 4;
    if (ml >= 15) {
      *token |= 0x0F;
      size_t rem = ml - 15;
      while (rem >= 255) {
        if (op >= bound) throw std::runtime_error("lz4 output overflow");
        dst[op++] = 255;
        rem -= 255;
      }
      if (op >= bound) throw std::runtime_error("lz4 output overflow");
      dst[op++] = static_cast<uint8_t>(rem);
    } else {
      *token |= static_cast<uint8_t>(ml);
    }
    ip += match_len;
    anchor = ip;
    if (ip < mf_limit && ip >= 2) {
      table[lz4_hash(lz4_read32(src + ip - 2))] = static_cast<int64_t>(ip - 2);
    }
  }
  emit_last_literals(src + anchor, src_size - anchor);
  return payload_from_block(block, op);
}

static WirePayload lz4_decompress_payload(const WirePayload& in, size_t expected_size) {
  if (expected_size > kMaxPayloadBytes) {
    throw std::invalid_argument("lz4 expected_size exceeds maximum payload limit");
  }
  if (expected_size == 0) {
    if (in.size() != 0) {
      throw std::invalid_argument("non-empty lz4 payload for zero expected_size");
    }
    return WirePayload();
  }
  const uint8_t* src = in.data();
  const size_t src_size = in.size();
  auto block = g_pool->acquire(expected_size);
  uint8_t* dst = block->data;
  size_t ip = 0;
  size_t op = 0;
  while (ip < src_size) {
    uint8_t token = src[ip++];
    size_t lit_len = token >> 4;
    if (lit_len == 15) {
      while (true) {
        if (ip >= src_size) {
          throw std::invalid_argument("truncated lz4 literal length");
        }
        uint8_t b = src[ip++];
        if (lit_len > src_size - ip || static_cast<size_t>(b) > (src_size - ip) - lit_len ||
            lit_len > expected_size - op || static_cast<size_t>(b) > (expected_size - op) - lit_len) {
          throw std::invalid_argument("corrupt lz4 literal run");
        }
        lit_len += b;
        if (b != 255) {
          break;
        }
      }
    }
    if (lit_len > src_size - ip || lit_len > expected_size - op) {
      throw std::invalid_argument("corrupt lz4 literal run");
    }
    if (lit_len > 0) {
      std::memcpy(dst + op, src + ip, lit_len);
      ip += lit_len;
      op += lit_len;
    }
    if (ip == src_size) {
      break;
    }
    if (src_size - ip < 2) {
      throw std::invalid_argument("truncated lz4 match offset");
    }
    size_t offset = static_cast<size_t>(src[ip]) | (static_cast<size_t>(src[ip + 1]) << 8);
    ip += 2;
    if (offset == 0 || offset > op) {
      throw std::invalid_argument("invalid lz4 match offset");
    }
    size_t match_len = token & 0x0f;
    if (match_len == 15) {
      while (true) {
        if (ip >= src_size) {
          throw std::invalid_argument("truncated lz4 match length");
        }
        uint8_t b = src[ip++];
        if (expected_size - op < 4 || match_len > (expected_size - op - 4) ||
            static_cast<size_t>(b) > (expected_size - op - 4) - match_len) {
          throw std::invalid_argument("corrupt lz4 match run");
        }
        match_len += b;
        if (b != 255) {
          break;
        }
      }
    }
    if (expected_size - op < 4 || match_len > (expected_size - op - 4)) {
      throw std::invalid_argument("corrupt lz4 match run");
    }
    match_len += 4;
    size_t match_pos = op - offset;
    if (offset >= match_len) {
      std::memcpy(dst + op, dst + match_pos, match_len);
    } else {
      std::memcpy(dst + op, dst + match_pos, offset);
      size_t filled = offset;
      while (filled < match_len) {
        size_t chunk = std::min(filled, match_len - filled);
        std::memcpy(dst + op + filled, dst + op, chunk);
        filled += chunk;
      }
    }
    op += match_len;
  }
  if (op != expected_size) {
    throw std::invalid_argument("lz4 decompressed size mismatch");
  }
  return payload_from_block(block, expected_size);
}

// ---------------------------------------------------------------------------
// Dtype conversion (BF16 / FP8 wire casting)
// ---------------------------------------------------------------------------

enum class DType {
  F16,
  BF16,
  F32,
  F64,
  FP8_E4M3,
  FP8_E5M2,
};

static DType parse_dtype(const std::string& name) {
  if (name == "float16" || name == "half" || name == "f16") return DType::F16;
  if (name == "bfloat16" || name == "bf16") return DType::BF16;
  if (name == "float32" || name == "float" || name == "f32") return DType::F32;
  if (name == "float64" || name == "double" || name == "f64") return DType::F64;
  if (name == "fp8_e4m3fn" || name == "float8_e4m3fn" || name == "fp8_e4m3" || name == "e4m3fn") {
    return DType::FP8_E4M3;
  }
  if (name == "fp8_e5m2" || name == "float8_e5m2" || name == "e5m2") {
    return DType::FP8_E5M2;
  }
  throw std::invalid_argument("unsupported dtype for wire cast: " + name);
}

static size_t dtype_size(DType dt) {
  switch (dt) {
    case DType::F16:
    case DType::BF16:
      return 2;
    case DType::FP8_E4M3:
    case DType::FP8_E5M2:
      return 1;
    case DType::F32:
      return 4;
    case DType::F64:
      return 8;
  }
  return 0;
}

static bool is_float_dtype(DType dt) {
  return dt == DType::F16 || dt == DType::BF16 || dt == DType::F32 || dt == DType::F64;
}

static bool is_fp8_dtype(DType dt) {
  return dt == DType::FP8_E4M3 || dt == DType::FP8_E5M2;
}

static float fp8_e4m3_to_float(uint8_t bits) {
  uint8_t sign = (bits >> 7) & 0x1;
  uint8_t exp = (bits >> 3) & 0x0f;
  uint8_t mant = bits & 0x07;
  if (exp == 0x0f && mant == 0x07) {
    return std::numeric_limits<float>::quiet_NaN();
  }
  float val;
  if (exp == 0) {
    val = static_cast<float>(mant) * (1.0f / 512.0f);
  } else {
    val = (1.0f + static_cast<float>(mant) / 8.0f) * std::ldexp(1.0f, static_cast<int>(exp) - 7);
  }
  return sign ? -val : val;
}

static float fp8_e5m2_to_float(uint8_t bits) {
  uint8_t sign = (bits >> 7) & 0x1;
  uint8_t exp = (bits >> 2) & 0x1f;
  uint8_t mant = bits & 0x03;
  if (exp == 0x1f) {
    if (mant == 0) {
      return sign ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::infinity();
    }
    return std::numeric_limits<float>::quiet_NaN();
  }
  float val;
  if (exp == 0) {
    val = static_cast<float>(mant) * std::ldexp(1.0f, -16);
  } else {
    val = (1.0f + static_cast<float>(mant) / 4.0f) * std::ldexp(1.0f, static_cast<int>(exp) - 15);
  }
  return sign ? -val : val;
}

static uint8_t float_to_fp8_e4m3(float value) {
  if (std::isnan(value)) {
    return 0x7f;
  }
  uint8_t sign = std::signbit(value) ? 0x80 : 0x00;
  if (std::isinf(value)) {
    return static_cast<uint8_t>(sign | 0x7f);
  }
  float ax = std::fabs(value);
  if (ax > 448.0f) {
    ax = 448.0f;
  }
  if (ax == 0.0f) {
    return sign;
  }
  float min_normal = std::ldexp(1.0f, -6);
  if (ax < min_normal) {
    float q = std::nearbyint(ax / std::ldexp(1.0f, -9));
    int mant = static_cast<int>(std::max(0.0f, std::min(8.0f, q)));
    if (mant >= 8) {
      return static_cast<uint8_t>(sign | (1u << 3));
    }
    return static_cast<uint8_t>(sign | mant);
  }
  int e = static_cast<int>(std::floor(std::log2(ax)));
  int biased = e + 7;
  float scale = std::ldexp(1.0f, -e);
  float frac = ax * scale - 1.0f;
  int mant = static_cast<int>(std::nearbyint(frac * 8.0f));
  if (mant >= 8) {
    mant = 0;
    biased++;
  }
  if (biased >= 15) {
    if (biased > 15 || mant > 6) {
      return static_cast<uint8_t>(sign | 0x7e);
    }
    return static_cast<uint8_t>(sign | (15u << 3) | static_cast<uint8_t>(mant));
  }
  if (biased <= 0) {
    return sign;
  }
  return static_cast<uint8_t>(sign | (static_cast<uint8_t>(biased) << 3) | static_cast<uint8_t>(mant));
}

static uint8_t float_to_fp8_e5m2(float value) {
  if (std::isnan(value)) {
    return 0x7f;
  }
  uint8_t sign = std::signbit(value) ? 0x80 : 0x00;
  float ax = std::fabs(value);
  if (std::isinf(ax)) {
    return static_cast<uint8_t>(sign | 0x7c);
  }
  if (ax > 57344.0f) {
    ax = 57344.0f;
  }
  if (ax == 0.0f) {
    return sign;
  }
  float min_normal = std::ldexp(1.0f, -14);
  if (ax < min_normal) {
    float q = std::nearbyint(ax / std::ldexp(1.0f, -16));
    int mant = static_cast<int>(std::max(0.0f, std::min(4.0f, q)));
    if (mant >= 4) {
      return static_cast<uint8_t>(sign | (1u << 2));
    }
    return static_cast<uint8_t>(sign | mant);
  }
  int e = static_cast<int>(std::floor(std::log2(ax)));
  int biased = e + 15;
  float scale = std::ldexp(1.0f, -e);
  float frac = ax * scale - 1.0f;
  int mant = static_cast<int>(std::nearbyint(frac * 4.0f));
  if (mant >= 4) {
    mant = 0;
    biased++;
  }
  if (biased >= 31) {
    return static_cast<uint8_t>(sign | 0x7b);
  }
  if (biased <= 0) {
    return sign;
  }
  return static_cast<uint8_t>(sign | (static_cast<uint8_t>(biased) << 2) | static_cast<uint8_t>(mant));
}

static float read_float_element(DType dt, const uint8_t* p) {
  switch (dt) {
    case DType::F16: {
      uint16_t raw;
      std::memcpy(&raw, p, 2);
      c10::Half h;
      h.x = raw;
      return static_cast<float>(h);
    }
    case DType::BF16: {
      uint16_t raw;
      std::memcpy(&raw, p, 2);
      c10::BFloat16 b;
      b.x = raw;
      return static_cast<float>(b);
    }
    case DType::F32: {
      float v;
      std::memcpy(&v, p, 4);
      return v;
    }
    case DType::F64: {
      double v;
      std::memcpy(&v, p, 8);
      return static_cast<float>(v);
    }
    case DType::FP8_E4M3:
      return fp8_e4m3_to_float(*p);
    case DType::FP8_E5M2:
      return fp8_e5m2_to_float(*p);
  }
  return 0.0f;
}

static double read_double_element(DType dt, const uint8_t* p) {
  if (dt == DType::F64) {
    double v;
    std::memcpy(&v, p, 8);
    return v;
  }
  return static_cast<double>(read_float_element(dt, p));
}

static void write_float_element(DType dt, uint8_t* p, float v) {
  switch (dt) {
    case DType::F16: {
      c10::Half h(v);
      uint16_t raw = h.x;
      std::memcpy(p, &raw, 2);
      return;
    }
    case DType::BF16: {
      c10::BFloat16 b(v);
      uint16_t raw = b.x;
      std::memcpy(p, &raw, 2);
      return;
    }
    case DType::F32:
      std::memcpy(p, &v, 4);
      return;
    case DType::F64: {
      double d = static_cast<double>(v);
      std::memcpy(p, &d, 8);
      return;
    }
    case DType::FP8_E4M3:
      *p = float_to_fp8_e4m3(v);
      return;
    case DType::FP8_E5M2:
      *p = float_to_fp8_e5m2(v);
      return;
  }
}

static void write_double_element(DType dt, uint8_t* p, double v) {
  if (dt == DType::F64) {
    std::memcpy(p, &v, 8);
    return;
  }
  write_float_element(dt, p, static_cast<float>(v));
}

static std::pair<WirePayload, double> cast_to_wire(const WirePayload& input,
                                                   const std::string& orig_dtype_name,
                                                   const std::string& wire_dtype_name) {
  DType orig = parse_dtype(orig_dtype_name);
  DType wire = parse_dtype(wire_dtype_name);
  if (!is_float_dtype(orig)) {
    throw std::invalid_argument("wire cast only supports floating-point source dtypes");
  }
  if (!(wire == DType::BF16 || is_fp8_dtype(wire))) {
    throw std::invalid_argument("wire dtype must be bf16 or fp8_e4m3fn/fp8_e5m2");
  }
  size_t in_elem = dtype_size(orig);
  size_t out_elem = dtype_size(wire);
  if (in_elem == 0 || out_elem == 0 || input.size() % in_elem != 0) {
    throw std::invalid_argument("payload size is not aligned to source dtype");
  }
  size_t numel = input.size() / in_elem;
  if (numel == 0) {
    return {WirePayload(), 1.0};
  }
  double scale = 1.0;
  if (wire == DType::FP8_E4M3 || wire == DType::FP8_E5M2) {
    double amax = 0.0;
    for (size_t i = 0; i < numel; ++i) {
      double v = read_double_element(orig, input.data() + i * in_elem);
      if (!std::isfinite(v)) {
        continue;
      }
      amax = std::max(amax, std::fabs(v));
    }
    double max_repr = (wire == DType::FP8_E4M3) ? 448.0 : 57344.0;
    if (amax > 0.0) {
      scale = amax / max_repr;
    }
    if (!std::isfinite(scale) || scale <= 0.0) {
      scale = 1.0;
    }
  }
  auto block = g_pool->acquire(numel * out_elem);
  uint8_t* out = block->data;
  for (size_t i = 0; i < numel; ++i) {
    double v = read_double_element(orig, input.data() + i * in_elem);
    if (wire == DType::BF16) {
      write_double_element(wire, out + i * out_elem, v);
    } else if (wire == DType::FP8_E4M3) {
      float sv = static_cast<float>(v / scale);
      *reinterpret_cast<uint8_t*>(out + i * out_elem) = float_to_fp8_e4m3(sv);
    } else {
      float sv = static_cast<float>(v / scale);
      *reinterpret_cast<uint8_t*>(out + i * out_elem) = float_to_fp8_e5m2(sv);
    }
  }
  return {payload_from_block(block, numel * out_elem), scale};
}

static WirePayload cast_from_wire(const WirePayload& input,
                                  const std::string& wire_dtype_name,
                                  const std::string& orig_dtype_name,
                                  double scale) {
  DType wire = parse_dtype(wire_dtype_name);
  DType orig = parse_dtype(orig_dtype_name);
  if (!is_float_dtype(orig)) {
    throw std::invalid_argument("wire cast only supports floating-point target dtypes");
  }
  if (!(wire == DType::BF16 || is_fp8_dtype(wire))) {
    throw std::invalid_argument("unsupported wire dtype");
  }
  size_t in_elem = dtype_size(wire);
  size_t out_elem = dtype_size(orig);
  if (in_elem == 0 || out_elem == 0 || input.size() % in_elem != 0) {
    throw std::invalid_argument("wire payload size is not aligned to wire dtype");
  }
  if (!std::isfinite(scale) || scale <= 0.0) {
    throw std::invalid_argument("wire cast scale must be finite and positive");
  }
  size_t numel = input.size() / in_elem;
  if (numel == 0) {
    return WirePayload();
  }
  auto block = g_pool->acquire(numel * out_elem);
  uint8_t* out = block->data;
  for (size_t i = 0; i < numel; ++i) {
    double v = read_double_element(wire, input.data() + i * in_elem);
    if (is_fp8_dtype(wire)) {
      v *= scale;
    }
    write_double_element(orig, out + i * out_elem, v);
  }
  return payload_from_block(block, numel * out_elem);
}

// ---------------------------------------------------------------------------
// Codec telemetry
// ---------------------------------------------------------------------------

static std::atomic<uint64_t> g_codec_compress_calls{0};
static std::atomic<uint64_t> g_codec_compress_bytes_in{0};
static std::atomic<uint64_t> g_codec_compress_bytes_out{0};
static std::atomic<uint64_t> g_codec_decompress_calls{0};
static std::atomic<uint64_t> g_codec_decompress_bytes_in{0};
static std::atomic<uint64_t> g_codec_decompress_bytes_out{0};
static std::atomic<uint64_t> g_codec_cast_calls{0};
static std::atomic<uint64_t> g_codec_cast_bytes_in{0};
static std::atomic<uint64_t> g_codec_cast_bytes_out{0};

static py::dict codec_stats() {
  py::dict d;
  d["compress_calls"] = g_codec_compress_calls.load();
  d["compress_bytes_in"] = g_codec_compress_bytes_in.load();
  d["compress_bytes_out"] = g_codec_compress_bytes_out.load();
  d["decompress_calls"] = g_codec_decompress_calls.load();
  d["decompress_bytes_in"] = g_codec_decompress_bytes_in.load();
  d["decompress_bytes_out"] = g_codec_decompress_bytes_out.load();
  d["cast_calls"] = g_codec_cast_calls.load();
  d["cast_bytes_in"] = g_codec_cast_bytes_in.load();
  d["cast_bytes_out"] = g_codec_cast_bytes_out.load();
  return d;
}

}  // namespace densor_net

// ---------------------------------------------------------------------------
// Python bindings
// ---------------------------------------------------------------------------

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  using namespace densor_net;
  m.doc() = "Native data-plane transport, staging buffers, and wire codecs for densor";

  py::class_<WirePayload>(m, "WirePayload", py::buffer_protocol())
      .def(py::init<>())
      .def_buffer([](WirePayload& p) -> py::buffer_info {
        return py::buffer_info(p.data(), 1, py::format_descriptor<uint8_t>::format(), 1,
                               {static_cast<py::ssize_t>(p.size())}, {1}, !p.writable());
      })
      .def("__len__", [](const WirePayload& p) { return p.size(); })
      .def("__bool__", [](const WirePayload& p) { return p.size() > 0; })
      .def("__bytes__", [](const WirePayload& p) {
        return py::bytes(reinterpret_cast<const char*>(p.data()), p.size());
      })
      .def("__getitem__", [](const WirePayload& p, py::object key) -> py::object {
        if (PySlice_Check(key.ptr())) {
          Py_ssize_t start = 0, stop = 0, step = 0, slicelength = 0;
          if (PySlice_Unpack(key.ptr(), &start, &stop, &step) != 0) {
            throw py::error_already_set();
          }
          if (step != 1) {
            py::bytes all(reinterpret_cast<const char*>(p.data()), p.size());
            return all.attr("__getitem__")(key);
          }
          slicelength = PySlice_AdjustIndices(static_cast<Py_ssize_t>(p.size()), &start, &stop, step);
          if (slicelength < 0) slicelength = 0;
          return py::cast(p.slice(static_cast<size_t>(start), static_cast<size_t>(slicelength)));
        }
        long long idx = PyLong_AsLongLong(key.ptr());
        if (PyErr_Occurred()) {
          throw py::error_already_set();
        }
        long long n = static_cast<long long>(p.size());
        if (idx < 0) idx += n;
        if (idx < 0 || idx >= n) {
          PyErr_SetString(PyExc_IndexError, "WirePayload index out of range");
          throw py::error_already_set();
        }
        return py::int_(static_cast<unsigned>(p.data()[idx]));
      })
      .def("slice", [](const WirePayload& p, size_t start, size_t length) { return p.slice(start, length); },
           py::arg("start"), py::arg("length"))
      .def("nbytes", [](const WirePayload& p) { return p.size(); });

  m.def("payload_from_bytes", &payload_from_bytes, "Copy bytes into a pooled WirePayload");
  m.def("payload_from_tensor", &payload_from_tensor,
        "Create a zero-copy WirePayload view of a contiguous CPU tensor or a staged copy otherwise");
  m.def("payload_copy_from_tensor", &payload_copy_from_tensor,
        "Copy a tensor snapshot into a pooled staging WirePayload");
  m.def("tensor_from_payload", &tensor_from_payload,
        "Create a zero-copy uint8 CPU tensor backed by a WirePayload lease");
  m.def("concat_payloads", &concat_payloads, "Concatenate WirePayload buffers into one pooled buffer");

  m.def("configure_staging_budget", [](size_t budget) { g_pool->set_budget(budget); }, py::arg("bytes"));
  m.def("staging_stats", []() { return g_pool->stats(); });
  m.def("codec_stats", &codec_stats);

  struct PyBufferGuard {
    Py_buffer view{};
    bool active = false;
    ~PyBufferGuard() { release(); }
    void release() {
      if (active) {
        PyBuffer_Release(&view);
        active = false;
      }
    }
  };

  m.def("send_frame_fd",
        [](int fd, py::object header_obj, py::object payload_obj, double timeout) -> uint64_t {
          PyBufferGuard hguard;
          bool header_is_unicode = false;
          const char* hptr = nullptr;
          Py_ssize_t hlen = 0;
          if (PyUnicode_Check(header_obj.ptr())) {
            header_is_unicode = true;
            hptr = PyUnicode_AsUTF8AndSize(header_obj.ptr(), &hlen);
            if (hptr == nullptr) {
              throw py::error_already_set();
            }
          } else {
            if (PyObject_GetBuffer(header_obj.ptr(), &hguard.view, PyBUF_SIMPLE) != 0) {
              throw py::error_already_set();
            }
            hguard.active = true;
            hptr = static_cast<const char*>(hguard.view.buf);
            hlen = hguard.view.len;
          }
          if (hlen < 0 || static_cast<uint64_t>(hlen) > kMaxHeaderBytes) {
            throw std::invalid_argument("frame header length exceeds limit");
          }
          PyBufferGuard pguard;
          const uint8_t* pptr = nullptr;
          size_t plen = 0;
          if (!payload_obj.is_none()) {
            if (PyObject_GetBuffer(payload_obj.ptr(), &pguard.view, PyBUF_SIMPLE) != 0) {
              throw py::error_already_set();
            }
            pguard.active = true;
            if (pguard.view.len < 0 || static_cast<uint64_t>(pguard.view.len) > static_cast<uint64_t>(kMaxPayloadBytes)) {
              throw std::invalid_argument("frame payload length exceeds limit");
            }
            pptr = static_cast<const uint8_t*>(pguard.view.buf);
            plen = static_cast<size_t>(pguard.view.len);
          }
          std::vector<uint8_t> header_frame(16 + static_cast<size_t>(hlen));
          write_be64(header_frame.data(), static_cast<uint64_t>(hlen));
          write_be64(header_frame.data() + 8, static_cast<uint64_t>(plen));
          if (hlen > 0) {
            std::memcpy(header_frame.data() + 16, hptr, static_cast<size_t>(hlen));
          }
          NetError err{NetErrKind::OS_ERROR, 0, ""};
          bool failed = false;
          uint64_t sent_total = 0;
          try {
            GilRelease release;
            double deadline = make_deadline(timeout);
            sent_total = static_cast<uint64_t>(send_frame_nogil(
                fd, header_frame.data(), header_frame.size(), pptr, plen, deadline));
          } catch (const NetError& e) {
            err = e;
            failed = true;
          } catch (const std::exception& e) {
            err = NetError{NetErrKind::VALUE_ERROR, 0, e.what()};
            failed = true;
          }
          pguard.release();
          hguard.release();
          (void)header_is_unicode;
          if (failed) {
            raise_net_error(err);
          }
          return sent_total;
        },
        py::arg("fd"), py::arg("header"), py::arg("payload"), py::arg("timeout") = -1.0);

  m.def("recv_frame_fd",
        [](int fd, double timeout) -> py::object {
          RecvFrameResult result;
          NetError err{NetErrKind::OS_ERROR, 0, ""};
          bool failed = false;
          try {
            GilRelease release;
            double deadline = make_deadline(timeout);
            result = recv_frame_nogil(fd, deadline);
          } catch (const NetError& e) {
            err = e;
            failed = true;
          } catch (const std::exception& e) {
            err = NetError{NetErrKind::VALUE_ERROR, 0, e.what()};
            failed = true;
          }
          if (failed) {
            raise_net_error(err);
          }
          py::bytes header_bytes(reinterpret_cast<const char*>(result.header.data()), result.header.size());
          return py::make_tuple(header_bytes, py::cast(std::move(result.payload)));
        },
        py::arg("fd"), py::arg("timeout") = -1.0);

  m.def("lz4_compress",
        [](const WirePayload& p) {
          GilRelease release;
          auto out = lz4_compress_payload(p);
          g_codec_compress_calls++;
          g_codec_compress_bytes_in += p.size();
          g_codec_compress_bytes_out += out.size();
          return out;
        },
        py::arg("payload"));
  m.def("lz4_decompress",
        [](const WirePayload& p, size_t raw_nbytes) {
          GilRelease release;
          auto out = lz4_decompress_payload(p, raw_nbytes);
          g_codec_decompress_calls++;
          g_codec_decompress_bytes_in += p.size();
          g_codec_decompress_bytes_out += out.size();
          return out;
        },
        py::arg("payload"), py::arg("raw_nbytes"));
  m.def("cast_to_wire",
        [](const WirePayload& p, const std::string& orig_dtype, const std::string& wire_dtype) {
          GilRelease release;
          auto res = cast_to_wire(p, orig_dtype, wire_dtype);
          g_codec_cast_calls++;
          g_codec_cast_bytes_in += p.size();
          g_codec_cast_bytes_out += res.first.size();
          return res;
        },
        py::arg("payload"), py::arg("orig_dtype"), py::arg("wire_dtype"));
  m.def("cast_from_wire",
        [](const WirePayload& p, const std::string& wire_dtype, const std::string& orig_dtype,
           double scale) {
          GilRelease release;
          auto out = cast_from_wire(p, wire_dtype, orig_dtype, scale);
          g_codec_cast_calls++;
          g_codec_cast_bytes_in += p.size();
          g_codec_cast_bytes_out += out.size();
          return out;
        },
        py::arg("payload"), py::arg("wire_dtype"), py::arg("orig_dtype"), py::arg("scale") = 1.0);
}
