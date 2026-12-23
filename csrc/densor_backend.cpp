#include <ATen/DeviceAccelerator.h>
#include <ATen/EmptyTensor.h>
#include <ATen/detail/PrivateUse1HooksInterface.h>
#include <ATen/native/Resize.h>
#include <ATen/ops/_reshape_alias_native.h>
#include <ATen/ops/alias_native.h>
#include <ATen/ops/as_strided_native.h>
#include <ATen/ops/view_as_complex_native.h>
#include <ATen/ops/view_as_real_native.h>
#include <ATen/ops/view_native.h>
#include <c10/core/Allocator.h>
#include <c10/core/CachingDeviceAllocator.h>
#include <c10/core/DeviceGuard.h>
#include <c10/core/Event.h>
#include <c10/core/GeneratorImpl.h>
#include <c10/core/Stream.h>
#include <c10/core/StreamGuard.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <torch/csrc/autograd/engine.h>
#include <torch/csrc/autograd/function.h>
#include <torch/csrc/autograd/function_hook.h>
#include <torch/csrc/autograd/functions/accumulate_grad.h>
#include <torch/csrc/autograd/grad_mode.h>
#include <torch/csrc/autograd/python_cpp_function.h>
#include <torch/csrc/autograd/python_function.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/autograd/variable.h>
#include <torch/csrc/jit/python/pybind_utils.h>
#include <torch/extension.h>
#include <torch/library.h>
#include <torch/version.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <mutex>
#include <optional>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace densor {

struct DensorStorageMeta {
  uint64_t storage_id;
  size_t nbytes;
};

static std::atomic<uint64_t> g_next_storage_id{1};
static std::mutex g_freed_mutex;
static std::vector<uint64_t> g_freed_ids;

static thread_local bool g_in_internal_alloc = false;

static py::object* g_py_on_alloc = nullptr;
static py::object* g_py_fallback = nullptr;

static void densor_deleter(void* ctx) {
  if (!ctx) {
    return;
  }
  auto* meta = static_cast<DensorStorageMeta*>(ctx);
  uint64_t sid = meta->storage_id;
  delete meta;
  std::lock_guard<std::mutex> lock(g_freed_mutex);
  g_freed_ids.push_back(sid);
}

// PyTorch 2.9 and later call this interface for torch.accelerator.empty_cache() and memory_allocated().
#if TORCH_VERSION_MAJOR > 2 || (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 9)
#define DENSOR_HAS_DEVICE_ALLOCATOR 1
using DensorAllocatorBase = c10::DeviceAllocator;
#else
using DensorAllocatorBase = c10::Allocator;
#endif

struct DensorAllocator final : public DensorAllocatorBase {
  DensorAllocator() = default;

#ifdef DENSOR_HAS_DEVICE_ALLOCATOR
  bool initialized() override {
    // A program that only imports densor must not connect to the workers here.
    return g_next_storage_id.load(std::memory_order_relaxed) > 1;
  }

  void emptyCache(c10::MempoolId_t /*mempool_id*/ = {0, 0}) override {
    py::gil_scoped_acquire gil;
    py::module_::import("densor.device_module").attr("empty_cache")();
  }

  void recordStream(const c10::DataPtr& /*ptr*/, c10::Stream /*stream*/) override {}

  c10::CachingDeviceAllocator::DeviceStats getDeviceStats(c10::DeviceIndex /*device*/) override {
    c10::CachingDeviceAllocator::DeviceStats stats;
    py::gil_scoped_acquire gil;
    const auto bytes = py::module_::import("densor.device_module").attr("memory_allocated")().cast<int64_t>();
    for (auto* stat : {&stats.allocated_bytes[0], &stats.reserved_bytes[0], &stats.active_bytes[0]}) {
      stat->increase(bytes);
    }
    return stats;
  }

  // The workers do not count a peak, so there is nothing to reset.
  void resetAccumulatedStats(c10::DeviceIndex /*device*/) override {}
  void resetPeakStats(c10::DeviceIndex /*device*/) override {}
#endif

  c10::DataPtr allocate(size_t nbytes) override {
    uint64_t sid = g_next_storage_id.fetch_add(1, std::memory_order_relaxed);
    auto* meta = new DensorStorageMeta{sid, nbytes};
    return c10::DataPtr(
        meta,
        meta,
        &densor_deleter,
        c10::Device(c10::DeviceType::PrivateUse1, 0));
  }

  c10::DeleterFnPtr raw_deleter() const override {
    return &densor_deleter;
  }

  void copy_data(void* /*dest*/, const void* /*src*/, std::size_t /*count*/) const override {
    // Data copies happen via aten::_copy_from in the PrivateUse1 dispatcher.
  }
};

static DensorAllocator g_densor_allocator;
REGISTER_ALLOCATOR(c10::DeviceType::PrivateUse1, &g_densor_allocator);

static thread_local c10::DeviceIndex g_current_device = 0;

struct DensorGuardImpl final : public c10::impl::DeviceGuardImplInterface {
  static constexpr c10::DeviceType static_type = c10::DeviceType::PrivateUse1;

  DensorGuardImpl() = default;
  explicit DensorGuardImpl(c10::DeviceType t) {
    TORCH_INTERNAL_ASSERT(t == c10::DeviceType::PrivateUse1);
  }

  c10::DeviceType type() const override {
    return c10::DeviceType::PrivateUse1;
  }

  c10::Device exchangeDevice(c10::Device d) const override {
    TORCH_INTERNAL_ASSERT(d.type() == c10::DeviceType::PrivateUse1);
    c10::Device old(c10::DeviceType::PrivateUse1, g_current_device);
    g_current_device = (d.index() == -1) ? 0 : d.index();
    return old;
  }

  c10::Device getDevice() const override {
    return c10::Device(c10::DeviceType::PrivateUse1, g_current_device);
  }

  void setDevice(c10::Device d) const override {
    TORCH_INTERNAL_ASSERT(d.type() == c10::DeviceType::PrivateUse1);
    c10::DeviceIndex idx = (d.index() == -1) ? 0 : d.index();
    TORCH_CHECK(idx == 0, "densor only exposes a single unified virtual device (densor:0), got index ", idx);
    g_current_device = idx;
  }

  void uncheckedSetDevice(c10::Device d) const noexcept override {
    c10::DeviceIndex idx = (d.index() == -1) ? 0 : d.index();
    g_current_device = idx;
  }

  c10::Stream getStream(c10::Device d) const noexcept override {
    c10::DeviceIndex idx = (d.index() == -1) ? 0 : d.index();
    return c10::Stream(c10::Stream::DEFAULT, c10::Device(c10::DeviceType::PrivateUse1, idx));
  }

  c10::Stream getDefaultStream(c10::Device d) const override {
    c10::DeviceIndex idx = (d.index() == -1) ? 0 : d.index();
    return c10::Stream(c10::Stream::DEFAULT, c10::Device(c10::DeviceType::PrivateUse1, idx));
  }

  c10::Stream getStreamFromGlobalPool(c10::Device d, bool /*isHighPriority*/ = false) const override {
    return getDefaultStream(d);
  }

  c10::Stream getNewStream(c10::Device d, int /*priority*/ = 0) const override {
    return getDefaultStream(d);
  }

  c10::Stream exchangeStream(c10::Stream s) const noexcept override {
    return s;
  }

  c10::DeviceIndex deviceCount() const noexcept override {
    return 1;
  }

  bool queryStream(const c10::Stream& /*stream*/) const override {
    return true;
  }

  void synchronizeStream(const c10::Stream& /*stream*/) const override {}

  void synchronizeDevice(const c10::DeviceIndex /*device_index*/) const override {}

  void destroyEvent(void* /*event*/, const c10::DeviceIndex /*device_index*/) const noexcept override {}

  void record(
      void** event,
      const c10::Stream& /*stream*/,
      const c10::DeviceIndex /*device_index*/,
      const c10::EventFlag /*flag*/) const override {
    if (event && *event == nullptr) {
      *event = reinterpret_cast<void*>(1);
    }
  }

  void block(void* /*event*/, const c10::Stream& /*stream*/) const override {}

  bool queryEvent(void* /*event*/) const override {
    return true;
  }

  void synchronizeEvent(void* /*event*/) const override {}
};

C10_REGISTER_GUARD_IMPL(PrivateUse1, DensorGuardImpl);

struct DensorGeneratorImpl final : public c10::GeneratorImpl {
  uint64_t seed_{c10::default_rng_seed_val};
  uint64_t offset_{0};

  explicit DensorGeneratorImpl(c10::DeviceIndex device_index = 0)
      : c10::GeneratorImpl(
            c10::Device(c10::DeviceType::PrivateUse1, device_index < 0 ? 0 : device_index),
            c10::DispatchKeySet(c10::DispatchKey::PrivateUse1)) {}

  void set_current_seed(uint64_t seed) override { seed_ = seed; offset_ = 0; }
  void set_offset(uint64_t offset) override { offset_ = offset; }
  uint64_t get_offset() const override { return offset_; }
  uint64_t current_seed() const override { return seed_; }
  uint64_t seed() override { return seed_; }
  void set_state(const c10::TensorImpl& /*new_state*/) override {}
  c10::intrusive_ptr<c10::TensorImpl> get_state() const override {
    return at::detail::empty_cpu({0}, c10::ScalarType::Byte).getIntrusivePtr();
  }
  c10::GeneratorImpl* clone_impl() const override {
    auto* g = new DensorGeneratorImpl(device().index());
    g->seed_ = seed_;
    g->offset_ = offset_;
    return g;
  }
};

struct DensorHooksInterface final : public at::PrivateUse1HooksInterface {
  bool isBuilt() const override { return true; }
  bool isAvailable() const override { return true; }
  bool hasPrimaryContext(c10::DeviceIndex /*device_index*/) const override { return true; }

  const at::Generator& getDefaultGenerator(c10::DeviceIndex device_index) const override {
    static at::Generator default_gen = at::make_generator<DensorGeneratorImpl>(device_index);
    return default_gen;
  }

  at::Generator getNewGenerator(c10::DeviceIndex device_index = -1) const override {
    return at::make_generator<DensorGeneratorImpl>(device_index);
  }

  void resizePrivateUse1Bytes(const c10::Storage& /*storage*/, size_t /*newsize*/) const override {}
};

static void ensure_hooks_registered() {
  if (!at::isPrivateUse1HooksRegistered()) {
    at::RegisterPrivateUse1HooksInterface(new DensorHooksInterface());
  }
}

static std::string scalar_type_to_name(c10::ScalarType st) {
  switch (st) {
    case c10::ScalarType::Float: return "float32";
    case c10::ScalarType::Half: return "float16";
    case c10::ScalarType::BFloat16: return "bfloat16";
    case c10::ScalarType::Double: return "float64";
    case c10::ScalarType::Long: return "int64";
    case c10::ScalarType::Int: return "int32";
    case c10::ScalarType::Short: return "int16";
    case c10::ScalarType::Char: return "int8";
    case c10::ScalarType::Byte: return "uint8";
    case c10::ScalarType::Bool: return "bool";
    case c10::ScalarType::Float8_e4m3fn: return "float8_e4m3fn";
    case c10::ScalarType::Float8_e5m2: return "float8_e5m2";
    case c10::ScalarType::ComplexFloat: return "complex64";
    case c10::ScalarType::ComplexDouble: return "complex128";
    default:
      TORCH_CHECK(false, "Unsupported densor scalar type: ", c10::toString(st));
  }
}

static uint64_t get_tensor_storage_id(const at::Tensor& t) {
  TORCH_CHECK(t.device().type() == c10::DeviceType::PrivateUse1, "Expected densor (PrivateUse1) tensor");
  const void* ptr = t.storage().data_ptr().get();
  TORCH_CHECK(ptr != nullptr, "densor tensor storage has null DensorStorageMeta");
  return static_cast<const DensorStorageMeta*>(ptr)->storage_id;
}

static void notify_python_alloc(const at::Tensor& t) {
  if (g_in_internal_alloc || g_py_on_alloc == nullptr) {
    return;
  }
  py::gil_scoped_acquire gil;
  if (g_py_on_alloc == nullptr || g_py_on_alloc->is_none()) {
    return;
  }
  uint64_t sid = get_tensor_storage_id(t);
  std::vector<int64_t> shape(t.sizes().begin(), t.sizes().end());
  std::string dt = scalar_type_to_name(t.scalar_type());
  (*g_py_on_alloc)(sid, shape, dt);
}

static at::Tensor densor_empty_memory_format(
    at::IntArrayRef size,
    std::optional<at::ScalarType> dtype_opt,
    std::optional<at::Layout> layout_opt,
    std::optional<at::Device> /*device_opt*/,
    std::optional<bool> pin_memory_opt,
    std::optional<at::MemoryFormat> memory_format_opt) {
  TORCH_CHECK(!layout_opt.has_value() || *layout_opt == c10::Layout::Strided,
              "densor only supports strided layout");
  TORCH_CHECK(!pin_memory_opt.has_value() || !*pin_memory_opt,
              "densor does not support pin_memory=True");
  c10::ScalarType st = c10::dtype_or_default(dtype_opt);
  at::Tensor t(at::detail::empty_generic(
      size,
      &g_densor_allocator,
      c10::DispatchKeySet(c10::DispatchKey::PrivateUse1),
      st,
      memory_format_opt));
  notify_python_alloc(t);
  return t;
}

static at::Tensor densor_empty_strided(
    at::IntArrayRef size,
    at::IntArrayRef stride,
    std::optional<at::ScalarType> dtype_opt,
    std::optional<at::Layout> layout_opt,
    std::optional<at::Device> /*device_opt*/,
    std::optional<bool> pin_memory_opt) {
  TORCH_CHECK(!layout_opt.has_value() || *layout_opt == c10::Layout::Strided,
              "densor only supports strided layout");
  TORCH_CHECK(!pin_memory_opt.has_value() || !*pin_memory_opt,
              "densor does not support pin_memory=True");
  c10::ScalarType st = c10::dtype_or_default(dtype_opt);
  at::Tensor t(at::detail::empty_strided_generic(
      size,
      stride,
      &g_densor_allocator,
      c10::DispatchKeySet(c10::DispatchKey::PrivateUse1),
      st));
  notify_python_alloc(t);
  return t;
}

static at::Tensor densor_as_strided(
    const at::Tensor& self,
    at::IntArrayRef size,
    at::IntArrayRef stride,
    std::optional<int64_t> storage_offset) {
  return at::native::as_strided_tensorimpl(self, size, stride, storage_offset);
}

static at::Tensor densor_view(const at::Tensor& self, at::IntArrayRef size) {
  return at::native::view(self, size);
}

static at::Tensor densor_reshape_alias(
    const at::Tensor& self,
    at::IntArrayRef size,
    at::IntArrayRef stride) {
  return at::native::_reshape_alias(self, size, stride);
}

static at::Tensor densor_alias(const at::Tensor& self) {
  return at::native::alias(self);
}

// Both share the storage of their input. The controller sends the other number type with the view.
static at::Tensor densor_view_as_real(const at::Tensor& self) {
  return at::native::view_as_real(self);
}

static at::Tensor densor_view_as_complex(const at::Tensor& self) {
  return at::native::view_as_complex(self);
}

static const at::Tensor& densor_resize_(
    const at::Tensor& self,
    at::IntArrayRef size,
    std::optional<at::MemoryFormat> memory_format) {
  auto* impl = self.unsafeGetTensorImpl();
  auto* st_impl = self.storage().unsafeGetStorageImpl();
  size_t new_nbytes = at::detail::computeStorageNbytesContiguous(size, self.dtype().itemsize());
  if (new_nbytes > st_impl->nbytes()) {
    st_impl->set_nbytes(new_nbytes);
    if (auto* meta = static_cast<DensorStorageMeta*>(st_impl->data_ptr().get())) {
      meta->nbytes = new_nbytes;
    }
  }
  impl->set_sizes_contiguous(size);
  if (memory_format.has_value() && *memory_format != c10::MemoryFormat::Contiguous) {
    impl->empty_tensor_restride(*memory_format);
  }
  return self;
}

static void densor_boxed_fallback(const c10::OperatorHandle& op, torch::jit::Stack* stack) {
  py::gil_scoped_acquire gil;
  TORCH_CHECK(g_py_fallback != nullptr && !g_py_fallback->is_none(),
              "densor fallback callback is not registered for op ", op.schema().name());

  const auto& schema = op.schema();
  const size_t n_args = schema.arguments().size();
  const size_t n_rets = schema.returns().size();
  TORCH_CHECK(stack->size() >= n_args, "Stack underflow in densor_boxed_fallback for ", schema.name());

  py::tuple py_args(n_args);
  const size_t base = stack->size() - n_args;
  for (size_t i = 0; i < n_args; ++i) {
    py_args[i] = torch::jit::toPyObject((*stack)[base + i]);
  }
  torch::jit::drop(*stack, n_args);

  py::object result = (*g_py_fallback)(
      py::str(schema.name()),
      py::str(schema.overload_name()),
      py_args);

  if (n_rets == 0) {
    return;
  }
  if (n_rets == 1) {
    stack->push_back(torch::jit::toIValue(result, schema.returns()[0].type()));
    return;
  }
  py::sequence seq = result.cast<py::sequence>();
  TORCH_CHECK(py::len(seq) == n_rets,
              "Expected ", n_rets, " returns from ", schema.name(), ", got ", py::len(seq));
  for (size_t i = 0; i < n_rets; ++i) {
    stack->push_back(torch::jit::toIValue(seq[i], schema.returns()[i].type()));
  }
}

// PyTorch gives a tensor with a lazy conjugation or minus sign its real values with a copy. The copy itself
// must see the mark, or PyTorch would call it again and again.
TORCH_LIBRARY_IMPL(aten, Conjugate, m) {
  m.impl("_copy_from", torch::CppFunction::makeFallthrough());
  m.impl("_copy_from_and_resize", torch::CppFunction::makeFallthrough());
}

TORCH_LIBRARY_IMPL(aten, Negative, m) {
  m.impl("_copy_from", torch::CppFunction::makeFallthrough());
  m.impl("_copy_from_and_resize", torch::CppFunction::makeFallthrough());
}

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  m.impl("empty.memory_format", TORCH_FN(densor_empty_memory_format));
  m.impl("empty_strided", TORCH_FN(densor_empty_strided));
  m.impl("as_strided", TORCH_FN(densor_as_strided));
  m.impl("view", TORCH_FN(densor_view));
  m.impl("_reshape_alias", TORCH_FN(densor_reshape_alias));
  m.impl("alias", TORCH_FN(densor_alias));
  m.impl("view_as_real", TORCH_FN(densor_view_as_real));
  m.impl("view_as_complex", TORCH_FN(densor_view_as_complex));
  m.impl("resize_", TORCH_FN(densor_resize_));
  // PyTorch has a kernel for all devices here, but it needs a part that only the CPU and CUDA have.
  m.impl("conj_physical_", torch::CppFunction::makeFromBoxedFunction<&densor_boxed_fallback>());
}

TORCH_LIBRARY_IMPL(_, PrivateUse1, m) {
  m.fallback(torch::CppFunction::makeFromBoxedFunction<&densor_boxed_fallback>());
}

static void set_callbacks(py::object on_alloc, py::object fallback) {
  delete g_py_on_alloc;
  delete g_py_fallback;
  g_py_on_alloc = new py::object(std::move(on_alloc));
  g_py_fallback = new py::object(std::move(fallback));
}

static void clear_callbacks() {
  delete g_py_on_alloc;
  g_py_on_alloc = nullptr;
  delete g_py_fallback;
  g_py_fallback = nullptr;
}

static at::Tensor make_empty_unmaterialized(
    const std::vector<int64_t>& size,
    at::ScalarType dtype) {
  bool prev = g_in_internal_alloc;
  g_in_internal_alloc = true;
  try {
    at::Tensor t(at::detail::empty_generic(
        size,
        &g_densor_allocator,
        c10::DispatchKeySet(c10::DispatchKey::PrivateUse1),
        dtype,
        c10::MemoryFormat::Contiguous));
    g_in_internal_alloc = prev;
    return t;
  } catch (...) {
    g_in_internal_alloc = prev;
    throw;
  }
}

static std::vector<uint64_t> drain_freed_storage_ids() {
  std::lock_guard<std::mutex> lock(g_freed_mutex);
  std::vector<uint64_t> out;
  out.swap(g_freed_ids);
  return out;
}

static bool is_non_privateuse1_accelerator(c10::DeviceType dt) {
  return at::accelerator::isAccelerator(dt) && dt != c10::DeviceType::PrivateUse1;
}

static std::optional<c10::Stream> get_node_stream(const torch::autograd::Node& fn) {
  const uint32_t n = fn.num_inputs();
  for (uint32_t i = 0; i < n; ++i) {
    const auto& meta = fn.input_metadata(i);
    if (!meta.was_default_constructed() && at::accelerator::isAccelerator(meta.device().type())) {
      return meta.stream();
    }
  }
  return std::nullopt;
}

static std::optional<c10::Stream> get_tensor_current_stream(const at::Tensor& t) {
  if (!t.defined()) {
    return std::nullopt;
  }
  const auto dev = t.device();
  if (!at::accelerator::isAccelerator(dev.type())) {
    return std::nullopt;
  }
  const auto* impl = c10::impl::getDeviceGuardImpl(dev.type());
  return impl->getStream(dev);
}

static void sync_streams_if_needed(
    const std::optional<c10::Stream>& src,
    const std::optional<c10::Stream>& dst) {
  if (!src.has_value() || !dst.has_value()) {
    return;
  }
  if (src->device_type() != dst->device_type() || *src == *dst) {
    return;
  }
  c10::Event ev(src->device_type());
  ev.record(*src);
  ev.block(*dst);
}

using NodePtr = decltype(std::declval<torch::autograd::Edge>().function);

template <typename T>
static NodePtr lock_pynode_cdata(const T& cdata) {
  if constexpr (requires { cdata.lock(); }) {
    return cdata.lock();
  } else {
    return cdata;
  }
}

static torch::autograd::Edge parse_edge_item(py::handle obj, bool for_root) {
  PyObject* ptr = obj.ptr();
  if (THPVariable_Check(ptr)) {
    const at::Tensor& t = THPVariable_Unpack(ptr);
    if (for_root) {
      return torch::autograd::impl::gradient_edge(t);
    }
    auto grad_fn = t.grad_fn();
    if (grad_fn) {
      return torch::autograd::Edge(std::move(grad_fn), static_cast<uint32_t>(t.output_nr()));
    }
    auto acc = torch::autograd::impl::try_get_grad_accumulator(t);
    return torch::autograd::Edge(std::move(acc), 0);
  }
  if (py::hasattr(obj, "node") && py::hasattr(obj, "output_nr")) {
    py::object node_obj = obj.attr("node");
    uint32_t output_nr = py::cast<uint32_t>(obj.attr("output_nr"));
    PyObject* nptr = node_obj.ptr();
    if (torch::autograd::THPCppFunction_Check(nptr)) {
      auto* cpp_fn = reinterpret_cast<torch::autograd::THPCppFunction*>(nptr);
      return torch::autograd::Edge(cpp_fn->cdata, output_nr);
    }
    if (THPFunction_Check(nptr)) {
      auto* py_fn = reinterpret_cast<THPFunction*>(nptr);
      return torch::autograd::Edge(lock_pynode_cdata(py_fn->cdata), output_nr);
    }
  }
  TORCH_CHECK(false, "Expected Tensor or GradientEdge in cotenant_run_backward");
}

static bool graph_has_non_privateuse1_accelerator(
    const torch::autograd::edge_list& roots,
    const torch::autograd::variable_list& grad_outputs,
    const torch::autograd::edge_list& outputs) {
  for (const auto& g : grad_outputs) {
    if (g.defined() && is_non_privateuse1_accelerator(g.device().type())) {
      return true;
    }
  }
  uint64_t min_topo_nr = std::numeric_limits<uint64_t>::max();
  for (const auto& out_edge : outputs) {
    if (out_edge.is_valid()) {
      min_topo_nr = std::min(min_topo_nr, out_edge.function->topological_nr());
      const uint32_t n = out_edge.function->num_inputs();
      for (uint32_t i = 0; i < n; ++i) {
        const auto& meta = out_edge.function->input_metadata(i);
        if (!meta.was_default_constructed() && is_non_privateuse1_accelerator(meta.device().type())) {
          return true;
        }
      }
    }
  }
  if (outputs.empty()) {
    min_topo_nr = 0;
  }

  std::unordered_set<torch::autograd::Node*> seen;
  std::vector<torch::autograd::Node*> stack;
  for (const auto& r : roots) {
    if (r.is_valid() && r.function->topological_nr() >= min_topo_nr) {
      if (seen.insert(r.function.get()).second) {
        stack.push_back(r.function.get());
      }
    }
  }
  while (!stack.empty()) {
    torch::autograd::Node* fn = stack.back();
    stack.pop_back();
    const uint32_t n = fn->num_inputs();
    for (uint32_t i = 0; i < n; ++i) {
      const auto& meta = fn->input_metadata(i);
      if (!meta.was_default_constructed() && is_non_privateuse1_accelerator(meta.device().type())) {
        return true;
      }
    }
    for (const auto& next : fn->next_edges()) {
      if (next.is_valid() && next.function->topological_nr() >= min_topo_nr) {
        if (seen.insert(next.function.get()).second) {
          stack.push_back(next.function.get());
        }
      }
    }
  }
  return false;
}

struct CotenantPendingInput {
  torch::autograd::variable_list buffer;
  std::vector<std::optional<c10::Stream>> ready_streams;
  bool has_defined = false;

  explicit CotenantPendingInput(size_t n = 0)
      : buffer(n), ready_streams(n) {}

  void add(
      size_t pos,
      at::Tensor&& var,
      const std::optional<c10::Stream>& opt_producer_stream,
      const std::optional<c10::Stream>& opt_consumer_stream) {
    if (!var.defined()) {
      return;
    }
    has_defined = true;
    TORCH_INTERNAL_ASSERT(pos < buffer.size());
    std::optional<c10::Stream> prod_stream = opt_producer_stream;
    if (!prod_stream.has_value() && at::accelerator::isAccelerator(var.device().type())) {
      prod_stream = get_tensor_current_stream(var);
    }

    auto& slot = buffer[pos];
    if (!slot.defined()) {
      slot = std::move(var);
      ready_streams[pos] = prod_stream;
      return;
    }

    std::optional<c10::Stream> accum_stream = opt_consumer_stream;
    if (!accum_stream.has_value() && at::accelerator::isAccelerator(slot.device().type())) {
      accum_stream = ready_streams[pos];
      if (!accum_stream.has_value()) {
        accum_stream = get_tensor_current_stream(slot);
      }
    }
    sync_streams_if_needed(ready_streams[pos], accum_stream);
    sync_streams_if_needed(prod_stream, accum_stream);

    c10::OptionalStreamGuard stream_guard(accum_stream);
    c10::OptionalDeviceGuard dev_guard(
        accum_stream.has_value() ? std::nullopt : std::optional<c10::Device>(slot.device()));
    if (slot.is_sparse() && !var.is_sparse()) {
      slot = var + slot;
    } else {
      slot = slot + var;
    }
    ready_streams[pos] = accum_stream;
  }
};

struct CotenantCapture {
  uint32_t input_idx;
  size_t output_idx;
};

struct CotenantExecInfo {
  bool needed = false;
  std::vector<CotenantCapture> captures;

  bool should_execute() const {
    return needed || !captures.empty();
  }
};

struct CotenantNodeKey {
  NodePtr fn;
  uint64_t seq_nr;
};

struct CotenantNodeCmp {
  bool operator()(const CotenantNodeKey& a, const CotenantNodeKey& b) const {
    return a.seq_nr < b.seq_nr;
  }
};

static py::object cotenant_run_backward(
    py::sequence tensors,
    py::sequence grad_tensors,
    bool keep_graph,
    bool create_graph,
    py::sequence inputs,
    bool allow_unused,
    bool accumulate_grad) {
  auto accel = at::accelerator::getAccelerator(false);
  if (!accel.has_value() || *accel != c10::DeviceType::PrivateUse1) {
    return py::none();
  }

  const size_t n_roots = py::len(tensors);
  const size_t n_grads = py::len(grad_tensors);
  TORCH_CHECK(n_roots == n_grads, "tensors and grad_tensors must have the same length");

  torch::autograd::edge_list roots;
  roots.reserve(n_roots);
  torch::autograd::variable_list grad_outputs;
  grad_outputs.reserve(n_roots);
  for (size_t i = 0; i < n_roots; ++i) {
    roots.push_back(parse_edge_item(tensors[i], /*for_root=*/true));
    py::object gobj = grad_tensors[i];
    if (gobj.is_none()) {
      grad_outputs.emplace_back();
    } else {
      TORCH_CHECK(THPVariable_Check(gobj.ptr()), "grad_tensors entries must be Tensor or None");
      grad_outputs.push_back(THPVariable_Unpack(gobj.ptr()));
    }
  }

  const size_t n_outputs = py::len(inputs);
  torch::autograd::edge_list outputs;
  outputs.reserve(n_outputs);
  for (size_t i = 0; i < n_outputs; ++i) {
    outputs.push_back(parse_edge_item(inputs[i], /*for_root=*/false));
  }

  if (!graph_has_non_privateuse1_accelerator(roots, grad_outputs, outputs)) {
    return py::none();
  }

  torch::autograd::variable_list captured_vars;
  if (!accumulate_grad) {
    captured_vars.resize(n_outputs);
  }

  {
    py::gil_scoped_release release;

    for (size_t i = 0; i < roots.size(); ++i) {
      TORCH_CHECK(
          roots[i].is_valid(),
          "element ",
          i,
          " of tensors does not require grad and does not have a grad_fn");
    }

    auto format_error = [](const std::string& msg) { return msg; };
    torch::autograd::validate_outputs(roots, grad_outputs, format_error);

    uint64_t min_topo_nr = std::numeric_limits<uint64_t>::max();
    if (outputs.empty()) {
      min_topo_nr = 0;
    } else {
      for (const auto& edge : outputs) {
        if (edge.is_valid()) {
          min_topo_nr = std::min(min_topo_nr, edge.function->topological_nr());
        }
      }
    }

    // Snapshot caller's active streams per accelerator device seen in inputs/roots.
    std::vector<c10::Stream> caller_streams;
    auto record_caller_stream_for_device = [&](c10::Device dev) {
      if (!at::accelerator::isAccelerator(dev.type())) {
        return;
      }
      for (const auto& cs : caller_streams) {
        if (cs.device() == dev) {
          return;
        }
      }
      const auto* impl = c10::impl::getDeviceGuardImpl(dev.type());
      caller_streams.push_back(impl->getStream(dev));
    };
    for (const auto& g : grad_outputs) {
      if (g.defined()) {
        record_caller_stream_for_device(g.device());
      }
    }

    // Step 1: Discover reachable nodes (filtered by min_topo_nr) and reverse edges.
    std::unordered_map<torch::autograd::Node*, NodePtr> node_ptrs;
    std::unordered_map<torch::autograd::Node*, std::vector<torch::autograd::Node*>> reverse_edges;
    std::vector<torch::autograd::Node*> bfs_queue;

    for (const auto& r : roots) {
      if (r.is_valid() && r.function->topological_nr() >= min_topo_nr) {
        if (node_ptrs.emplace(r.function.get(), r.function).second) {
          bfs_queue.push_back(r.function.get());
        }
      }
    }
    for (size_t idx = 0; idx < bfs_queue.size(); ++idx) {
      torch::autograd::Node* fn = bfs_queue[idx];
      const uint32_t n_in = fn->num_inputs();
      for (uint32_t i = 0; i < n_in; ++i) {
        const auto& meta = fn->input_metadata(i);
        if (!meta.was_default_constructed()) {
          record_caller_stream_for_device(meta.device());
        }
      }
      for (const auto& edge : fn->next_edges()) {
        if (!edge.is_valid() || edge.function->topological_nr() < min_topo_nr) {
          continue;
        }
        torch::autograd::Node* child = edge.function.get();
        reverse_edges[child].push_back(fn);
        if (node_ptrs.emplace(child, edge.function).second) {
          bfs_queue.push_back(child);
        }
      }
    }

    // Step 2: Build exec_info when outputs (Python `inputs=`) are specified.
    std::unordered_map<torch::autograd::Node*, CotenantExecInfo> exec_info;
    const bool use_exec_info = !outputs.empty();
    if (use_exec_info) {
      std::vector<torch::autograd::Node*> needed_worklist;
      for (size_t i = 0; i < outputs.size(); ++i) {
        const auto& edge = outputs[i];
        if (!edge.is_valid() || node_ptrs.find(edge.function.get()) == node_ptrs.end()) {
          if (!allow_unused) {
            throw std::runtime_error(
                "One of the differentiated Tensors appears to not have been used in the graph. "
                "Set allow_unused=True if this is the desired behavior.");
          }
          continue;
        }
        auto& info = exec_info[edge.function.get()];
        if (accumulate_grad) {
          if (!info.needed) {
            info.needed = true;
            needed_worklist.push_back(edge.function.get());
          }
        } else {
          if (info.captures.empty() && !info.needed) {
            needed_worklist.push_back(edge.function.get());
          }
          info.captures.push_back(CotenantCapture{edge.input_nr, i});
        }
      }
      for (size_t idx = 0; idx < needed_worklist.size(); ++idx) {
        torch::autograd::Node* cur = needed_worklist[idx];
        auto rev_it = reverse_edges.find(cur);
        if (rev_it == reverse_edges.end()) {
          continue;
        }
        for (torch::autograd::Node* parent : rev_it->second) {
          auto& pinfo = exec_info[parent];
          if (!pinfo.needed) {
            pinfo.needed = true;
            needed_worklist.push_back(parent);
          }
        }
      }
    }

    auto should_execute_node = [&](torch::autograd::Node* fn) -> bool {
      if (!use_exec_info) {
        return true;
      }
      auto it = exec_info.find(fn);
      return it != exec_info.end() && it->second.should_execute();
    };

    // Step 3: Compute in-degree dependencies over the active subgraph.
    std::unordered_map<torch::autograd::Node*, int> dependencies;
    for (torch::autograd::Node* fn : bfs_queue) {
      if (!should_execute_node(fn)) {
        continue;
      }
      if (use_exec_info && !exec_info[fn].needed) {
        continue;
      }
      for (const auto& edge : fn->next_edges()) {
        if (!edge.is_valid() || edge.function->topological_nr() < min_topo_nr) {
          continue;
        }
        if (!should_execute_node(edge.function.get())) {
          continue;
        }
        dependencies[edge.function.get()] += 1;
      }
    }

    // Step 4: Seed root inputs and initial ready queue.
    std::unordered_map<torch::autograd::Node*, CotenantPendingInput> pending;
    std::priority_queue<CotenantNodeKey, std::vector<CotenantNodeKey>, CotenantNodeCmp> ready_queue;
    std::unordered_set<torch::autograd::Node*> queued_roots;

    auto ensure_pending = [&](const NodePtr& fn) -> CotenantPendingInput& {
      auto it = pending.find(fn.get());
      if (it == pending.end()) {
        it = pending.emplace(fn.get(), CotenantPendingInput(fn->num_inputs())).first;
      }
      return it->second;
    };

    {
      torch::autograd::AutoGradMode grad_mode(create_graph);
      for (size_t i = 0; i < roots.size(); ++i) {
        const auto& r = roots[i];
        if (!r.is_valid() || !should_execute_node(r.function.get())) {
          continue;
        }
        auto& p = ensure_pending(r.function);
        auto opt_consumer = get_node_stream(*r.function);
        auto opt_prod = get_tensor_current_stream(grad_outputs[i]);
        p.add(r.input_nr, std::move(grad_outputs[i]), opt_prod, opt_consumer);
        if (dependencies[r.function.get()] == 0 && queued_roots.insert(r.function.get()).second) {
          ready_queue.push(CotenantNodeKey{r.function, r.function->sequence_nr()});
        }
      }
    }

    std::vector<c10::Stream> leaf_streams;
    auto record_leaf_stream = [&](const std::optional<c10::Stream>& opt_s) {
      if (!opt_s.has_value()) {
        return;
      }
      for (const auto& ls : leaf_streams) {
        if (ls == *opt_s) {
          return;
        }
      }
      leaf_streams.push_back(*opt_s);
    };

    auto cascade_skip = [&](torch::autograd::Node* skipped_fn) {
      std::vector<torch::autograd::Node*> skip_stack{skipped_fn};
      while (!skip_stack.empty()) {
        torch::autograd::Node* cur = skip_stack.back();
        skip_stack.pop_back();
        if (!keep_graph) {
          cur->release_variables();
        }
        if (use_exec_info && !exec_info[cur].needed) {
          continue;
        }
        for (const auto& edge : cur->next_edges()) {
          if (!edge.is_valid() || edge.function->topological_nr() < min_topo_nr) {
            continue;
          }
          if (!should_execute_node(edge.function.get())) {
            continue;
          }
          int& rem = dependencies[edge.function.get()];
          rem -= 1;
          if (rem == 0) {
            auto pit = pending.find(edge.function.get());
            if (pit != pending.end() && pit->second.has_defined) {
              ready_queue.push(CotenantNodeKey{edge.function, edge.function->sequence_nr()});
            } else {
              if (pit != pending.end()) {
                pending.erase(pit);
              }
              skip_stack.push_back(edge.function.get());
            }
          }
        }
      }
    };

    // Step 5: Execute ready backward nodes in priority order.
    while (!ready_queue.empty()) {
      CotenantNodeKey item = std::move(const_cast<CotenantNodeKey&>(ready_queue.top()));
      ready_queue.pop();
      NodePtr fn = std::move(item.fn);

      CotenantPendingInput input_buf(fn->num_inputs());
      auto pit = pending.find(fn.get());
      if (pit != pending.end()) {
        input_buf = std::move(pit->second);
        pending.erase(pit);
      }
      if (!input_buf.has_defined) {
        cascade_skip(fn.get());
        continue;
      }

      auto opt_node_stream = get_node_stream(*fn);
      for (size_t pos = 0; pos < input_buf.buffer.size(); ++pos) {
        if (!input_buf.buffer[pos].defined()) {
          continue;
        }
        if (at::accelerator::isAccelerator(input_buf.buffer[pos].device().type())) {
          sync_streams_if_needed(input_buf.ready_streams[pos], opt_node_stream);
        }
      }

      c10::OptionalStreamGuard parent_stream_guard(opt_node_stream);
      torch::autograd::AutoGradMode grad_mode(create_graph);

      torch::autograd::variable_list inputs_vec = std::move(input_buf.buffer);
      for (const auto& hook : fn->tensor_pre_hooks()) {
        inputs_vec = (*hook)(inputs_vec);
      }
      for (const auto& hook : fn->pre_hooks()) {
        inputs_vec = (*hook)(inputs_vec);
      }
      for (const auto& pair : fn->retains_grad_hooks()) {
        inputs_vec = (*pair.second)(inputs_vec);
      }

      bool should_run = true;
      if (use_exec_info) {
        const auto& info = exec_info[fn.get()];
        for (const auto& cap : info.captures) {
          if (cap.input_idx < inputs_vec.size() && inputs_vec[cap.input_idx].defined()) {
            captured_vars[cap.output_idx] = inputs_vec[cap.input_idx];
          }
        }
        should_run = info.needed;
      }

      if (!should_run) {
        continue;
      }

      const bool has_post_hooks = !fn->post_hooks().empty();
      torch::autograd::variable_list orig_inputs;
      if (has_post_hooks) {
        orig_inputs = inputs_vec;
      }

      if (!keep_graph) {
        fn->will_release_variables();
      }
      torch::autograd::variable_list outputs_vec = (*fn)(std::move(inputs_vec));
      if (!keep_graph) {
        fn->release_variables();
      }

      torch::autograd::validate_outputs(fn->next_edges(), outputs_vec, format_error);
      if (has_post_hooks) {
        for (const auto& hook : fn->post_hooks()) {
          outputs_vec = (*hook)(outputs_vec, orig_inputs);
        }
      }

      bool has_valid_next = false;
      const auto& next_edges = fn->next_edges();
      for (size_t i = 0; i < next_edges.size(); ++i) {
        const auto& edge = next_edges[i];
        if (!edge.is_valid()) {
          continue;
        }
        has_valid_next = true;
        if (edge.function->topological_nr() < min_topo_nr || !should_execute_node(edge.function.get())) {
          continue;
        }
        if (i < outputs_vec.size() && outputs_vec[i].defined()) {
          auto& child_pending = ensure_pending(edge.function);
          auto opt_consumer = get_node_stream(*edge.function);
          child_pending.add(edge.input_nr, std::move(outputs_vec[i]), opt_node_stream, opt_consumer);
        }
        int& rem = dependencies[edge.function.get()];
        rem -= 1;
        if (rem == 0) {
          auto cpit = pending.find(edge.function.get());
          if (cpit != pending.end() && cpit->second.has_defined) {
            ready_queue.push(CotenantNodeKey{edge.function, edge.function->sequence_nr()});
          } else {
            if (cpit != pending.end()) {
              pending.erase(cpit);
            }
            cascade_skip(edge.function.get());
          }
        }
      }

      if (!has_valid_next) {
        record_leaf_stream(opt_node_stream);
      }
    }

    // Step 6: Sync leaf streams with the caller's original streams before returning.
    for (const auto& ls : leaf_streams) {
      for (const auto& cs : caller_streams) {
        if (ls.device() == cs.device()) {
          sync_streams_if_needed(ls, cs);
        }
      }
    }
  }

  if (accumulate_grad) {
    return py::tuple(0);
  }
  py::tuple result(captured_vars.size());
  for (size_t i = 0; i < captured_vars.size(); ++i) {
    if (captured_vars[i].defined()) {
      result[i] = py::reinterpret_steal<py::object>(THPVariable_Wrap(captured_vars[i]));
    } else {
      result[i] = py::none();
    }
  }
  return result;
}

}  // namespace densor

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  densor::ensure_hooks_registered();
  m.def("set_callbacks", &densor::set_callbacks, "Register Python alloc and fallback dispatch callbacks");
  m.def("clear_callbacks", &densor::clear_callbacks, "Clear Python callbacks before interpreter shutdown");
  m.def("storage_id", &densor::get_tensor_storage_id, "Get unique DensorStorageMeta storage_id for a densor tensor");
  m.def("make_empty_unmaterialized", &densor::make_empty_unmaterialized,
        "Create a PrivateUse1 tensor without triggering Python allocation callback");
  m.def("drain_freed_storage_ids", &densor::drain_freed_storage_ids,
        "Drain storage IDs queued by C++ deleter");
  m.def("cotenant_run_backward", &densor::cotenant_run_backward,
        "Execute autograd backward safely when PrivateUse1 coexists with CUDA/MPS/XPU");
}
