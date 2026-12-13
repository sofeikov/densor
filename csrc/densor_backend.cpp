#include <ATen/EmptyTensor.h>
#include <ATen/detail/PrivateUse1HooksInterface.h>
#include <ATen/native/Resize.h>
#include <ATen/ops/_reshape_alias_native.h>
#include <ATen/ops/alias_native.h>
#include <ATen/ops/as_strided_native.h>
#include <ATen/ops/view_native.h>
#include <c10/core/Allocator.h>
#include <c10/core/DeviceGuard.h>
#include <c10/core/GeneratorImpl.h>
#include <c10/core/Stream.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <torch/csrc/jit/python/pybind_utils.h>
#include <torch/extension.h>
#include <torch/library.h>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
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

struct DensorAllocator final : public c10::Allocator {
  DensorAllocator() = default;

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

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  m.impl("empty.memory_format", TORCH_FN(densor_empty_memory_format));
  m.impl("empty_strided", TORCH_FN(densor_empty_strided));
  m.impl("as_strided", TORCH_FN(densor_as_strided));
  m.impl("view", TORCH_FN(densor_view));
  m.impl("_reshape_alias", TORCH_FN(densor_reshape_alias));
  m.impl("alias", TORCH_FN(densor_alias));
  m.impl("resize_", TORCH_FN(densor_resize_));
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
}
