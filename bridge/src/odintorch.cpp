#include "odintorch.h"

#include <torch/torch.h>
#include <torch/version.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

struct ot_tensor {
  torch::Tensor value;

  explicit ot_tensor(torch::Tensor v) : value(std::move(v)) {}
};

namespace {

thread_local std::string g_last_error;
thread_local bool g_error_copy_failed = false;

// An allocation failure while recording an exception must stay inside the ABI.
void set_error(const char *message) noexcept {
  try {
    g_last_error = message;
    g_error_copy_failed = false;
  } catch (...) {
    g_error_copy_failed = true;
  }
}

const torch::Tensor &value_of(const ot_tensor *t) {
  if (t == nullptr) {
    throw std::invalid_argument("null tensor handle");
  }
  return t->value;
}

torch::Tensor &mutable_value_of(ot_tensor *t) {
  if (t == nullptr) {
    throw std::invalid_argument("null tensor handle");
  }
  return t->value;
}

ot_tensor *wrap(torch::Tensor value) {
  return new ot_tensor(std::move(value));
}

// CPU-only baseline: reject GPU requests explicitly instead of pretending that
// the device exists or returning a CPU tensor for a GPU request.
torch::Device make_device(int32_t kind, int32_t index) {
  switch (kind) {
  case OT_DEVICE_CPU:
    if (index != 0) {
      throw std::invalid_argument("CPU device index must be 0");
    }
    return torch::Device(torch::kCPU);
  case OT_DEVICE_CUDA:
    throw std::runtime_error(
        "CUDA device requested, but this bridge build enables only the CPU "
        "backend");
  case OT_DEVICE_ROCM:
    throw std::runtime_error(
        "ROCm/HIP device requested, but ROCm execution has not been enabled or "
        "verified in this build; only the CPU backend is available");
  default:
    throw std::invalid_argument("unknown device kind id " +
                                std::to_string(kind));
  }
}

torch::ScalarType parse_dtype(int32_t dtype) {
  switch (dtype) {
  case OT_DTYPE_F32:
    return torch::kFloat32;
  case OT_DTYPE_F64:
    return torch::kFloat64;
  case OT_DTYPE_I64:
    return torch::kInt64;
  case OT_DTYPE_I32:
    return torch::kInt32;
  default:
    throw std::invalid_argument("unknown dtype id " + std::to_string(dtype));
  }
}

int32_t dtype_id(torch::ScalarType dtype) {
  switch (dtype) {
  case torch::kFloat32:
    return OT_DTYPE_F32;
  case torch::kFloat64:
    return OT_DTYPE_F64;
  case torch::kInt64:
    return OT_DTYPE_I64;
  case torch::kInt32:
    return OT_DTYPE_I32;
  default:
    throw std::invalid_argument(
        "tensor has a dtype outside the OdinTORCH ABI (only F32, F64, I64, "
        "I32 are supported)");
  }
}

size_t dtype_size(torch::ScalarType dtype) {
  switch (dtype) {
  case torch::kFloat32:
    return sizeof(float);
  case torch::kFloat64:
    return sizeof(double);
  case torch::kInt64:
    return sizeof(int64_t);
  case torch::kInt32:
    return sizeof(int32_t);
  default:
    throw std::invalid_argument(
        "tensor has a dtype outside the OdinTORCH ABI (only F32, F64, I64, "
        "I32 are supported)");
  }
}

int32_t device_kind_id(torch::DeviceType type) {
  switch (type) {
  case c10::DeviceType::CPU:
    return OT_DEVICE_CPU;
  case c10::DeviceType::CUDA:
    return OT_DEVICE_CUDA;
  case c10::DeviceType::HIP:
    return OT_DEVICE_ROCM;
  default:
    throw std::invalid_argument(
        "tensor is on a device type outside the OdinTORCH ABI");
  }
}

torch::TensorOptions make_options(int32_t dtype, int32_t device_kind,
                                  int32_t device_index) {
  return torch::TensorOptions()
      .dtype(parse_dtype(dtype))
      .device(make_device(device_kind, device_index));
}

torch::Tensor finish_creation(torch::Tensor value, bool requires_grad) {
  if (requires_grad) {
    value.set_requires_grad(true);
  }
  return value;
}

// Borrow the caller's dimensions only for the duration of the C call.
at::IntArrayRef read_shape(const int64_t *shape, size_t rank, bool allow_infer) {
  if (rank > 64) {
    throw std::invalid_argument("tensor rank exceeds the bridge limit of 64");
  }
  if (rank > 0 && shape == nullptr) {
    throw std::invalid_argument("shape pointer is null for a non-zero rank");
  }
  for (size_t i = 0; i < rank; ++i) {
    const int64_t dim = shape[i];
    if (dim < 0 && !(allow_infer && dim == -1)) {
      if (allow_infer) {
        throw std::invalid_argument(
            "reshape shape contains a negative dimension other than -1");
      }
      throw std::invalid_argument(
          "shape contains a negative dimension in a creation call");
    }
  }
  return {shape, rank};
}

// Only creation shapes (validated without -1) have a known element count.
int64_t numel_from_dims(at::IntArrayRef dims) {
  int64_t count = 1;
  for (int64_t dim : dims) {
    if (dim != 0 && count > std::numeric_limits<int64_t>::max() / dim) {
      throw std::invalid_argument("tensor element count overflows int64");
    }
    count *= dim;
  }
  return count;
}

int64_t normalize_dim(int64_t dim, int64_t rank) {
  if (rank == 0) {
    throw std::invalid_argument("scalar tensor has no dimensions");
  }
  if (dim < 0) {
    dim += rank;
  }
  if (dim < 0 || dim >= rank) {
    throw std::out_of_range("dimension out of range for tensor rank " +
                            std::to_string(rank));
  }
  return dim;
}

template <typename T>
ot_tensor *tensor_from_typed_data(const T *data, const int64_t *shape,
                                  size_t rank, int32_t dtype,
                                  int32_t device_kind, int32_t device_index,
                                  bool requires_grad, torch::ScalarType source) {
  const auto dims = read_shape(shape, rank, false);
  const int64_t count = numel_from_dims(dims);
  const auto options = make_options(dtype, device_kind, device_index);
  if (count == 0) {
    return wrap(finish_creation(torch::empty(dims, options), requires_grad));
  }
  if (data == nullptr) {
    throw std::invalid_argument("data pointer is null for a non-empty tensor");
  }
  // from_blob does not own the caller's buffer. Clone before returning so the
  // tensor owns its storage regardless of the caller's buffer lifetime.
  torch::Tensor source_tensor =
      torch::from_blob(const_cast<T *>(data), dims,
                       torch::TensorOptions().dtype(source))
          .clone();
  torch::Tensor result = source_tensor.to(options);
  return wrap(finish_creation(std::move(result), requires_grad));
}

#define OT_BEGIN                                                               \
  try {                                                                        \
    ot_clear_error();

#define OT_END(value)                                                          \
  }                                                                            \
  catch (const c10::Error &e) {                                                \
    set_error(e.what_without_backtrace());                                     \
    return value;                                                              \
  }                                                                            \
  catch (const std::exception &e) {                                            \
    set_error(e.what());                                                       \
    return value;                                                              \
  }                                                                            \
  catch (...) {                                                                \
    set_error("unknown C++ exception");                                        \
    return value;                                                              \
  }

#define OT_END_VOID()                                                          \
  }                                                                            \
  catch (const c10::Error &e) {                                                \
    set_error(e.what_without_backtrace());                                     \
  }                                                                            \
  catch (const std::exception &e) {                                            \
    set_error(e.what());                                                       \
  }                                                                            \
  catch (...) {                                                                \
    set_error("unknown C++ exception");                                        \
  }

torch::Scalar integer_scalar_for(const torch::Tensor &t, int64_t value) {
  switch (t.scalar_type()) {
  case torch::kInt32:
    return torch::Scalar(static_cast<int32_t>(value));
  case torch::kInt64:
    return torch::Scalar(value);
  case torch::kFloat32:
    return torch::Scalar(static_cast<float>(value));
  case torch::kFloat64:
    return torch::Scalar(static_cast<double>(value));
  default:
    throw std::invalid_argument(
        "integer scalar operation requires F32, F64, I64 or I32 tensor");
  }
}

} // namespace

extern "C" {

uint32_t ot_abi_version(void) { return ODINTORCH_ABI_VERSION; }

const char *ot_libtorch_version(void) { return TORCH_VERSION; }

const char *ot_last_error(void) {
  if (g_error_copy_failed) {
    return "OdinTORCH could not allocate the native error message";
  }
  return g_last_error.empty() ? nullptr : g_last_error.c_str();
}

void ot_clear_error(void) {
  g_last_error.clear();
  g_error_copy_failed = false;
}

bool ot_device_available(int32_t kind) {
  OT_BEGIN
  switch (kind) {
  case OT_DEVICE_CPU:
    return true;
  case OT_DEVICE_CUDA:
  case OT_DEVICE_ROCM:
    return false;
  default:
    throw std::invalid_argument("unknown device kind id " +
                                std::to_string(kind));
  }
  OT_END(false)
}

int32_t ot_device_count(int32_t kind) {
  OT_BEGIN
  switch (kind) {
  case OT_DEVICE_CPU:
    return 1;
  case OT_DEVICE_CUDA:
  case OT_DEVICE_ROCM:
    return 0;
  default:
    throw std::invalid_argument("unknown device kind id " +
                                std::to_string(kind));
  }
  OT_END(-1)
}

ot_tensor *ot_tensor_zeros(const int64_t *shape, size_t rank, int32_t dtype,
                           int32_t device_kind, int32_t device_index,
                           bool requires_grad) {
  OT_BEGIN
  const auto dims = read_shape(shape, rank, false);
  (void)numel_from_dims(dims);
  auto options = make_options(dtype, device_kind, device_index);
  return wrap(finish_creation(torch::zeros(dims, options), requires_grad));
  OT_END(nullptr)
}

ot_tensor *ot_tensor_ones(const int64_t *shape, size_t rank, int32_t dtype,
                          int32_t device_kind, int32_t device_index,
                          bool requires_grad) {
  OT_BEGIN
  const auto dims = read_shape(shape, rank, false);
  (void)numel_from_dims(dims);
  auto options = make_options(dtype, device_kind, device_index);
  return wrap(finish_creation(torch::ones(dims, options), requires_grad));
  OT_END(nullptr)
}

ot_tensor *ot_tensor_full(const int64_t *shape, size_t rank, double value,
                          int32_t dtype, int32_t device_kind,
                          int32_t device_index, bool requires_grad) {
  OT_BEGIN
  const auto dims = read_shape(shape, rank, false);
  (void)numel_from_dims(dims);
  auto options = make_options(dtype, device_kind, device_index);
  return wrap(finish_creation(
      torch::full(dims, torch::Scalar(value), options), requires_grad));
  OT_END(nullptr)
}

ot_tensor *ot_tensor_eye(int64_t n, int32_t dtype, int32_t device_kind,
                         int32_t device_index) {
  OT_BEGIN
  if (n < 0) {
    throw std::invalid_argument("eye size must be non-negative");
  }
  auto options = make_options(dtype, device_kind, device_index);
  return wrap(torch::eye(n, options));
  OT_END(nullptr)
}

ot_tensor *ot_tensor_arange(double start, double end, double step,
                            int32_t dtype, int32_t device_kind,
                            int32_t device_index) {
  OT_BEGIN
  if (step == 0.0) {
    throw std::invalid_argument("arange step must be non-zero");
  }
  auto options = make_options(dtype, device_kind, device_index);
  return wrap(torch::arange(torch::Scalar(start), torch::Scalar(end),
                            torch::Scalar(step), options));
  OT_END(nullptr)
}

ot_tensor *ot_tensor_from_f32(const float *data, const int64_t *shape,
                              size_t rank, int32_t dtype, int32_t device_kind,
                              int32_t device_index, bool requires_grad) {
  OT_BEGIN
  return tensor_from_typed_data<float>(data, shape, rank, dtype, device_kind,
                                        device_index, requires_grad,
                                        torch::kFloat32);
  OT_END(nullptr)
}

ot_tensor *ot_tensor_from_f64(const double *data, const int64_t *shape,
                              size_t rank, int32_t dtype, int32_t device_kind,
                              int32_t device_index, bool requires_grad) {
  OT_BEGIN
  return tensor_from_typed_data<double>(data, shape, rank, dtype, device_kind,
                                         device_index, requires_grad,
                                         torch::kFloat64);
  OT_END(nullptr)
}

ot_tensor *ot_tensor_from_i64(const int64_t *data, const int64_t *shape,
                              size_t rank, int32_t dtype, int32_t device_kind,
                              int32_t device_index, bool requires_grad) {
  OT_BEGIN
  return tensor_from_typed_data<int64_t>(data, shape, rank, dtype, device_kind,
                                          device_index, requires_grad,
                                          torch::kInt64);
  OT_END(nullptr)
}

ot_tensor *ot_tensor_from_i32(const int32_t *data, const int64_t *shape,
                              size_t rank, int32_t dtype, int32_t device_kind,
                              int32_t device_index, bool requires_grad) {
  OT_BEGIN
  return tensor_from_typed_data<int32_t>(data, shape, rank, dtype, device_kind,
                                         device_index, requires_grad,
                                         torch::kInt32);
  OT_END(nullptr)
}

int32_t ot_tensor_rank(const ot_tensor *t) {
  OT_BEGIN
  return static_cast<int32_t>(value_of(t).dim());
  OT_END(-1)
}

int64_t ot_tensor_numel(const ot_tensor *t) {
  OT_BEGIN
  return value_of(t).numel();
  OT_END(-1)
}

int64_t ot_tensor_dim(const ot_tensor *t, size_t dim) {
  OT_BEGIN
  const auto &value = value_of(t);
  if (dim >= static_cast<size_t>(value.dim())) {
    throw std::out_of_range("shape dimension index out of range");
  }
  return value.size(static_cast<int64_t>(dim));
  OT_END(-1)
}

int32_t ot_tensor_dtype(const ot_tensor *t) {
  OT_BEGIN
  return dtype_id(value_of(t).scalar_type());
  OT_END(-1)
}

int32_t ot_tensor_device_kind(const ot_tensor *t) {
  OT_BEGIN
  return device_kind_id(value_of(t).device().type());
  OT_END(-1)
}

int32_t ot_tensor_device_index(const ot_tensor *t) {
  OT_BEGIN
  const auto device = value_of(t).device();
  return device.has_index() ? static_cast<int32_t>(device.index()) : 0;
  OT_END(-1)
}

int32_t ot_tensor_requires_grad(const ot_tensor *t) {
  OT_BEGIN
  return value_of(t).requires_grad() ? 1 : 0;
  OT_END(-1)
}

int32_t ot_tensor_is_leaf(const ot_tensor *t) {
  OT_BEGIN
  return value_of(t).is_leaf() ? 1 : 0;
  OT_END(-1)
}

int32_t ot_tensor_is_contiguous(const ot_tensor *t) {
  OT_BEGIN
  return value_of(t).is_contiguous() ? 1 : 0;
  OT_END(-1)
}

bool ot_tensor_inspect_metadata(const ot_tensor *t, ot_tensor_metadata *out) {
  OT_BEGIN
  if (out == nullptr) {
    throw std::invalid_argument("metadata output pointer is null");
  }
  const auto &value = value_of(t);
  const int64_t rank = value.dim();
  if (rank < 0 || rank > 64) {
    throw std::out_of_range("tensor rank exceeds metadata limit of 64");
  }
  std::memset(out, 0, sizeof(*out));
  out->rank = rank;
  for (int64_t i = 0; i < rank; ++i) {
    out->shape[i] = value.size(i);
    out->strides[i] = value.stride(i);
  }
  out->storage_offset = value.storage_offset();
  out->numel = value.numel();
  out->dtype = dtype_id(value.scalar_type());
  out->device_kind = device_kind_id(value.device().type());
  out->device_index = value.device().has_index()
                          ? static_cast<int64_t>(value.device().index())
                          : 0;
  return true;
  OT_END(false)
}

bool ot_tensor_item_f64(const ot_tensor *t, double *out) {
  OT_BEGIN
  if (out == nullptr) {
    throw std::invalid_argument("output pointer is null");
  }
  const auto &value = value_of(t);
  if (value.numel() != 1) {
    throw std::invalid_argument("item_f64 requires a tensor with one element");
  }
  switch (value.scalar_type()) {
  case torch::kFloat32:
  case torch::kFloat64:
    *out = value.item<double>();
    break;
  case torch::kInt64:
    *out = static_cast<double>(value.item<int64_t>());
    break;
  case torch::kInt32:
    *out = static_cast<double>(value.item<int32_t>());
    break;
  default:
    (void)dtype_id(value.scalar_type());
    break;
  }
  return true;
  OT_END(false)
}

bool ot_tensor_item_i64(const ot_tensor *t, int64_t *out) {
  OT_BEGIN
  if (out == nullptr) {
    throw std::invalid_argument("output pointer is null");
  }
  const auto &value = value_of(t);
  if (value.numel() != 1) {
    throw std::invalid_argument("item_i64 requires a tensor with one element");
  }
  switch (value.scalar_type()) {
  case torch::kInt64:
    *out = value.item<int64_t>();
    break;
  case torch::kInt32:
    *out = static_cast<int64_t>(value.item<int32_t>());
    break;
  case torch::kFloat32:
  case torch::kFloat64: {
    const double number = value.item<double>();
    // INT64_MAX rounds up to 2^63 as a double. Use an exclusive upper bound.
    if (!std::isfinite(number) || number < -0x1p63 || number >= 0x1p63) {
      throw std::out_of_range("item_i64 requires a finite value in int64 range");
    }
    *out = static_cast<int64_t>(number);
    break;
  }
  default:
    (void)dtype_id(value.scalar_type());
    break;
  }
  return true;
  OT_END(false)
}

bool ot_tensor_copy_data(const ot_tensor *t, void *out, size_t out_bytes) {
  OT_BEGIN
  const auto &value = value_of(t);
  const size_t element_size = dtype_size(value.scalar_type());
  const int64_t count_signed = value.numel();
  if (count_signed < 0) {
    throw std::runtime_error("tensor has a negative element count");
  }
  const size_t count = static_cast<size_t>(count_signed);
  if (count > std::numeric_limits<size_t>::max() / element_size) {
    throw std::runtime_error("tensor byte size overflows size_t");
  }
  const size_t needed = count * element_size;
  if (out_bytes < needed) {
    throw std::invalid_argument(
        "output buffer is too small: need " + std::to_string(needed) +
        " bytes, got " + std::to_string(out_bytes));
  }
  if (needed == 0) {
    return true;
  }
  if (out == nullptr) {
    throw std::invalid_argument("output buffer is null for a non-empty tensor");
  }
  // Always copy through a contiguous CPU buffer. This is an explicit copy, not
  // zero-copy sharing, and it also gives defined behavior for strided views.
  torch::Tensor source =
      value.device().is_cpu() ? value.contiguous() : value.cpu().contiguous();
  std::memcpy(out, source.data_ptr(), needed);
  return true;
  OT_END(false)
}

bool ot_tensor_zero_data(ot_tensor *t) {
  OT_BEGIN
  auto &value = mutable_value_of(t);
  torch::NoGradGuard no_grad;
  value.zero_();
  return true;
  OT_END(false)
}

void ot_tensor_free(ot_tensor *t) {
  try {
    delete t;
  OT_END_VOID()
}

ot_tensor *ot_tensor_clone(const ot_tensor *t) {
  OT_BEGIN
  // Odin-owned clone semantics: compact contiguous storage at offset zero.
  return wrap(value_of(t).contiguous().clone());
  OT_END(nullptr)
}

ot_tensor *ot_tensor_detach(const ot_tensor *t) {
  OT_BEGIN
  return wrap(value_of(t).detach());
  OT_END(nullptr)
}

ot_tensor *ot_tensor_reshape(const ot_tensor *t, const int64_t *shape,
                             size_t rank) {
  OT_BEGIN
  const auto dims = read_shape(shape, rank, true);
  return wrap(value_of(t).reshape(dims));
  OT_END(nullptr)
}

ot_tensor *ot_tensor_transpose(const ot_tensor *t, int64_t dim0, int64_t dim1) {
  OT_BEGIN
  const auto &value = value_of(t);
  const int64_t d0 = normalize_dim(dim0, value.dim());
  const int64_t d1 = normalize_dim(dim1, value.dim());
  return wrap(value.transpose(d0, d1));
  OT_END(nullptr)
}

ot_tensor *ot_tensor_contiguous(const ot_tensor *t) {
  OT_BEGIN
  return wrap(value_of(t).contiguous());
  OT_END(nullptr)
}

ot_tensor *ot_tensor_to_dtype(const ot_tensor *t, int32_t dtype) {
  OT_BEGIN
  // Odin-owned dtype conversion semantics: compact contiguous offset-zero output.
  return wrap(value_of(t).contiguous().clone().to(parse_dtype(dtype)));
  OT_END(nullptr)
}

ot_tensor *ot_tensor_to_device(const ot_tensor *t, int32_t device_kind,
                               int32_t device_index) {
  OT_BEGIN
  return wrap(value_of(t).to(make_device(device_kind, device_index)));
  OT_END(nullptr)
}

ot_tensor *ot_tensor_slice(const ot_tensor *t, int64_t dim, int64_t start,
                           int64_t end, int64_t step) {
  OT_BEGIN
  const auto &value = value_of(t);
  const int64_t d = normalize_dim(dim, value.dim());
  return wrap(value.slice(d, start, end, step));
  OT_END(nullptr)
}

ot_tensor *ot_tensor_index_select(const ot_tensor *t, int64_t dim,
                                  const ot_tensor *index) {
  OT_BEGIN
  const auto &value = value_of(t);
  const int64_t d = normalize_dim(dim, value.dim());
  return wrap(value.index_select(d, value_of(index)));
  OT_END(nullptr)
}

ot_tensor *ot_tensor_add(const ot_tensor *a, const ot_tensor *b) {
  OT_BEGIN
  return wrap(value_of(a) + value_of(b));
  OT_END(nullptr)
}

ot_tensor *ot_tensor_sub(const ot_tensor *a, const ot_tensor *b) {
  OT_BEGIN
  return wrap(value_of(a) - value_of(b));
  OT_END(nullptr)
}

ot_tensor *ot_tensor_mul(const ot_tensor *a, const ot_tensor *b) {
  OT_BEGIN
  return wrap(value_of(a) * value_of(b));
  OT_END(nullptr)
}

ot_tensor *ot_tensor_div(const ot_tensor *a, const ot_tensor *b) {
  OT_BEGIN
  return wrap(value_of(a) / value_of(b));
  OT_END(nullptr)
}

ot_tensor *ot_tensor_matmul(const ot_tensor *a, const ot_tensor *b) {
  OT_BEGIN
  return wrap(value_of(a).matmul(value_of(b)));
  OT_END(nullptr)
}

ot_tensor *ot_tensor_add_scalar(const ot_tensor *a, double value) {
  OT_BEGIN
  return wrap(value_of(a) + torch::Scalar(value));
  OT_END(nullptr)
}

ot_tensor *ot_tensor_sub_scalar(const ot_tensor *a, double value) {
  OT_BEGIN
  return wrap(value_of(a) - torch::Scalar(value));
  OT_END(nullptr)
}

ot_tensor *ot_tensor_mul_scalar(const ot_tensor *a, double value) {
  OT_BEGIN
  return wrap(value_of(a) * torch::Scalar(value));
  OT_END(nullptr)
}

ot_tensor *ot_tensor_div_scalar(const ot_tensor *a, double value) {
  OT_BEGIN
  return wrap(value_of(a) / torch::Scalar(value));
  OT_END(nullptr)
}

ot_tensor *ot_tensor_pow_scalar(const ot_tensor *a, double exponent) {
  OT_BEGIN
  return wrap(value_of(a).pow(torch::Scalar(exponent)));
  OT_END(nullptr)
}

ot_tensor *ot_tensor_add_scalar_i64(const ot_tensor *a, int64_t value) {
  OT_BEGIN
  const auto &t = value_of(a);
  return wrap(t + integer_scalar_for(t, value));
  OT_END(nullptr)
}

ot_tensor *ot_tensor_sub_scalar_i64(const ot_tensor *a, int64_t value) {
  OT_BEGIN
  const auto &t = value_of(a);
  return wrap(t - integer_scalar_for(t, value));
  OT_END(nullptr)
}

ot_tensor *ot_tensor_mul_scalar_i64(const ot_tensor *a, int64_t value) {
  OT_BEGIN
  const auto &t = value_of(a);
  return wrap(t * integer_scalar_for(t, value));
  OT_END(nullptr)
}

ot_tensor *ot_tensor_neg(const ot_tensor *a) {
  OT_BEGIN
  return wrap(-value_of(a));
  OT_END(nullptr)
}

ot_tensor *ot_tensor_abs(const ot_tensor *a) {
  OT_BEGIN
  return wrap(value_of(a).abs());
  OT_END(nullptr)
}

ot_tensor *ot_tensor_exp(const ot_tensor *a) {
  OT_BEGIN
  return wrap(value_of(a).exp());
  OT_END(nullptr)
}

ot_tensor *ot_tensor_log(const ot_tensor *a) {
  OT_BEGIN
  return wrap(value_of(a).log());
  OT_END(nullptr)
}

ot_tensor *ot_tensor_sqrt(const ot_tensor *a) {
  OT_BEGIN
  return wrap(value_of(a).sqrt());
  OT_END(nullptr)
}

ot_tensor *ot_tensor_sin(const ot_tensor *a) {
  OT_BEGIN
  return wrap(value_of(a).sin());
  OT_END(nullptr)
}

ot_tensor *ot_tensor_cos(const ot_tensor *a) {
  OT_BEGIN
  return wrap(value_of(a).cos());
  OT_END(nullptr)
}

ot_tensor *ot_tensor_sum_all(const ot_tensor *a) {
  OT_BEGIN
  return wrap(value_of(a).sum());
  OT_END(nullptr)
}

ot_tensor *ot_tensor_sum_dim(const ot_tensor *a, int64_t dim, bool keepdim) {
  OT_BEGIN
  const auto &value = value_of(a);
  if (value.dim() == 0) {
    if (dim != 0 && dim != -1) {
      throw std::out_of_range("dimension out of range for scalar tensor");
    }
    return wrap(value.unsqueeze(0).sum(0, false));
  }
  const int64_t d = normalize_dim(dim, value.dim());
  return wrap(value.sum(at::IntArrayRef(&d, 1), keepdim));
  OT_END(nullptr)
}

ot_tensor *ot_tensor_mean_all(const ot_tensor *a) {
  OT_BEGIN
  return wrap(value_of(a).mean());
  OT_END(nullptr)
}

ot_tensor *ot_tensor_mean_dim(const ot_tensor *a, int64_t dim, bool keepdim) {
  OT_BEGIN
  const auto &value = value_of(a);
  if (value.dim() == 0) {
    if (dim != 0 && dim != -1) {
      throw std::out_of_range("dimension out of range for scalar tensor");
    }
    return wrap(value.unsqueeze(0).mean(0, false));
  }
  const int64_t d = normalize_dim(dim, value.dim());
  return wrap(value.mean(at::IntArrayRef(&d, 1), keepdim));
  OT_END(nullptr)
}

ot_tensor *ot_tensor_min_all(const ot_tensor *a) {
  OT_BEGIN
  return wrap(value_of(a).min());
  OT_END(nullptr)
}

ot_tensor *ot_tensor_max_all(const ot_tensor *a) {
  OT_BEGIN
  return wrap(value_of(a).max());
  OT_END(nullptr)
}

ot_tensor *ot_tensor_argmax(const ot_tensor *a, int64_t dim, bool keepdim) {
  OT_BEGIN
  const auto &value = value_of(a);
  if (value.dim() == 0) {
    if (dim != 0 && dim != -1) {
      throw std::out_of_range("dimension out of range for scalar tensor");
    }
    return wrap(torch::zeros({}, value.options().dtype(torch::kInt64)));
  }
  const int64_t d = normalize_dim(dim, value.dim());
  return wrap(value.argmax(d, keepdim));
  OT_END(nullptr)
}

bool ot_grad_enabled(void) {
  OT_BEGIN
  return torch::GradMode::is_enabled();
  OT_END(false)
}

bool ot_set_grad_enabled(bool enabled) {
  OT_BEGIN
  const bool previous = torch::GradMode::is_enabled();
  torch::GradMode::set_enabled(enabled);
  return previous;
  OT_END(false)
}

bool ot_tensor_set_requires_grad(ot_tensor *t, bool requires_grad) {
  OT_BEGIN
  auto &value = mutable_value_of(t);
  if (!requires_grad && !value.is_leaf()) {
    throw std::invalid_argument(
        "cannot disable gradients on a non-leaf tensor; use detach instead");
  }
  value.set_requires_grad(requires_grad);
  return true;
  OT_END(false)
}

bool ot_tensor_retain_grad(ot_tensor *t) {
  OT_BEGIN
  mutable_value_of(t).retain_grad();
  return true;
  OT_END(false)
}

bool ot_tensor_backward_ex(ot_tensor *t, const ot_tensor *gradient,
                           bool retain_graph, bool create_graph) {
  OT_BEGIN
  auto &value = mutable_value_of(t);
  const torch::Tensor grad_tensor =
      gradient == nullptr ? torch::Tensor() : value_of(gradient);
  // Reject broadcastable seeds before autograd can accumulate or free the graph.
  if (grad_tensor.defined() && grad_tensor.sizes() != value.sizes()) {
    throw std::invalid_argument("backward gradient shape must match output shape");
  }
  value.backward(grad_tensor, retain_graph, create_graph);
  return true;
  OT_END(false)
}

bool ot_tensor_backward(ot_tensor *t, const ot_tensor *gradient) {
  return ot_tensor_backward_ex(t, gradient, false, false);
}

bool ot_tensor_zero_grad(ot_tensor *t) {
  OT_BEGIN
  auto &grad = mutable_value_of(t).mutable_grad();
  if (grad.defined()) {
    grad.zero_();
  }
  return true;
  OT_END(false)
}

bool ot_tensor_clear_grad(ot_tensor *t) {
  OT_BEGIN
  // Drop only this reference. Handles returned by ot_tensor_grad still own
  // their tensors and can be used for a subsequent backward pass.
  mutable_value_of(t).mutable_grad().reset();
  return true;
  OT_END(false)
}

int32_t ot_tensor_has_grad(const ot_tensor *t) {
  OT_BEGIN
  const auto &value = value_of(t);
  if (!value.is_leaf() && !value.retains_grad()) {
    return 0;
  }
  return value.grad().defined() ? 1 : 0;
  OT_END(-1)
}

ot_tensor *ot_tensor_grad(const ot_tensor *t) {
  OT_BEGIN
  const auto &value = value_of(t);
  // Only leaf tensors and non-leaves marked with retain_grad() accumulate
  // .grad(). Avoid LibTorch's warning on unretained non-leaf .grad access.
  if (!value.is_leaf() && !value.retains_grad()) {
    return nullptr;
  }
  const auto &grad = value.grad();
  if (!grad.defined()) {
    return nullptr;
  }
  return wrap(grad);
  OT_END(nullptr)
}

} // extern "C"
