/*
 * OdinTORCH C ABI.
 *
 * This is a small, hand-written C surface over the LibTorch C++ API.
 * LibTorch does not ship a stable C tensor ABI, so this header is the
 * compatibility boundary. Synchronize concurrent mutation and destruction
 * of shared tensors. Error messages and gradient mode are thread-local.
 *
 * Memory ownership:
 *   - Each non-NULL tensor result is a new handle. Free it exactly once with
 *     ot_tensor_free(). Copying a pointer does not acquire another handle.
 *   - Other calls borrow their input handles. Results can share storage
 *     with inputs, including views and gradient handles.
 *   - The caller owns all shape, input data and output buffers. The bridge
 *     only borrows them during the call. Never free diagnostic strings.
 *
 * Error convention:
 *   - Failure returns NULL for handles, -1 for signed integer queries and
 *     false for bool functions. Some queries also return false on success.
 *   - Read ot_last_error() before the next operation on this thread. It
 *     returns NULL when clear. ot_tensor_free() preserves a pending error.
 *   - ot_tensor_grad() returns NULL without an error when no gradient is
 *     available, including for a non-leaf without retain_grad().
 */
#ifndef ODINTORCH_H
#define ODINTORCH_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ODINTORCH_ABI_VERSION 1u

/* Opaque tensor wrapper around one torch::Tensor. */
typedef struct ot_tensor ot_tensor;

/* Verification-only metadata record. Providers report their actual output
 * here so Odin can independently validate it against Odin-owned expectations.
 * This record never supplies tensor metadata or semantics to the caller. */
typedef struct ot_tensor_metadata {
  int64_t rank;
  int64_t shape[64];
  int64_t strides[64];
  int64_t storage_offset;
  int64_t numel;
  int64_t dtype;
  int64_t device_kind;
  int64_t device_index;
} ot_tensor_metadata;

enum ot_dtype {
  OT_DTYPE_F32 = 0,
  OT_DTYPE_F64 = 1,
  OT_DTYPE_I64 = 2,
  OT_DTYPE_I32 = 3
};

enum ot_device_kind {
  OT_DEVICE_CPU = 0,
  OT_DEVICE_CUDA = 1,
  OT_DEVICE_ROCM = 2
};

/* Diagnostics. */
uint32_t ot_abi_version(void);
const char *ot_libtorch_version(void);
const char *ot_last_error(void);
void ot_clear_error(void);

/* Backend queries. GPU backends are disabled in the CPU-only baseline. */
bool ot_device_available(int32_t kind);
int32_t ot_device_count(int32_t kind);

/* Provide rank dimensions (NULL allowed for a scalar of rank zero).
 * ot_tensor_from_* copies product(shape) row-major source elements. A scalar
 * requires one element. Only empty tensors accept a NULL data pointer. */
ot_tensor *ot_tensor_zeros(const int64_t *shape, size_t rank, int32_t dtype,
                           int32_t device_kind, int32_t device_index,
                           bool requires_grad);
ot_tensor *ot_tensor_ones(const int64_t *shape, size_t rank, int32_t dtype,
                          int32_t device_kind, int32_t device_index,
                          bool requires_grad);
ot_tensor *ot_tensor_full(const int64_t *shape, size_t rank, double value,
                          int32_t dtype, int32_t device_kind,
                          int32_t device_index, bool requires_grad);
ot_tensor *ot_tensor_eye(int64_t n, int32_t dtype, int32_t device_kind,
                         int32_t device_index);
ot_tensor *ot_tensor_arange(double start, double end, double step,
                            int32_t dtype, int32_t device_kind,
                            int32_t device_index);
ot_tensor *ot_tensor_from_f32(const float *data, const int64_t *shape,
                              size_t rank, int32_t dtype, int32_t device_kind,
                              int32_t device_index, bool requires_grad);
ot_tensor *ot_tensor_from_f64(const double *data, const int64_t *shape,
                              size_t rank, int32_t dtype, int32_t device_kind,
                              int32_t device_index, bool requires_grad);
ot_tensor *ot_tensor_from_i64(const int64_t *data, const int64_t *shape,
                              size_t rank, int32_t dtype, int32_t device_kind,
                              int32_t device_index, bool requires_grad);
ot_tensor *ot_tensor_from_i32(const int32_t *data, const int64_t *shape,
                              size_t rank, int32_t dtype, int32_t device_kind,
                              int32_t device_index, bool requires_grad);

/* Metadata. */
int32_t ot_tensor_rank(const ot_tensor *t);
int64_t ot_tensor_numel(const ot_tensor *t);
int64_t ot_tensor_dim(const ot_tensor *t, size_t dim);
int32_t ot_tensor_dtype(const ot_tensor *t);
int32_t ot_tensor_device_kind(const ot_tensor *t);
int32_t ot_tensor_device_index(const ot_tensor *t);
int32_t ot_tensor_requires_grad(const ot_tensor *t);
int32_t ot_tensor_is_leaf(const ot_tensor *t);
int32_t ot_tensor_is_contiguous(const ot_tensor *t);
/* Fill actual metadata for independent provider-output verification. */
bool ot_tensor_inspect_metadata(const ot_tensor *t, ot_tensor_metadata *out);

/* item_* requires one element. copy_data writes contiguous row-major bytes
 * in the tensor dtype. Supply at least numel * element_size writable bytes. */
bool ot_tensor_item_f64(const ot_tensor *t, double *out);
/* Truncate toward zero. Nonfinite and out-of-range inputs leave out unchanged. */
bool ot_tensor_item_i64(const ot_tensor *t, int64_t *out);
bool ot_tensor_copy_data(const ot_tensor *t, void *out, size_t out_bytes);
/* Zero all elements in place without recording autograd history. Primitive
 * used by Odin-owned gradient lifecycle (Odin zero_grad). */
bool ot_tensor_zero_data(ot_tensor *t);
void ot_tensor_free(ot_tensor *t);

/* Shape, layout and device operations. */
ot_tensor *ot_tensor_clone(const ot_tensor *t);
ot_tensor *ot_tensor_detach(const ot_tensor *t);
ot_tensor *ot_tensor_reshape(const ot_tensor *t, const int64_t *shape,
                             size_t rank);
ot_tensor *ot_tensor_transpose(const ot_tensor *t, int64_t dim0, int64_t dim1);
ot_tensor *ot_tensor_contiguous(const ot_tensor *t);
ot_tensor *ot_tensor_to_dtype(const ot_tensor *t, int32_t dtype);
ot_tensor *ot_tensor_to_device(const ot_tensor *t, int32_t device_kind,
                               int32_t device_index);
ot_tensor *ot_tensor_slice(const ot_tensor *t, int64_t dim, int64_t start,
                           int64_t end, int64_t step);
ot_tensor *ot_tensor_index_select(const ot_tensor *t, int64_t dim,
                                  const ot_tensor *index);

/* Elementwise and matrix mathematics. Operands are never modified. */
ot_tensor *ot_tensor_add(const ot_tensor *a, const ot_tensor *b);
ot_tensor *ot_tensor_sub(const ot_tensor *a, const ot_tensor *b);
ot_tensor *ot_tensor_mul(const ot_tensor *a, const ot_tensor *b);
ot_tensor *ot_tensor_div(const ot_tensor *a, const ot_tensor *b);
ot_tensor *ot_tensor_matmul(const ot_tensor *a, const ot_tensor *b);
ot_tensor *ot_tensor_add_scalar(const ot_tensor *a, double value);
ot_tensor *ot_tensor_sub_scalar(const ot_tensor *a, double value);
ot_tensor *ot_tensor_mul_scalar(const ot_tensor *a, double value);
ot_tensor *ot_tensor_div_scalar(const ot_tensor *a, double value);
ot_tensor *ot_tensor_pow_scalar(const ot_tensor *a, double exponent);
ot_tensor *ot_tensor_add_scalar_i64(const ot_tensor *a, int64_t value);
ot_tensor *ot_tensor_sub_scalar_i64(const ot_tensor *a, int64_t value);
ot_tensor *ot_tensor_mul_scalar_i64(const ot_tensor *a, int64_t value);
ot_tensor *ot_tensor_neg(const ot_tensor *a);
ot_tensor *ot_tensor_abs(const ot_tensor *a);
ot_tensor *ot_tensor_exp(const ot_tensor *a);
ot_tensor *ot_tensor_log(const ot_tensor *a);
ot_tensor *ot_tensor_sqrt(const ot_tensor *a);
ot_tensor *ot_tensor_sin(const ot_tensor *a);
ot_tensor *ot_tensor_cos(const ot_tensor *a);
ot_tensor *ot_tensor_sum_all(const ot_tensor *a);
ot_tensor *ot_tensor_sum_dim(const ot_tensor *a, int64_t dim, bool keepdim);
ot_tensor *ot_tensor_mean_all(const ot_tensor *a);
ot_tensor *ot_tensor_mean_dim(const ot_tensor *a, int64_t dim, bool keepdim);
ot_tensor *ot_tensor_min_all(const ot_tensor *a);
ot_tensor *ot_tensor_max_all(const ot_tensor *a);
ot_tensor *ot_tensor_argmax(const ot_tensor *a, int64_t dim, bool keepdim);

/* Autograd. Gradients are accumulated into leaves (and retained non-leaves)
 * by ot_tensor_backward() / ot_tensor_backward_ex(). */
bool ot_grad_enabled(void);
bool ot_set_grad_enabled(bool enabled);
/* Disable tracking only on leaves. Use detach for a non-leaf result. */
bool ot_tensor_set_requires_grad(ot_tensor *t, bool requires_grad);
bool ot_tensor_retain_grad(ot_tensor *t);
/* An explicit gradient must have exactly the output shape in both variants. */
bool ot_tensor_backward(ot_tensor *t, const ot_tensor *gradient);
bool ot_tensor_backward_ex(ot_tensor *t, const ot_tensor *gradient,
                           bool retain_graph, bool create_graph);
bool ot_tensor_zero_grad(ot_tensor *t);
/* Release the gradient reference if present. Existing gradient handles remain valid. */
bool ot_tensor_clear_grad(ot_tensor *t);
int32_t ot_tensor_has_grad(const ot_tensor *t);
ot_tensor *ot_tensor_grad(const ot_tensor *t);

#ifdef __cplusplus
}
#endif

#endif /* ODINTORCH_H */
