/* Pure C consumer of bridge/include/odintorch.h. */
#include "odintorch.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int failures = 0;

#define CHECK(cond, message)                                                   \
  do {                                                                         \
    if (!(cond)) {                                                             \
      fprintf(stderr, "FAIL: %s (line %d)\n", message, __LINE__);              \
      failures++;                                                              \
    }                                                                          \
  } while (0)

static void check_close(double actual, double expected, double tolerance,
                        const char *message) {
  if (!isfinite(actual) || !isfinite(expected) || !isfinite(tolerance) ||
      fabs(actual - expected) > tolerance) {
    fprintf(stderr, "FAIL: %s: got %.17g, expected %.17g\n", message, actual,
            expected);
    failures++;
  }
}

int main(void) {
  CHECK(ot_abi_version() == ODINTORCH_ABI_VERSION, "ABI version");
  CHECK(ot_libtorch_version() != NULL, "LibTorch version string");
  CHECK(ot_device_available(OT_DEVICE_CPU), "CPU is available");
  CHECK(!ot_device_available(OT_DEVICE_CUDA), "CUDA is unavailable");
  CHECK(!ot_device_available(OT_DEVICE_ROCM), "ROCm is unavailable");
  CHECK(ot_device_count(OT_DEVICE_CPU) == 1, "one CPU device");

  /* Creation, metadata and explicit data copy. */
  const int64_t shape[2] = {2, 3};
  const double values[6] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
  ot_tensor *x = ot_tensor_from_f64(values, shape, 2, OT_DTYPE_F64,
                                    OT_DEVICE_CPU, 0, true);
  CHECK(x != NULL, "from_f64");
  if (x == NULL) {
    fprintf(stderr, "last error: %s\n", ot_last_error());
    return 1;
  }
  CHECK(ot_tensor_rank(x) == 2, "rank");
  CHECK(ot_tensor_numel(x) == 6, "numel");
  CHECK(ot_tensor_dim(x, 0) == 2 && ot_tensor_dim(x, 1) == 3, "shape");
  CHECK(ot_tensor_dtype(x) == OT_DTYPE_F64, "dtype");
  CHECK(ot_tensor_device_kind(x) == OT_DEVICE_CPU, "device kind");
  CHECK(ot_tensor_is_contiguous(x) != 0, "contiguous");

  double copied[6] = {0};
  CHECK(ot_tensor_copy_data(x, copied, sizeof(copied)), "copy_data");
  for (int i = 0; i < 6; ++i) {
    check_close(copied[i], values[i], 0.0, "copied value");
  }

  /* Small error path: an undersized copy buffer must fail cleanly, and
     ot_tensor_free must preserve the pending error during cleanup. */
  double too_small[1] = {0};
  CHECK(!ot_tensor_copy_data(x, too_small, sizeof(too_small)),
        "copy_data rejects a short buffer");
  CHECK(ot_last_error() != NULL, "copy_data sets last error");
  ot_tensor_free(NULL);
  CHECK(ot_last_error() != NULL, "ot_tensor_free preserves last error");

  /* Autograd: y = sum((x * x) * 2.0), dy/dx = 4*x. */
  const int64_t *scalar_shape = NULL;
  ot_tensor *two = ot_tensor_full(scalar_shape, 0, 2.0, OT_DTYPE_F64,
                                  OT_DEVICE_CPU, 0, false);
  CHECK(two != NULL, "scalar full");
  ot_tensor *squared = ot_tensor_mul(x, x);
  ot_tensor *weighted = ot_tensor_mul_scalar(squared, 2.0);
  ot_tensor *loss = ot_tensor_sum_all(weighted);
  CHECK(ot_tensor_backward(loss, NULL), "backward");
  CHECK(!ot_tensor_backward(loss, NULL),
        "second backward without retain_graph fails");
  CHECK(ot_last_error() != NULL, "second backward sets last error");
  CHECK(ot_tensor_has_grad(x) == 1, "x has grad");
  ot_tensor *grad = ot_tensor_grad(x);
  CHECK(grad != NULL, "grad handle");
  if (grad != NULL) {
    double grad_values[6] = {0};
    CHECK(ot_tensor_copy_data(grad, grad_values, sizeof(grad_values)),
          "copy grad");
    for (int i = 0; i < 6; ++i) {
      check_close(grad_values[i], 4.0 * values[i], 1e-12, "autograd value");
    }
  }

  /* A rejected GPU request must not create a tensor. */
  int64_t one_shape[1] = {1};
  ot_tensor *rocm = ot_tensor_zeros(one_shape, 1, OT_DTYPE_F32, OT_DEVICE_ROCM,
                                    0, false);
  CHECK(rocm == NULL, "ROCm request rejected on CPU bridge");

  ot_tensor_free(rocm);
  ot_tensor_free(grad);
  ot_tensor_free(loss);
  ot_tensor_free(weighted);
  ot_tensor_free(squared);
  ot_tensor_free(two);
  ot_tensor_free(x);

  if (failures != 0) {
    fprintf(stderr, "%d C ABI smoke check(s) failed\n", failures);
    return 1;
  }
  printf("C ABI smoke test passed (LibTorch %s, ABI %u)\n",
         ot_libtorch_version(), ot_abi_version());
  return 0;
}
