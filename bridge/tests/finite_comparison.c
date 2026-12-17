#include "odintorch.h"

#include <math.h>
#include <stdio.h>

// A finite reference must never match a nonfinite tensor result.
static bool finite_close(double actual, double expected, double tolerance) {
  return isfinite(actual) && isfinite(expected) && isfinite(tolerance) &&
         fabs(actual - expected) <= tolerance;
}

int main(void) {
  const double input[] = {4.0, 4.125, 4.25, 5.0, NAN, INFINITY, -INFINITY};
  enum { count = sizeof(input) / sizeof(input[0]) };
  const int64_t shape[] = {count};
  double copied[count] = {0};
  ot_tensor *t = ot_tensor_from_f64(input, shape, 1, OT_DTYPE_F64,
                                    OT_DEVICE_CPU, 0, false);
  if (!t || !ot_tensor_copy_data(t, copied, sizeof(copied))) {
    const char *error = ot_last_error();
    fprintf(stderr, "F64 round trip failed: %s\n", error ? error : "unknown error");
    ot_tensor_free(t);
    return 1;
  }
  ot_tensor_free(t);

  // Verify the bridge actually delivered the exceptional values before
  // checking rejection. A different finite mismatch could otherwise pass.
  if (!isnan(copied[4]) || copied[5] != INFINITY || copied[6] != -INFINITY) {
    fprintf(stderr, "F64 round trip changed NaN or signed infinity\n");
    return 1;
  }
  for (size_t i = 0; i < count; ++i) {
    const double tolerance = i == 0 ? 0.0 : 0.25;
    const bool should_match = i < 3;
    if (finite_close(copied[i], 4.0, tolerance) != should_match) {
      fprintf(stderr, "Unexpected comparison at index %zu: %.17g, tolerance %g\n",
              i, copied[i], tolerance);
      return 1;
    }
  }
  return 0;
}
