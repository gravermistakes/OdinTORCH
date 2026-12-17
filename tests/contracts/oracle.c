// Exercise the actual smoke comparison without linking Torch. The linker
// discards the unused smoke main and its references to the native bridge.
#define main unused_smoke_main
#include "../../bridge/tests/smoke.c"
#undef main

int main(void) {
    check_close(4.0, 4.0, 0.0, "exact");
    check_close(4.125, 4.0, 0.25, "within tolerance");
    if (failures != 0) return 1;
    check_close(5.0, 4.0, 0.25, "intentional mismatch");
    if (failures != 1) return 1;
    check_close(NAN, 4.0, 0.25, "intentional NaN");
    if (failures == 2) return 0;
    fprintf(stderr, "Expected two deliberate rejections, got %d. Check NaN handling.\n", failures);
    return 1;
}
