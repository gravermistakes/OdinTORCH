/* Fails the process if public API delegates policy to LibTorch C ABI.
 * Build: cc -shared -fPIC forbid_abi.c -o libforbid_abi.so
 * Forbidden: LibTorch autograd delegation and retrospective metadata queries.
 */
#include <unistd.h>
#include <stdlib.h>

static void forbid(const char *name) {
    const char msg[] = "FORBIDDEN_ABI_CALL: ";
    ssize_t i;
    (void)write(2, msg, sizeof(msg) - 1);
    for (i = 0; name[i]; ++i) {}
    (void)write(2, name, (size_t)i);
    (void)write(2, "\n", 1);
    _exit(77);
}

#define FORBID(name) \
    __attribute__((visibility("default"))) void name(void) { forbid(#name); }

/* Differentiation policy must be Odin-owned. */
FORBID(ot_grad_enabled)
FORBID(ot_set_grad_enabled)
FORBID(ot_tensor_set_requires_grad)
FORBID(ot_tensor_retain_grad)
FORBID(ot_tensor_backward)
FORBID(ot_tensor_backward_ex)
FORBID(ot_tensor_zero_grad)
FORBID(ot_tensor_clear_grad)
FORBID(ot_tensor_has_grad)
FORBID(ot_tensor_grad)

/* Metadata and scalar decoding must come from Odin-owned descriptors. */
FORBID(ot_tensor_rank)
FORBID(ot_tensor_numel)
FORBID(ot_tensor_dim)
FORBID(ot_tensor_dtype)
FORBID(ot_tensor_device_kind)
FORBID(ot_tensor_device_index)
FORBID(ot_tensor_requires_grad)
FORBID(ot_tensor_is_leaf)
FORBID(ot_tensor_is_contiguous)
FORBID(ot_tensor_item_f64)
FORBID(ot_tensor_item_i64)
