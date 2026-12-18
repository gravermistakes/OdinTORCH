// Minimal independent kernel-only provider.
//
// This provider implements only F32 vector addition through the kernel
// dispatch contract. It owns no tensor storage and exposes no storage
// capabilities; Odin prepares inputs, validates output, allocates result
// storage through the selected storage provider, and owns differentiation.
package minimal_kernel

import "core:strings"
import "odintorch:core"

PROVIDER_ID :: "minimal_vector_add"

capabilities :: proc "contextless" () -> core.Kernel_Capabilities {
	return core.Kernel_Capabilities{
		name = "Minimal Odin F32 vector_add kernel",
		provider_id = PROVIDER_ID,
		supports_f32 = true,
		supports_elementwise = true,
		supports_vector_add = true,
		failure_isolation = false,
	}
}

execute :: proc(req: ^core.Kernel_Request) -> (core.Kernel_Result, string) {
	if req.op != .Vector_Add || req.dtype != .F32 || len(req.out_shape) != 1 || req.out_shape[0] < 0 {
		return {}, strings.clone("minimal_kernel: unsupported kernel request")
	}
	if req.input_count != 2 || req.out_shape[0] > i64(max(int) / size_of(f32)) {
		return {}, strings.clone("minimal_kernel: invalid input count or byte size")
	}
	n := int(req.out_shape[0])
	if len(req.inputs[0]) != n * size_of(f32) || len(req.inputs[1]) != n * size_of(f32) {
		return {}, strings.clone("minimal_kernel: input byte counts do not match output shape")
	}

	out_bytes := make([]u8, n * size_of(f32))
	a := cast([^]f32)raw_data(req.inputs[0])
	b := cast([^]f32)raw_data(req.inputs[1])
	out := cast([^]f32)raw_data(out_bytes)
	for i in 0 ..< n {
		out[i] = a[i] + b[i]
	}

	res := core.Kernel_Result{
		provider_id = PROVIDER_ID,
		op = req.op,
		dtype = req.dtype,
		device = req.device,
		rank = 1,
		numel = req.out_shape[0],
		data = out_bytes,
	}
	res.shape[0] = req.out_shape[0]
	return res, ""
}

provider_ops :: proc "contextless" () -> core.Kernel_Provider_Ops {
	return core.Kernel_Provider_Ops{
		provider_id = PROVIDER_ID,
		capabilities = capabilities,
		execute = execute,
	}
}

register_provider :: proc "contextless" () -> bool {
	return core.register_kernel_provider(provider_ops())
}

@(init)
init_minimal_kernel :: proc "contextless" () {
	_ = register_provider()
}
