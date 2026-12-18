// Independent kernel-only provider dispatch and Odin-owned differentiation probe.
package main

import "core:fmt"
import "core:mem"
import "core:os"
import "core:strings"
import "odintorch:core"
import "odintorch:futhark"
import "odintorch:providers/minimal_kernel"
import "odintorch:torch"

check :: proc(cond: bool, msg: string) {
	if !cond {
		fmt.eprintln("KERNEL_PROVIDER_CHECK_FAILED:", msg)
		os.exit(1)
	}
}

obs_i :: proc(name: string, value: i64) {
	fmt.printfln("OBS %s %d", name, value)
}

obs_s :: proc(name: string, value: string) {
	fmt.printfln("OBS %s %s", name, value)
}

bad_capabilities :: proc "contextless" () -> core.Kernel_Capabilities {
	return core.Kernel_Capabilities{
		name = "Faulty Minimal Kernel",
		provider_id = "bad_kernel",
		supports_f32 = true,
		supports_vector_add = true,
	}
}

bad_execute :: proc(req: ^core.Kernel_Request) -> (core.Kernel_Result, string) {
	_ = req
	res := core.Kernel_Result{
		provider_id = "bad_kernel",
		op = .Vector_Add,
		dtype = .F32,
		device = core.Device{},
		rank = 1,
		numel = 4,
		data = make([]u8, 16),
	}
	res.shape[0] = 99 // deliberately violates Odin-owned output shape
	return res, ""
}

run_storage_backend :: proc(prefix: string, provider: torch.Provider) {
	prev := torch.set_provider(provider)
	defer torch.set_provider(prev)

	a := torch.from_slice_f32([]f32{1, 2, 3}, []i64{3}, .F32, true)
	defer torch.destroy(&a)
	b := torch.from_slice_f32([]f32{4, 5, 6}, []i64{3}, .F32, true)
	defer torch.destroy(&b)
	check(torch.requires_grad(a) && torch.requires_grad(b), "inputs require grad")

	tid, err := core.op_kernel_vector_add(minimal_kernel.PROVIDER_ID, a.id, b.id)
	check(err == "", fmt.aprintf("minimal provider vector add on %s: %s", prefix, err))
	out := torch.from_native_id(tid)
	defer torch.destroy(&out)
	check(torch.dtype(out) == .F32, "minimal provider output dtype F32")
	vals := torch.to_f32_slice(out)
	defer delete(vals)
	check(len(vals) == 3 && vals[0] == 5 && vals[1] == 7 && vals[2] == 9,
		fmt.aprintf("%s minimal provider values", prefix))
	obs_i(fmt.aprintf("%s_out0", prefix), i64(vals[0]))
	obs_i(fmt.aprintf("%s_out1", prefix), i64(vals[1]))
	obs_i(fmt.aprintf("%s_out2", prefix), i64(vals[2]))
	check(torch.requires_grad(out), "kernel result participates in Odin autograd")
	obs_s(fmt.aprintf("%s_grad_attached", prefix), "1")

	seed := torch.from_slice_f32([]f32{1, 1, 1}, []i64{3})
	defer torch.destroy(&seed)
	torch.backward_with_grad(out, seed)
	ga, oka := torch.grad(a)
	gb, okb := torch.grad(b)
	check(oka && okb, "Odin-owned backward produced both gradients")
	gav := torch.to_f32_slice(ga)
	defer delete(gav)
	gbv := torch.to_f32_slice(gb)
	defer delete(gbv)
	check(len(gav) == 3 && len(gbv) == 3, "gradient shapes")
	ga_sum: f32 = 0
	for v in gav { ga_sum += v }
	gb_sum: f32 = 0
	for v in gbv { gb_sum += v }
	obs_i(fmt.aprintf("%s_grad_a_sum", prefix), i64(ga_sum))
	obs_i(fmt.aprintf("%s_grad_b_sum", prefix), i64(gb_sum))
}

main :: proc() {
	check(minimal_kernel.register_provider(), "explicit minimal kernel provider registration")
	min_ops, min_ok := core.kernel_provider_ops_for(minimal_kernel.PROVIDER_ID)
	check(min_ok && min_ops.execute != nil, "minimal kernel provider exposes execution")
	obs_s("minimal_registered", "1" if min_ok else "0")
	obs_s("minimal_execute_present", "1" if min_ok && min_ops.execute != nil else "0")

	min_caps, min_caps_ok := core.kernel_provider_capabilities_for(minimal_kernel.PROVIDER_ID)
	check(min_caps_ok, "minimal kernel capabilities selectable")
	obs_s("minimal_f32", "1" if min_caps.supports_f32 else "0")
	obs_s("minimal_vector_add", "1" if min_caps.supports_vector_add else "0")

	futhark_ops, futhark_ok := core.kernel_provider_ops_for("futhark")
	check(futhark_ok && futhark_ops.execute != nil, "Futhark execution is registered beneath kernel contract")
	obs_s("futhark_execute_present", "1" if futhark_ok && futhark_ops.execute != nil else "0")

	// Selection and direct execution through the kernel-only contract.
	a_vals := []f32{1, 2, 3, 4}
	b_vals := []f32{10, 20, 30, 40}
	shape := [1]i64{4}
	req := core.Kernel_Request{
		op = .Vector_Add,
		dtype = .F32,
		device = core.Device{},
		inputs = [2][]u8{mem.slice_to_bytes(a_vals), mem.slice_to_bytes(b_vals)},
		input_count = 2,
		out_shape = shape[:],
	}
	res, rerr := core.kernel_dispatch(minimal_kernel.PROVIDER_ID, &req)
	check(rerr == "", fmt.aprintf("minimal kernel dispatch: %s", rerr))
	check(res.provider_id == minimal_kernel.PROVIDER_ID, "minimal provider selected by id")
	out_ptr := cast([^]f32)raw_data(res.data)
	obs_i("direct_out0", i64(out_ptr[0]))
	obs_i("direct_out3", i64(out_ptr[3]))
	obs_s("minimal_selected", "1" if res.provider_id == minimal_kernel.PROVIDER_ID else "0")
	core.kernel_result_destroy(&res)

	freq := core.Kernel_Request{
		op = .Vector_Add,
		dtype = .F32,
		device = core.Device{},
		inputs = [2][]u8{mem.slice_to_bytes(a_vals), mem.slice_to_bytes(b_vals)},
		input_count = 2,
		out_shape = shape[:],
	}
	fres, ferr := core.kernel_dispatch("futhark", &freq)
	check(ferr == "", fmt.aprintf("futhark kernel dispatch: %s", ferr))
	check(fres.provider_id == "futhark", "Futhark provider selected by id")
	fout_ptr := cast([^]f32)raw_data(fres.data)
	obs_i("futhark_direct_out0", i64(fout_ptr[0]))
	obs_i("futhark_direct_out3", i64(fout_ptr[3]))
	obs_s("futhark_selected", "1" if fres.provider_id == "futhark" else "0")
	core.kernel_result_destroy(&fres)

	// End-to-end Odin-owned differentiation over two independent storage providers.
	run_storage_backend("nat", .Native_CPU)
	run_storage_backend("lt", .LibTorch)

	// Actual kernel output validation and provider selection errors.
	check(core.register_kernel_provider(core.Kernel_Provider_Ops{
		provider_id = "bad_kernel",
		capabilities = bad_capabilities,
		execute = bad_execute,
	}), "register faulty kernel provider")
	bad_res, bad_err := core.kernel_dispatch("bad_kernel", &req)
	check(bad_err != "", "faulty kernel output is rejected")
	check(strings.contains(bad_err, "kernel provider output"), fmt.aprintf("rejection kind: %s", bad_err))
	_ = bad_res
	obs_s("bad_output_rejected", "1")
	obs_s("bad_output_kind", "1" if strings.contains(bad_err, "kernel provider output") else "0")
	delete(bad_err)

	_, missing_err := core.kernel_dispatch("missing_kernel", &req)
	check(missing_err != "", "missing kernel provider is rejected")
	obs_s("missing_provider_rejected", "1")
	delete(missing_err)

	fmt.println("KERNEL_PROVIDER_PROBE_OK")
}
