package main

import "core:fmt"
import "core:os"
import "core:strings"
import "odintorch:core"
import "odintorch:torch"

check :: proc(cond: bool, msg: string) {
	if !cond {
		fmt.eprintln("PROVIDER_VALIDATION_FAILED:", msg)
		os.exit(1)
	}
}

obs_s :: proc(name, value: string) {
	fmt.printfln("OBS %s %s", name, value)
}

@(private = "file")
fake_execute :: proc(req: ^core.Exec_Request) -> (core.Tensor_Id, string) {
	// Deliberately register Odin-owned contract metadata that matches the request
	// while the actual native backing allocation is shorter.
	sid := core.alloc_storage(.Futhark_C, req.out_dtype, req.out_device, 1, make([]u8, 4))
	tid := core.register_tensor(sid, req.out_shape, req.out_strides, req.out_dtype, req.out_device, .Futhark_C, false, true, 0)
	return tid, ""
}

@(private = "file")
fake_copy :: proc(t: ^core.Tensor_Entry, out: []u8) -> string {
	if len(out) > 0 { out[0] = 0 }
	return ""
}

@(private = "file")
fake_zero :: proc(t: ^core.Tensor_Entry) -> string {
	return ""
}

@(private = "file")
fake_inspect :: proc(tid: core.Tensor_Id) -> (core.Actual_Output_Metadata, string) {
	m := core.Actual_Output_Metadata{}
	m.backend = .Futhark_C
	m.dtype = .F32
	m.device = core.Device{kind = .CPU, index = 0}
	m.rank = 1
	m.shape[0] = 1
	m.strides[0] = 1
	m.offset = 0
	m.numel = 1
	return m, ""
}

@(private = "file")
fake_storage_caps :: proc "contextless" () -> core.Storage_Capabilities {
	return core.Storage_Capabilities{
		name = "Fake Fault Provider",
		backend = .Futhark_C,
		supports_f32 = true,
		supports_copy_bytes = true,
		supports_mutate_zero = true,
	}
}

@(private = "file")
fake_kernel_caps :: proc "contextless" () -> core.Kernel_Capabilities {
	return core.Kernel_Capabilities{
		name = "Fake Fault Provider",
		provider_id = "fake_fault",
		supports_f32 = true,
		supports_elementwise = true,
	}
}

main :: proc() {
	check(core.register_provider(core.Provider_Ops{
		backend = .Futhark_C,
		storage_capabilities = fake_storage_caps,
		kernel_capabilities = fake_kernel_caps,
		execute = fake_execute,
		copy_bytes = fake_copy,
		mutate_zero = fake_zero,
		inspect_output = fake_inspect,
	}), "register faulty test provider")

	_, err := core.create_zeros(.Futhark_C, []i64{2}, .F32)
	check(err != "", "actual provider output mismatch is rejected")
	check(strings.contains(err, "actual provider output"), "error identifies actual-output verification")
	obs_s("actual_mismatch_rejected", "1")
	obs_s("actual_mismatch_kind", "1" if strings.contains(err, "actual provider output") else "0")
	delete(err)

	prev := torch.set_provider(.LibTorch)
	defer torch.set_provider(prev)

	// Exercise layouts whose actual LibTorch metadata must be compacted to the
	// Odin-owned expected metadata after independent verification.
	base := torch.from_slice_f64([]f64{1, 2, 3, 4, 5, 6}, []i64{2, 3})
	defer torch.destroy(&base)
	sl := torch.slice(base, 0, 1, 2)
	defer torch.destroy(&sl)
	ct := torch.contiguous(sl)
	defer torch.destroy(&ct)
	rt := torch.reshape(torch.transpose(base, 0, 1), []i64{6})
	defer torch.destroy(&rt)
	tr := torch.transpose(base, 0, 1)
	defer torch.destroy(&tr)
	cl := torch.clone(tr)
	defer torch.destroy(&cl)
	dt := torch.to_dtype(sl, .F64)
	defer torch.destroy(&dt)
	obs_s("layout_ops_ok", "1")

	fmt.println("PROVIDER_VALIDATION_PROBE_OK")
}
