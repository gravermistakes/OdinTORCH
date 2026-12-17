package main

import "core:fmt"
import "core:os"
import "odintorch:core"
import "odintorch:futhark"
import "odintorch:torch"

check :: proc(cond: bool, msg: string) {
	if !cond {
		fmt.eprintln("CAPABILITY_CHECK_FAILED:", msg)
		os.exit(1)
	}
}

obs_s :: proc(name, value: string) {
	fmt.printfln("OBS %s %s", name, value)
}

main :: proc() {
	lt_s := torch.provider_storage_capabilities(.LibTorch)
	nat_s := torch.provider_storage_capabilities(.Native_CPU)
	lt_k := torch.provider_kernel_capabilities(.LibTorch)
	nat_k := torch.provider_kernel_capabilities(.Native_CPU)
	obs_s("lt_storage_f64", "1" if lt_s.supports_f64 else "0")
	obs_s("lt_storage_copy", "1" if lt_s.supports_copy_bytes else "0")
	obs_s("nat_storage_i64", "1" if nat_s.supports_i64 else "0")
	obs_s("nat_storage_mutate", "1" if nat_s.supports_mutate_zero else "0")
	obs_s("lt_kernel_matmul", "1" if lt_k.supports_matmul else "0")
	obs_s("lt_kernel_grad", "1" if lt_k.supports_grad else "0")
	obs_s("nat_kernel_reductions", "1" if nat_k.supports_reductions else "0")
	obs_s("nat_kernel_grad", "1" if nat_k.supports_grad else "0")

	_, fk_ok := core.kernel_provider_capabilities_for("futhark")
	_, fs_ok := core.provider_storage_capabilities_for(.Futhark_C)
	check(fk_ok, "Futhark is registered as a kernel provider")
	check(!fs_ok, "Futhark does not pretend to be a tensor storage provider")
	fc := futhark.capabilities()
	obs_s("futhark_kernel_registered", "1" if fk_ok else "0")
	obs_s("futhark_storage_registered", "1" if fs_ok else "0")
	obs_s("futhark_f32", "1" if fc.supports_f32 else "0")
	obs_s("futhark_f64", "1" if fc.supports_f64 else "0")
	obs_s("futhark_failure_isolated", "1" if fc.failure_isolation else "0")
	obs_s("futhark_matmul", "1" if fc.supports_matmul else "0")
	obs_s("futhark_vector_add", "1" if fc.supports_vector_add else "0")
	obs_s("futhark_row_sum", "1" if fc.supports_row_sum else "0")
	fmt.println("CAPABILITY_PROBE_OK")
}
