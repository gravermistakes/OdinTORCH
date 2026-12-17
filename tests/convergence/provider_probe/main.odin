package main

import "core:fmt"
import "core:os"
import "odintorch:futhark"
import "odintorch:torch"

obs_f :: proc(name: string, v: f64) {
	fmt.printfln("OBS %s %.17g", name, v)
}
obs_s :: proc(name: string, v: string) {
	fmt.printfln("OBS %s %s", name, v)
}

	prev := torch.set_provider(.LibTorch)
	defer torch.set_provider(prev)
	caps_lt := torch.provider_capabilities(.LibTorch)
	caps_nat := torch.provider_capabilities(.Native_CPU)
	obs_s("lt_kind", fmt.aprintf("%d", int(caps_lt.backend)))
	obs_s("nat_kind", fmt.aprintf("%d", int(caps_nat.backend)))
	obs_s("lt_grad", "1" if caps_lt.supports_grad else "0")
	obs_s("nat_grad", "1" if caps_nat.supports_grad else "0")
	obs_s("lt_f64", "1" if caps_lt.supports_f64 else "0")
	obs_s("nat_f64", "1" if caps_nat.supports_f64 else "0")

	// Futhark kernel provider is registered under the same execution contract.
	fc := futhark.capabilities()
	obs_s("futhark_f32", "1" if fc.supports_f32 else "0")
	obs_s("futhark_isolated", "1" if fc.failure_isolation else "0")
	obs_s("futhark_matmul", "1" if fc.supports_matmul else "0")

	lt := torch.from_slice_f64([]f64{1, 2, 3, 4}, []i64{2, 2})
	defer torch.destroy(&lt)
	lt_s := torch.sum_all(lt)
	defer torch.destroy(&lt_s)
	nat_prev := torch.set_provider(.Native_CPU)
	nat := torch.from_slice_f64([]f64{1, 2, 3, 4}, []i64{2, 2})
	defer torch.destroy(&nat)
	nat_s := torch.sum_all(nat)
	defer torch.destroy(&nat_s)
	torch.set_provider(nat_prev)
	obs_f("lt_sum", torch.item_f64(lt_s))
	obs_f("nat_sum", torch.item_f64(nat_s))
main :: proc() {
	prev := torch.set_provider(.LibTorch)
	defer torch.set_provider(prev)
	caps_lt := torch.provider_capabilities(.LibTorch)
	caps_nat := torch.provider_capabilities(.Native_CPU)
	obs_s("lt_kind", fmt.aprintf("%d", int(caps_lt.backend)))
	obs_s("nat_kind", fmt.aprintf("%d", int(caps_nat.backend)))
	obs_s("lt_grad", "1" if caps_lt.supports_grad else "0")
	obs_s("nat_grad", "1" if caps_nat.supports_grad else "0")
	obs_s("lt_f64", "1" if caps_lt.supports_f64 else "0")
	obs_s("nat_f64", "1" if caps_nat.supports_f64 else "0")

	fc := futhark.capabilities()
	obs_s("futhark_f32", "1" if fc.supports_f32 else "0")
	obs_s("futhark_isolated", "1" if fc.failure_isolation else "0")
	obs_s("futhark_matmul", "1" if fc.supports_matmul else "0")

	lt := torch.from_slice_f64([]f64{1, 2, 3, 4}, []i64{2, 2})
	defer torch.destroy(&lt)
	lt_s := torch.sum_all(lt)
	defer torch.destroy(&lt_s)
	nat_prev := torch.set_provider(.Native_CPU)
	nat := torch.from_slice_f64([]f64{1, 2, 3, 4}, []i64{2, 2})
	defer torch.destroy(&nat)
	nat_s := torch.sum_all(nat)
	defer torch.destroy(&nat_s)
	torch.set_provider(nat_prev)
	obs_f("lt_sum", torch.item_f64(lt_s))
	obs_f("nat_sum", torch.item_f64(nat_s))
	fmt.println("PROBE_OK")
}
