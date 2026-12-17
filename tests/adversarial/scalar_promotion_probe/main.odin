// Explicit integer scalar promotion, precision and provider parity probe.
package main

import "core:fmt"
import "core:os"
import "odintorch:torch"

check :: proc(cond: bool, msg: string) {
	if !cond {
		fmt.eprintln("SCALAR_CHECK_FAILED:", msg)
		os.exit(1)
	}
}

obs_i :: proc(name: string, value: i64) {
	fmt.printfln("OBS %s %d", name, value)
}

obs_s :: proc(name: string, value: string) {
	fmt.printfln("OBS %s %s", name, value)
}

value_i64 :: proc(t: torch.Tensor) -> i64 {
	vals := torch.to_i64_slice(t)
	defer delete(vals)
	return vals[0]
}

run_provider :: proc(prefix: string) {
	i64_big := torch.from_slice_i64([]i64{9007199254740993}, []i64{1})
	defer torch.destroy(&i64_big)
	big: i64 = 9007199254740993

	add_big := torch.add_scalar_i64(i64_big, big)
	check(torch.dtype(add_big) == .I64, "i64 exact add keeps I64 dtype")
	obs_i(fmt.aprintf("%s_add_i64_big", prefix), value_i64(add_big))
	obs_i(fmt.aprintf("%s_add_i64_dtype", prefix), i64(torch.dtype(add_big)))
	torch.destroy(&add_big)

	sub_big := torch.sub_scalar_i64(i64_big, big)
	check(torch.dtype(sub_big) == .I64, "i64 exact sub keeps I64 dtype")
	obs_i(fmt.aprintf("%s_sub_i64_big", prefix), value_i64(sub_big))
	torch.destroy(&sub_big)

	mul_big := torch.mul_scalar_i64(i64_big, big)
	check(torch.dtype(mul_big) == .I64, "i64 exact mul keeps I64 dtype")
	obs_i(fmt.aprintf("%s_mul_i64_big", prefix), value_i64(mul_big))
	torch.destroy(&mul_big)

	max64 := torch.from_slice_i64([]i64{9223372036854775807}, []i64{1})
	defer torch.destroy(&max64)
	min64 := torch.from_slice_i64([]i64{-9223372036854775808}, []i64{1})
	defer torch.destroy(&min64)
	add_ov := torch.add_scalar_i64(max64, 1)
	obs_i(fmt.aprintf("%s_add_i64_overflow", prefix), value_i64(add_ov))
	torch.destroy(&add_ov)
	sub_un := torch.sub_scalar_i64(min64, 1)
	obs_i(fmt.aprintf("%s_sub_i64_underflow", prefix), value_i64(sub_un))
	torch.destroy(&sub_un)

	max32 := torch.from_slice_i32([]i32{2147483647}, []i64{1})
	defer torch.destroy(&max32)
	add32_ov := torch.add_scalar_i64(max32, 1)
	check(torch.dtype(add32_ov) == .I32, "i32 integer scalar add keeps I32 dtype")
	vals32 := torch.to_i32_slice(add32_ov)
	defer delete(vals32)
	obs_i(fmt.aprintf("%s_add_i32_overflow", prefix), i64(vals32[0]))
	obs_i(fmt.aprintf("%s_add_i32_dtype", prefix), i64(torch.dtype(add32_ov)))
	torch.destroy(&add32_ov)

	one32 := torch.from_slice_i32([]i32{1}, []i64{1})
	defer torch.destroy(&one32)
	add32_wrap := torch.add_scalar_i64(one32, 1099511627776)
	vals_wrap := torch.to_i32_slice(add32_wrap)
	defer delete(vals_wrap)
	obs_i(fmt.aprintf("%s_add_i32_scalar_wrap", prefix), i64(vals_wrap[0]))
	torch.destroy(&add32_wrap)
	mul32_wrap := torch.mul_scalar_i64(one32, 1099511627776)
	vals_mul := torch.to_i32_slice(mul32_wrap)
	defer delete(vals_mul)
	obs_i(fmt.aprintf("%s_mul_i32_scalar_wrap", prefix), i64(vals_mul[0]))
	torch.destroy(&mul32_wrap)

	f32_src := torch.from_slice_f32([]f32{16777216.0}, []i64{1})
	defer torch.destroy(&f32_src)
	f32_out := torch.add_scalar_i64(f32_src, 1)
	check(torch.dtype(f32_out) == .F32, "f32 tensor with integer scalar keeps F32 dtype")
	f32_vals := torch.to_f32_slice(f32_out)
	defer delete(f32_vals)
	obs_i(fmt.aprintf("%s_add_f32_scalar_round", prefix), i64(f32_vals[0]))
	torch.destroy(&f32_out)

	f64_src := torch.from_slice_f64([]f64{1.0}, []i64{1})
	defer torch.destroy(&f64_src)
	f64_out := torch.add_scalar_i64(f64_src, big)
	check(torch.dtype(f64_out) == .F64, "f64 tensor with integer scalar keeps F64 dtype")
	obs_i(fmt.aprintf("%s_add_f64_scalar_round", prefix), i64(torch.item_f64(f64_out)))
	torch.destroy(&f64_out)

	// Existing floating scalar API keeps explicit float-scalar promotion.
	i64_one := torch.from_slice_i64([]i64{1}, []i64{1})
	defer torch.destroy(&i64_one)
	float_scalar_out := torch.add_scalar(i64_one, 0.5)
	check(torch.dtype(float_scalar_out) == .F32, "floating scalar with integer tensor promotes to F32")
	obs_i(fmt.aprintf("%s_float_scalar_dtype", prefix), i64(torch.dtype(float_scalar_out)))
	obs_s(fmt.aprintf("%s_float_scalar_value", prefix), fmt.aprintf("%.1f", torch.item_f64(float_scalar_out)))
	torch.destroy(&float_scalar_out)

	grad_src := torch.from_slice_f32([]f32{1, 2}, []i64{2}, .F32, true)
	defer torch.destroy(&grad_src)
	grad_out := torch.add_scalar_i64(grad_src, 5)
	check(torch.requires_grad(grad_out), "integer scalar on float tensor stays differentiable")
	seed := torch.from_slice_f32([]f32{1, 1}, []i64{2})
	defer torch.destroy(&seed)
	torch.backward_with_grad(grad_out, seed)
	gg, ok := torch.grad(grad_src)
	check(ok, "integer scalar op gradient exists")
	ggv := torch.to_f32_slice(gg)
	defer delete(ggv)
	obs_i(fmt.aprintf("%s_scalar_grad_sum", prefix), i64(ggv[0] + ggv[1]))
	torch.destroy(&grad_out)
}

main :: proc() {
	for provider in ([2]torch.Provider{.Native_CPU, .LibTorch}) {
		prev := torch.set_provider(provider)
		prefix := "nat" if provider == .Native_CPU else "lt"
		run_provider(prefix)
		torch.set_provider(prev)
	}
	fmt.println("SCALAR_PROMOTION_PROBE_OK")
}
