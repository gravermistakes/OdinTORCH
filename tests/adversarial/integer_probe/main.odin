package main

import "core:fmt"
import "core:os"
import "odintorch:torch"

check :: proc(cond: bool, msg: string) {
	if !cond {
		fmt.eprintln("INTEGER_CHECK_FAILED:", msg)
		os.exit(1)
	}
}

obs_i :: proc(name: string, value: i64) {
	fmt.printfln("OBS %s %d", name, value)
}

emit_i64 :: proc(prefix, name: string, t: torch.Tensor) {
	check(torch.dtype(t) == .I64, fmt.aprintf("%s dtype must be I64", name))
	vals := torch.to_i64_slice(t)
	defer delete(vals)
	for v, i in vals {
		if len(vals) == 1 {
			obs_i(fmt.aprintf("%s_%s", prefix, name), v)
		} else {
			obs_i(fmt.aprintf("%s_%s_%d", prefix, name, i), v)
		}
	}
}

emit_i32 :: proc(prefix, name: string, t: torch.Tensor) {
	check(torch.dtype(t) == .I32, fmt.aprintf("%s dtype must be I32", name))
	vals := torch.to_i32_slice(t)
	defer delete(vals)
	for v, i in vals {
		if len(vals) == 1 {
			obs_i(fmt.aprintf("%s_%s", prefix, name), i64(v))
		} else {
			obs_i(fmt.aprintf("%s_%s_%d", prefix, name, i), i64(v))
		}
	}
}

run_provider :: proc(prefix: string) {
	i64_big := torch.from_slice_i64([]i64{9007199254740993}, []i64{1})
	defer torch.destroy(&i64_big)
	one64 := torch.from_slice_i64([]i64{1}, []i64{1})
	defer torch.destroy(&one64)

	add_big := torch.add(i64_big, one64)
	emit_i64(prefix, "add_big", add_big)
	torch.destroy(&add_big)

	sub_big := torch.sub(i64_big, one64)
	emit_i64(prefix, "sub_big", sub_big)
	torch.destroy(&sub_big)

	mul_a := torch.from_slice_i64([]i64{3000000000}, []i64{1})
	mul_b := torch.from_slice_i64([]i64{3000000}, []i64{1})
	mul_big := torch.mul(mul_a, mul_b)
	emit_i64(prefix, "mul_big", mul_big)
	torch.destroy(&mul_a)
	torch.destroy(&mul_b)
	torch.destroy(&mul_big)

	max64 := torch.from_slice_i64([]i64{9223372036854775807}, []i64{1})
	min64 := torch.from_slice_i64([]i64{-9223372036854775808}, []i64{1})
	add_ov := torch.add(max64, one64)
	emit_i64(prefix, "add_overflow", add_ov)
	sub_ov := torch.sub(min64, one64)
	emit_i64(prefix, "sub_overflow", sub_ov)
	torch.destroy(&add_ov)
	torch.destroy(&sub_ov)

	w1 := torch.from_slice_i64([]i64{4294967296}, []i64{1})
	mul_ov := torch.mul(w1, w1)
	emit_i64(prefix, "mul_overflow", mul_ov)
	torch.destroy(&w1)
	torch.destroy(&mul_ov)

	max32 := torch.from_slice_i32([]i32{2147483647}, []i64{1})
	one32 := torch.from_slice_i32([]i32{1}, []i64{1})
	add32_ov := torch.add(max32, one32)
	emit_i32(prefix, "add_i32_overflow", add32_ov)
	torch.destroy(&add32_ov)

	sq32_a := torch.from_slice_i32([]i32{65536}, []i64{1})
	sq32 := torch.mul(sq32_a, sq32_a)
	emit_i32(prefix, "mul_i32_overflow", sq32)
	torch.destroy(&sq32_a)
	torch.destroy(&sq32)

	mixed := torch.add(i64_big, one32)
	emit_i64(prefix, "mixed_add", mixed)
	torch.destroy(&mixed)

	neg_big := torch.neg(i64_big)
	emit_i64(prefix, "neg_big", neg_big)
	torch.destroy(&neg_big)
	neg_min := torch.neg(min64)
	emit_i64(prefix, "neg_i64_min", neg_min)
	abs_min := torch.abs(min64)
	emit_i64(prefix, "abs_i64_min", abs_min)
	torch.destroy(&neg_min)
	torch.destroy(&abs_min)
	torch.destroy(&max64)
	torch.destroy(&min64)

	sum_src := torch.from_slice_i64([]i64{9007199254740993, 1, -1}, []i64{3})
	sum_big := torch.sum_all(sum_src)
	emit_i64(prefix, "sum_big", sum_big)
	torch.destroy(&sum_src)
	torch.destroy(&sum_big)

	sum_ov_src := torch.from_slice_i64([]i64{9223372036854775807, 1}, []i64{2})
	sum_ov := torch.sum_all(sum_ov_src)
	emit_i64(prefix, "sum_overflow", sum_ov)
	torch.destroy(&sum_ov_src)
	torch.destroy(&sum_ov)

	dim_src := torch.from_slice_i64([]i64{9007199254740993, 1, 1, -1}, []i64{2, 2})
	dim_sum := torch.sum_dim(dim_src, 1)
	emit_i64(prefix, "sum_dim_big", dim_sum)
	torch.destroy(&dim_src)
	torch.destroy(&dim_sum)

	dim32_src := torch.from_slice_i32([]i32{2147483647, 1}, []i64{2})
	dim32_sum := torch.sum_dim(dim32_src, 0)
	emit_i64(prefix, "sum_dim_i32", dim32_sum)
	torch.destroy(&dim32_src)
	torch.destroy(&dim32_sum)

	min_cmp_src := torch.from_slice_i64([]i64{-9007199254740992, -9007199254740993}, []i64{2})
	min_cmp := torch.min_all(min_cmp_src)
	emit_i64(prefix, "min_big", min_cmp)
	torch.destroy(&min_cmp_src)
	torch.destroy(&min_cmp)

	max_cmp_src := torch.from_slice_i64([]i64{9007199254740992, 9007199254740993}, []i64{2})
	max_cmp := torch.max_all(max_cmp_src)
	emit_i64(prefix, "max_big", max_cmp)
	argmax_cmp := torch.argmax(max_cmp_src, 0)
	emit_i64(prefix, "argmax_big", argmax_cmp)
	torch.destroy(&max_cmp_src)
	torch.destroy(&max_cmp)
	torch.destroy(&argmax_cmp)

	idx_src := torch.from_slice_i64([]i64{9007199254740993, 9007199254740995}, []i64{2})
	idx := torch.from_slice_i64([]i64{1, 0}, []i64{2})
	selected := torch.index_select(idx_src, 0, idx)
	emit_i64(prefix, "index_select_big", selected)
	torch.destroy(&idx_src)
	torch.destroy(&idx)
	torch.destroy(&selected)

	mm_a := torch.from_slice_i64([]i64{9007199254740993, 1}, []i64{1, 2})
	mm_b := torch.from_slice_i64([]i64{1, 1}, []i64{2, 1})
	mm := torch.matmul(mm_a, mm_b)
	emit_i64(prefix, "matmul_big", mm)
	torch.destroy(&mm_a)
	torch.destroy(&mm_b)
	torch.destroy(&mm)

	mm_ov_a := torch.from_slice_i64([]i64{9223372036854775807, 1}, []i64{1, 2})
	mm_ov_b := torch.from_slice_i64([]i64{1, 1}, []i64{2, 1})
	mm_ov := torch.matmul(mm_ov_a, mm_ov_b)
	emit_i64(prefix, "matmul_overflow", mm_ov)
	torch.destroy(&mm_ov_a)
	torch.destroy(&mm_ov_b)
	torch.destroy(&mm_ov)

	mm32_a := torch.from_slice_i32([]i32{2147483647, 1}, []i64{1, 2})
	mm32_b := torch.from_slice_i32([]i32{1, 1}, []i64{2, 1})
	mm32 := torch.matmul(mm32_a, mm32_b)
	emit_i32(prefix, "matmul_i32", mm32)
	torch.destroy(&mm32_a)
	torch.destroy(&mm32_b)
	torch.destroy(&mm32)
}

main :: proc() {
	for provider in ([2]torch.Provider{.Native_CPU, .LibTorch}) {
		prev := torch.set_provider(provider)
		prefix := "nat" if provider == .Native_CPU else "lt"
		run_provider(prefix)
		torch.set_provider(prev)
	}
	fmt.println("INTEGER_PROBE_OK")
}
