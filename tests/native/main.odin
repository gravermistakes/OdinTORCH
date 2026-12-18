// Pure Odin native reference test suite.
// Compiled and executed WITHOUT LibTorch, Futhark, or any C++ runtime.
package main

import "core:fmt"
import "core:math"
import "core:strings"
import "odintorch:core"

check :: proc(cond: bool, msg: string) {
	if !cond {
		panic(fmt.aprintf("NATIVE TEST FAILED: %s", msg))
	}
}

must_id :: proc(id: core.Tensor_Id, err: string) -> core.Tensor_Id {
	if err != "" {
		panic(err)
	}
	return id
}

must_ok :: proc(err: string) {
	if err != "" {
		panic(err)
	}
}

must_grad :: proc(tid: core.Tensor_Id) -> core.Tensor_Id {
	g, ok, err := core.op_grad(tid)
	if err != "" { panic(err) }
	check(ok, "expected gradient")
	return g
}

dtype_tag :: proc(dt: core.DType) -> string {
	switch dt {
	case .F32: return "f32"
	case .F64: return "f64"
	case .I64: return "i64"
	case .I32: return "i32"
	}
	return "unknown"
}

emit_result :: proc(name: string, tid: core.Tensor_Id) {
	e, ok := core.get_tensor(tid)
	check(ok, "emit_result: valid tensor")
	b := strings.builder_make()
	defer strings.builder_destroy(&b)
	n, _ := core.checked_numel(e.shape)
	fmt.sbprintf(&b, "RESULT %s %s %d", name, dtype_tag(e.dtype), len(e.shape))
	for d in e.shape {
		fmt.sbprintf(&b, " %d", d)
	}
	fmt.sbprintf(&b, " %d", n)
	if e.dtype == .I64 || e.dtype == .I32 {
		vals, _ := core.native_to_i64_slice(tid)
		defer delete(vals)
		for v in vals {
			fmt.sbprintf(&b, " %d", v)
		}
	} else {
		vals, _ := core.native_to_f64_slice(tid)
		defer delete(vals)
		for v in vals {
			fmt.sbprintf(&b, " %.17g", v)
		}
	}
	fmt.println(strings.to_string(b))
}

main :: proc() {
	storage_caps := core.native_storage_capabilities()
	kernel_caps := core.native_kernel_capabilities()
	check(storage_caps.backend == .Native_CPU && storage_caps.supports_f64 && kernel_caps.supports_grad, "native capabilities")

	// 1. Numerical expressions
	a := must_id(core.native_from_f32([]f32{1, 2, 3, 4, 5, 6}, []i64{2, 3}))
	b := must_id(core.native_from_f32([]f32{0.5, 1.5, 2.5, 3.5, 4.5, 5.5}, []i64{2, 3}))
	sum_ab := must_id(core.op_binary(a, b, .Add))
	sub_ab := must_id(core.op_binary(a, b, .Sub))
	div_ab := must_id(core.op_binary(sum_ab, sub_ab, .Div))
	expr := must_id(core.op_scalar(div_ab, 2.0, .Mul))
	emit_result("expr", expr)
	core.release_tensor(&a); core.release_tensor(&b)
	core.release_tensor(&sum_ab); core.release_tensor(&sub_ab)
	core.release_tensor(&div_ab); core.release_tensor(&expr)

	// 2. Unary ops
	ux := must_id(core.native_from_f64([]f64{0.25, 1.0, 2.25, 4.0}, []i64{4}))
	uu := must_id(core.op_unary(ux, .Sqrt))
	nu := must_id(core.op_unary(uu, .Neg))
	eu := must_id(core.op_unary(nu, .Exp))
	su := must_id(core.op_unary(uu, .Sin))
	vu := must_id(core.op_binary(eu, su, .Add))
	v2 := must_id(core.op_scalar(vu, 2.0, .Add))
	lu := must_id(core.op_unary(v2, .Log))
	cu := must_id(core.op_unary(uu, .Cos))
	unary := must_id(core.op_binary(lu, cu, .Add))
	emit_result("unary_f64", unary)
	core.release_tensor(&ux); core.release_tensor(&uu); core.release_tensor(&nu)
	core.release_tensor(&eu); core.release_tensor(&su); core.release_tensor(&vu)
	core.release_tensor(&v2); core.release_tensor(&lu); core.release_tensor(&cu)
	core.release_tensor(&unary)

	// 3. Matmul, reshape, transpose
	m1 := must_id(core.native_from_f64([]f64{1, 2, 3, 4, 5, 6}, []i64{2, 3}))
	m2 := must_id(core.native_from_f64([]f64{0.5, -1.0, 2.0, 1.5, 0.0, -0.5}, []i64{3, 2}))
	prod := must_id(core.op_matmul(m1, m2))
	flat := must_id(core.op_reshape(prod, []i64{4}))
	mm_out := must_id(core.op_scalar(flat, 1.0, .Add))
	emit_result("matmul_reshape", mm_out)
	mt := must_id(core.op_transpose(m1, 0, 1))
	emit_result("transpose", mt)
	core.release_tensor(&m1); core.release_tensor(&m2); core.release_tensor(&prod)
	core.release_tensor(&flat); core.release_tensor(&mm_out); core.release_tensor(&mt)

	// 4. Reductions, dtypes, indexing
	gf := must_id(core.native_arange(1.0, 7.0, 1.0, .F64))
	grid := must_id(core.op_reshape(gf, []i64{2, 3}))
	sall := must_id(core.op_sum_all(grid))
	mall := must_id(core.op_mean_all(grid))
	sdim := must_id(core.op_sum_dim(grid, 1, false))
	skd  := must_id(core.op_sum_dim(grid, -1, true))
	emit_result("sum_all", sall)
	emit_result("mean_all", mall)
	emit_result("sum_dim", sdim)
	emit_result("sum_dim_keepdim", skd)
	core.release_tensor(&gf); core.release_tensor(&grid)
	core.release_tensor(&sall); core.release_tensor(&mall)
	core.release_tensor(&sdim); core.release_tensor(&skd)

	cf32 := must_id(core.native_from_f32([]f32{1.5, -2.25, 3.0}, []i64{3}))
	cf64 := must_id(core.native_to_dtype(cf32, .F64))
	emit_result("cast_f64", cf64)
	core.release_tensor(&cf32); core.release_tensor(&cf64)

	sb := must_id(core.native_from_f64([]f64{10.0, 20.0, 30.0}, []i64{3}))
	ss := must_id(core.op_scalar(sb, 4.0, .Sub))
	sd := must_id(core.op_scalar(ss, 2.0, .Div))
	emit_result("scalar_sub_div", sd)
	core.release_tensor(&sb); core.release_tensor(&ss); core.release_tensor(&sd)

	ints := must_id(core.native_from_i64([]i64{1, 2, 3, 4, 5, 6}, []i64{2, 3}))
	isum := must_id(core.op_sum_all(ints))
	ci32 := must_id(core.native_to_dtype(ints, .I32))
	fi32 := must_id(core.native_from_i32([]i32{10, -20, 30, 40}, []i64{2, 2}))
	emit_result("int_sum", isum)
	emit_result("cast_i32", ci32)
	emit_result("from_i32", fi32)
	core.release_tensor(&ints); core.release_tensor(&isum)
	core.release_tensor(&ci32); core.release_tensor(&fi32)

	rf := must_id(core.native_from_f64([]f64{3.0, 1.0, 5.0, 2.0, 6.0, 4.0}, []i64{2, 3}))
	rmin := must_id(core.native_min_all(rf))
	rmax := must_id(core.native_max_all(rf))
	rmd  := must_id(core.op_mean_dim(rf, 0, false))
	ram  := must_id(core.native_argmax(rf, 1, true))
	rsl  := must_id(core.native_slice(rf, 1, 0, 3, 2))
	idx  := must_id(core.native_from_i64([]i64{2, 0}, []i64{2}))
	ridx := must_id(core.native_index_select(rf, 1, idx))
	emit_result("min_all", rmin)
	emit_result("max_all", rmax)
	emit_result("mean_dim", rmd)
	emit_result("argmax_dim1", ram)
	emit_result("slice_step2", rsl)
	emit_result("index_select_cols", ridx)
	core.release_tensor(&rf); core.release_tensor(&rmin); core.release_tensor(&rmax)
	core.release_tensor(&rmd); core.release_tensor(&ram); core.release_tensor(&rsl)
	core.release_tensor(&idx); core.release_tensor(&ridx)

	// 5. Odin-owned reverse-mode autograd (ag1..ag5)
	agx := must_id(core.native_from_f64([]f64{2.0, -3.0, 0.5}, []i64{3}, .F64, true))
	agy := must_id(core.native_from_f64([]f64{1.5, 4.0, -2.0}, []i64{3}, .F64, true))
	agp := must_id(core.op_binary(agx, agy, .Mul))
	ags := must_id(core.op_scalar(agp, 1.5, .Add))
	agq := must_id(core.op_scalar(ags, 2.0, .Add, true))
	agl := must_id(core.op_sum_all(agq))
	must_ok(core.op_backward_ex(agl))
	emit_result("ag_loss", agl)
	gx1 := must_grad(agx)
	gy1 := must_grad(agy)
	emit_result("ag_grad_x", gx1)
	emit_result("ag_grad_y", gy1)
	core.release_tensor(&agx); core.release_tensor(&agy); core.release_tensor(&agp)
	core.release_tensor(&ags); core.release_tensor(&agq); core.release_tensor(&agl)
	core.release_tensor(&gx1); core.release_tensor(&gy1)

	// ag2: matmul + repeated operand a*a
	a2 := must_id(core.native_from_f64([]f64{1, 2, 3, 4, 5, 6}, []i64{2, 3}, .F64, true))
	b2 := must_id(core.native_from_f64([]f64{0.5, -1.0, 2.0, 1.5, 0.0, -0.5}, []i64{3, 2}, .F64, true))
	c2 := must_id(core.op_matmul(a2, b2))
	cs2 := must_id(core.op_sum_all(c2))
	w2 := must_id(core.op_scalar(cs2, 0.5, .Mul))
	asq := must_id(core.op_binary(a2, a2, .Mul))
	asqs := must_id(core.op_sum_all(asq))
	l2 := must_id(core.op_binary(w2, asqs, .Add))
	must_ok(core.op_backward_ex(l2))
	emit_result("ag2_loss", l2)
	ga2 := must_grad(a2)
	gb2 := must_grad(b2)
	emit_result("ag2_grad_a", ga2)
	emit_result("ag2_grad_b", gb2)
	core.release_tensor(&a2); core.release_tensor(&b2); core.release_tensor(&c2)
	core.release_tensor(&cs2); core.release_tensor(&w2); core.release_tensor(&asq)
	core.release_tensor(&asqs); core.release_tensor(&l2); core.release_tensor(&ga2)
	core.release_tensor(&gb2)

	// ag3: VJP
	x3 := must_id(core.native_from_f64([]f64{2.0, -1.0, 0.5}, []i64{3}, .F64, true))
	y3 := must_id(core.op_binary(x3, x3, .Mul))
	v3 := must_id(core.native_from_f64([]f64{1.0, 2.0, 3.0}, []i64{3}))
	must_ok(core.op_backward_ex(y3, v3))
	gx3 := must_grad(x3)
	emit_result("ag3_grad", gx3)
	core.release_tensor(&x3); core.release_tensor(&y3); core.release_tensor(&v3); core.release_tensor(&gx3)

	// ag4: accumulation + zero_grad
	x4 := must_id(core.native_from_f64([]f64{1.0, 2.0}, []i64{2}, .F64, true))
	s41 := must_id(core.op_scalar(x4, 2.0, .Mul))
	l41 := must_id(core.op_sum_all(s41))
	must_ok(core.op_backward_ex(l41))
	s42 := must_id(core.op_scalar(x4, 3.0, .Mul))
	l42 := must_id(core.op_sum_all(s42))
	must_ok(core.op_backward_ex(l42))
	gx4 := must_grad(x4)
	emit_result("ag4_grad", gx4)
	must_ok(core.op_zero_grad(x4))
	gz4 := must_grad(x4)
	emit_result("ag4_zeroed", gz4)
	core.release_tensor(&x4); core.release_tensor(&s41); core.release_tensor(&l41)
	core.release_tensor(&s42); core.release_tensor(&l42); core.release_tensor(&gx4)
	core.release_tensor(&gz4)

	// ag5: retain_graph + retain_grad
	x5 := must_id(core.native_from_f64([]f64{2.0, -3.0, 0.5}, []i64{3}, .F64, true))
	y5 := must_id(core.op_binary(x5, x5, .Mul))
	must_ok(core.op_retain_grad(y5))
	l5 := must_id(core.op_sum_all(y5))
	must_ok(core.op_backward_ex(l5, nil, true, false))
	must_ok(core.op_backward_ex(l5, nil, false, false))
	gx5 := must_grad(x5)
	gy5 := must_grad(y5)
	emit_result("ag5_retain_leaf_grad", gx5)
	emit_result("ag5_retain_nonleaf_grad", gy5)
	core.release_tensor(&x5); core.release_tensor(&y5); core.release_tensor(&l5)
	core.release_tensor(&gx5); core.release_tensor(&gy5)

	// 6. CI04: higher-order exp(x) at x=3 and x^3 at x=3 (zero LibTorch!)
	ex := must_id(core.native_from_f64([]f64{3.0}, []i64{}, .F64, true))
	ey := must_id(core.op_unary(ex, .Exp))
	must_ok(core.op_backward_ex(ey, nil, true, true))
	ed1 := must_grad(ex)
	d1_val, _ := core.native_item_f64(ed1)
	must_ok(core.op_clear_grad(ex))
	must_ok(core.op_backward_ex(ed1))
	ed2 := must_grad(ex)
	d2_val, _ := core.native_item_f64(ed2)
	check(math.abs(d1_val - math.exp(3.0)) < 1e-10, "native exp(3) 1st deriv")
	check(math.abs(d2_val - math.exp(3.0)) < 1e-10, "native exp(3) 2nd deriv")
	core.release_tensor(&ex); core.release_tensor(&ey); core.release_tensor(&ed1); core.release_tensor(&ed2)

	// 7. CI03: destroyed explicit seed rejected, graph preserved
	cx := must_id(core.native_from_f64([]f64{3.0}, []i64{}, .F64, true))
	cy := must_id(core.op_binary(cx, cx, .Mul))
	bad_seed := must_id(core.native_from_f64([]f64{4.0}, []i64{}))
	stale_seed := bad_seed
	core.release_tensor(&bad_seed)
	berr := core.op_backward_ex(cy, stale_seed)
	check(berr != "", "destroyed explicit seed rejected")
	delete(berr)
	good_seed := must_id(core.native_from_f64([]f64{4.0}, []i64{}))
	must_ok(core.op_backward_ex(cy, good_seed))
	cgx := must_grad(cx)
	cval, _ := core.native_item_f64(cgx)
	check(math.abs(cval - 24.0) < 1e-12, "retry with valid seed=4 gives 24")
	core.release_tensor(&cx); core.release_tensor(&cy); core.release_tensor(&good_seed); core.release_tensor(&cgx)

	// 8. CI05: scalar rank-0 sum_dim, mean_dim, argmax at dim=0 and dim=-1
	sc := must_id(core.native_full([]i64{}, 3.0, .F64))
	s0 := must_id(core.op_sum_dim(sc, 0, false))
	s1 := must_id(core.op_sum_dim(sc, -1, false))
	m0 := must_id(core.op_mean_dim(sc, 0, false))
	m1d := must_id(core.op_mean_dim(sc, -1, false))
	a0 := must_id(core.native_argmax(sc, 0, false))
	a1d := must_id(core.native_argmax(sc, -1, false))
	v_s0, _ := core.native_item_f64(s0)
	v_s1, _ := core.native_item_f64(s1)
	v_m0, _ := core.native_item_f64(m0)
	v_m1, _ := core.native_item_f64(m1d)
	v_a0, _ := core.native_item_i64(a0)
	v_a1, _ := core.native_item_i64(a1d)
	check(v_s0 == 3 && v_s1 == 3 && v_m0 == 3 && v_m1 == 3 && v_a0 == 0 && v_a1 == 0, "CI05 scalar dims")
	core.release_tensor(&sc); core.release_tensor(&s0); core.release_tensor(&s1)
	core.release_tensor(&m0); core.release_tensor(&m1d); core.release_tensor(&a0); core.release_tensor(&a1d)

	// 9. CI06: zero leaked tensors or storages
	live_t, live_s := core.registry_live_counts()
	check(live_t == 0 && live_s == 0, fmt.aprintf("expected 0 live handles, got tensors=%d storages=%d", live_t, live_s))
	core.registry_shutdown()

	fmt.println("ODIN_NATIVE_PASSED")
}
