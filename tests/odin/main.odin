package main

import "core:fmt"
import "core:strings"
import "odintorch:futhark"
import "odintorch:torch"

check :: proc(condition: bool, message: string) {
	if !condition {
		panic(fmt.aprintf("TEST FAILED: %s", message))
	}
}

dtype_tag :: proc(dt: torch.DType) -> string {
	switch dt {
	case .F32:
		return "f32"
	case .F64:
		return "f64"
	case .I64:
		return "i64"
	case .I32:
		return "i32"
	}
	return "unknown"
}

append_values :: proc(b: ^strings.Builder, t: torch.Tensor) {
	switch torch.dtype(t) {
	case .F32:
		values := torch.to_f32_slice(t)
		defer delete(values)
		for value in values {
			fmt.sbprintf(b, " %.17g", f64(value))
		}
	case .F64:
		values := torch.to_f64_slice(t)
		defer delete(values)
		for value in values {
			fmt.sbprintf(b, " %.17g", value)
		}
	case .I64:
		values := torch.to_i64_slice(t)
		defer delete(values)
		for value in values {
			fmt.sbprintf(b, " %d", value)
		}
	case .I32:
		values := torch.to_i32_slice(t)
		defer delete(values)
		for value in values {
			fmt.sbprintf(b, " %d", value)
		}
	}
}

// emit_result prints one machine-readable line for tests/python/check_reference.py:
// RESULT <name> <dtype> <rank> <dim0> ... <dimN-1> <count> <v0> ... <vN-1>
emit_result :: proc(name: string, t: torch.Tensor) {
	b := strings.builder_make()
	defer strings.builder_destroy(&b)
	shape_values := torch.shape(t)
	defer delete(shape_values)
	fmt.sbprintf(&b, "RESULT %s %s %d", name, dtype_tag(torch.dtype(t)), len(shape_values))
	for dim in shape_values {
		fmt.sbprintf(&b, " %d", dim)
	}
	fmt.sbprintf(&b, " %d", torch.numel(t))
	append_values(&b, t)
	fmt.println(strings.to_string(b))
}

test_creation_and_queries :: proc() {
	z := torch.zeros([]i64{2, 3})
	check(torch.rank(z) == 2, "zeros rank")
	check(torch.numel(z) == 6, "zeros numel")
	check(torch.dtype(z) == .F32, "zeros dtype")
	check(torch.device(z).kind == .CPU && torch.device(z).index == 0, "zeros device")
	check(!torch.requires_grad(z), "zeros requires_grad defaults to false")
	check(torch.is_leaf(z), "zeros is a leaf")
	check(torch.is_contiguous(z), "zeros is contiguous")
	shape := torch.shape(z)
	defer delete(shape)
	check(len(shape) == 2 && shape[0] == 2 && shape[1] == 3, "zeros shape")
	zeros_data := torch.to_f32_slice(z)
	defer delete(zeros_data)
	for value in zeros_data {
		check(value == 0, "zeros value")
	}
	torch.destroy(&z)

	o := torch.ones([]i64{2, 2}, .F64)
	one_data := torch.to_f64_slice(o)
	defer delete(one_data)
	for value in one_data {
		check(value == 1, "ones value")
	}
	torch.destroy(&o)

	scalar := torch.full([]i64{}, 3.5, .F64)
	check(torch.rank(scalar) == 0, "full scalar rank")
	check(torch.numel(scalar) == 1, "full scalar numel")
	check(torch.item_f64(scalar) == 3.5, "full scalar value")
	torch.destroy(&scalar)

	e := torch.eye(3, .F64)
	eye_data := torch.to_f64_slice(e)
	defer delete(eye_data)
	eye_expected := [9]f64{1, 0, 0, 0, 1, 0, 0, 0, 1}
	for i in 0 ..< 9 {
		check(eye_data[i] == eye_expected[i], "eye value")
	}
	torch.destroy(&e)

	a := torch.arange(0.0, 5.0, 2.0, .F64)
	arange_data := torch.to_f64_slice(a)
	defer delete(arange_data)
	check(len(arange_data) == 3, "arange length")
	check(arange_data[0] == 0 && arange_data[1] == 2 && arange_data[2] == 4, "arange values")
	torch.destroy(&a)

	m := torch.from_slice_f64([]f64{1, 2, 3, 4, 5, 6}, []i64{2, 3})
	torch.destroy(&m) // from_slice_* must own its storage after the source temporary is gone.
}

test_layout_and_conversion :: proc() {
	m := torch.from_slice_f64([]f64{1, 2, 3, 4, 5, 6}, []i64{2, 3})
	reshaped := torch.reshape(m, []i64{3, -1})
	rs := torch.shape(reshaped)
	defer delete(rs)
	check(len(rs) == 2 && rs[0] == 3 && rs[1] == 2, "reshape infers -1")

	transposed := torch.transpose(m, 0, 1)
	ts := torch.shape(transposed)
	defer delete(ts)
	check(len(ts) == 2 && ts[0] == 3 && ts[1] == 2, "transpose shape")
	check(!torch.is_contiguous(transposed), "transpose is a non-contiguous view")
	contiguous := torch.contiguous(transposed)
	check(torch.is_contiguous(contiguous), "contiguous() produces contiguous layout")
	ct := torch.to_f64_slice(contiguous)
	defer delete(ct)
	expected_transposed := [6]f64{1, 4, 2, 5, 3, 6}
	for i in 0 ..< 6 {
		check(ct[i] == expected_transposed[i], "transposed/contiguous values")
	}

	converted := torch.to_dtype(m, .F32)
	check(torch.dtype(converted) == .F32, "to_dtype F32")
	converted_data := torch.to_f32_slice(converted)
	defer delete(converted_data)
	check(converted_data[5] == 6.0, "to_dtype value")

	cpu_copy := torch.to_device(converted)
	check(torch.device(cpu_copy).kind == .CPU, "to_device CPU")
	check(torch.device_count(.CPU) == 1, "CPU count")

	copied := torch.clone(m)
	torch.destroy(&m)
	copied_data := torch.to_f64_slice(copied)
	defer delete(copied_data)
	check(copied_data[0] == 1 && copied_data[5] == 6, "clone survives source destruction")

	requires := torch.zeros([]i64{2, 2}, .F64, true)
	check(torch.requires_grad(requires), "requires_grad creation flag")
	detached := torch.detach(requires)
	check(!torch.requires_grad(detached), "detach clears requires_grad")
	check(torch.requires_grad(requires), "detach does not modify source")

	leaf := torch.zeros([]i64{2}, .F32)
	check(!torch.requires_grad(leaf), "new leaf defaults to no grad")
	torch.set_requires_grad(leaf, true)
	check(torch.requires_grad(leaf) && torch.is_leaf(leaf), "set_requires_grad on leaf")

	torch.destroy(&reshaped)
	torch.destroy(&transposed)
	torch.destroy(&contiguous)
	torch.destroy(&converted)
	torch.destroy(&cpu_copy)
	torch.destroy(&copied)
	torch.destroy(&requires)
	torch.destroy(&detached)
	torch.destroy(&leaf)
	// Verify repeated destroy is safe.
	torch.destroy(&leaf)
}

test_numerical_cases :: proc() {
	a := torch.from_slice_f32([]f32{1, 2, 3, 4, 5, 6}, []i64{2, 3})
	b := torch.from_slice_f32([]f32{0.5, 1.5, 2.5, 3.5, 4.5, 5.5}, []i64{2, 3})
	sum := torch.add(a, b)
	diff := torch.sub(a, b)
	quotient := torch.div(sum, diff)
	expr := torch.mul_scalar(quotient, 2.0)
	emit_result("expr", expr)
	torch.destroy(&a)
	torch.destroy(&b)
	torch.destroy(&sum)
	torch.destroy(&diff)
	torch.destroy(&quotient)
	torch.destroy(&expr)

	x := torch.from_slice_f64([]f64{0.25, 1.0, 2.25, 4.0}, []i64{4})
	root := torch.sqrt(x)
	negated := torch.neg(root)
	exponential := torch.exp(negated)
	sine := torch.sin(root)
	v := torch.add(exponential, sine)
	shifted := torch.add_scalar(v, 2.0)
	logarithm := torch.log(shifted)
	cosine := torch.cos(root)
	unary := torch.add(logarithm, cosine)
	emit_result("unary_f64", unary)

	abs_source := torch.from_slice_f64([]f64{-1.5, 2.0}, []i64{2})
	abs_value := torch.abs(abs_source)
	abs_data := torch.to_f64_slice(abs_value)
	defer delete(abs_data)
	check(abs_data[0] == 1.5 && abs_data[1] == 2.0, "abs values")
	torch.destroy(&x)
	torch.destroy(&root)
	torch.destroy(&negated)
	torch.destroy(&exponential)
	torch.destroy(&sine)
	torch.destroy(&v)
	torch.destroy(&shifted)
	torch.destroy(&logarithm)
	torch.destroy(&cosine)
	torch.destroy(&unary)
	torch.destroy(&abs_source)
	torch.destroy(&abs_value)

	m1 := torch.from_slice_f64([]f64{1, 2, 3, 4, 5, 6}, []i64{2, 3})
	m2 := torch.from_slice_f64([]f64{0.5, -1.0, 2.0, 1.5, 0.0, -0.5}, []i64{3, 2})
	product := torch.matmul(m1, m2)
	flat := torch.reshape(product, []i64{4})
	matmul_out := torch.add_scalar(flat, 1.0)
	emit_result("matmul_reshape", matmul_out)
	transposed := torch.transpose(m1, 0, 1)
	emit_result("transpose", transposed)
	torch.destroy(&m1)
	torch.destroy(&m2)
	torch.destroy(&product)
	torch.destroy(&flat)
	torch.destroy(&matmul_out)
	torch.destroy(&transposed)

	grid_flat := torch.arange(1.0, 7.0, 1.0, .F64)
	grid := torch.reshape(grid_flat, []i64{2, 3})
	sum_all := torch.sum_all(grid)
	mean_all := torch.mean_all(grid)
	sum_dim := torch.sum_dim(grid, 1)
	emit_result("sum_all", sum_all)
	emit_result("mean_all", mean_all)
	emit_result("sum_dim", sum_dim)
	torch.destroy(&grid_flat)
	torch.destroy(&grid)
	torch.destroy(&sum_all)
	torch.destroy(&mean_all)
	torch.destroy(&sum_dim)

	small := torch.from_slice_f32([]f32{1.5, -2.25, 3.0}, []i64{3})
	casted := torch.to_dtype(small, .F64)
	emit_result("cast_f64", casted)
	torch.destroy(&small)
	torch.destroy(&casted)

	scalar_base := torch.from_slice_f64([]f64{10.0, 20.0, 30.0}, []i64{3})
	subbed := torch.sub_scalar(scalar_base, 4.0)
	divved := torch.div_scalar(subbed, 2.0)
	emit_result("scalar_sub_div", divved)
	torch.destroy(&scalar_base)
	torch.destroy(&subbed)
	torch.destroy(&divved)

	grid2_flat := torch.arange(1.0, 7.0, 1.0, .F64)
	grid2 := torch.reshape(grid2_flat, []i64{2, 3})
	sum_dim_kd := torch.sum_dim(grid2, -1, true)
	emit_result("sum_dim_keepdim", sum_dim_kd)
	torch.destroy(&grid2_flat)
	torch.destroy(&grid2)
	torch.destroy(&sum_dim_kd)

	integers := torch.from_slice_i64([]i64{1, 2, 3, 4, 5, 6}, []i64{2, 3})
	int_sum := torch.sum_all(integers)
	check(torch.dtype(int_sum) == .I64, "sum of I64 stays I64")
	emit_result("int_sum", int_sum)
	i32_tensor := torch.to_dtype(integers, .I32)
	check(torch.dtype(i32_tensor) == .I32, "to_dtype I32")
	i32_data := torch.to_i32_slice(i32_tensor)
	defer delete(i32_data)
	check(len(i32_data) == 6 && i32_data[0] == 1 && i32_data[5] == 6, "to_i32_slice values")
	emit_result("cast_i32", i32_tensor)
	torch.destroy(&integers)
	torch.destroy(&int_sum)
	torch.destroy(&i32_tensor)

	i32_from := torch.from_slice_i32([]i32{10, -20, 30, 40}, []i64{2, 2})
	check(torch.dtype(i32_from) == .I32, "from_slice_i32 dtype")
	emit_result("from_i32", i32_from)
	torch.destroy(&i32_from)

	r_flat := torch.from_slice_f64([]f64{3.0, 1.0, 5.0, 2.0, 6.0, 4.0}, []i64{2, 3})
	r_min := torch.min_all(r_flat)
	r_max := torch.max_all(r_flat)
	r_mean_dim := torch.mean_dim(r_flat, 0)
	r_argmax := torch.argmax(r_flat, 1, true)
	r_slice := torch.slice(r_flat, 1, 0, 3, 2)
	idx := torch.from_slice_i64([]i64{2, 0}, []i64{2})
	r_idx := torch.index_select(r_flat, 1, idx)
	emit_result("min_all", r_min)
	emit_result("max_all", r_max)
	emit_result("mean_dim", r_mean_dim)
	emit_result("argmax_dim1", r_argmax)
	emit_result("slice_step2", r_slice)
	emit_result("index_select_cols", r_idx)
	torch.destroy(&r_flat)
	torch.destroy(&r_min)
	torch.destroy(&r_max)
	torch.destroy(&r_mean_dim)
	torch.destroy(&r_argmax)
	torch.destroy(&r_slice)
	torch.destroy(&idx)
	torch.destroy(&r_idx)
}

test_autograd_scalar :: proc() {
	x := torch.from_slice_f64([]f64{2.0, -3.0, 0.5}, []i64{3}, .F64, true)
	y := torch.from_slice_f64([]f64{1.5, 4.0, -2.0}, []i64{3}, .F64, true)
	product := torch.mul(x, y)
	shifted := torch.add_scalar(product, 1.5)
	squared := torch.pow_scalar(shifted, 2.0)
	loss := torch.sum_all(squared)
	torch.backward(loss)

	check(torch.is_leaf(x) && torch.is_leaf(y), "autograd input leaves")
	check(!torch.is_leaf(loss), "loss is a non-leaf result")
	check(!torch.has_grad(loss), "non-leaf accumulators are not exposed as leaf grads")
	emit_result("ag_loss", loss)

	gx, has_gx := torch.grad(x)
	check(has_gx, "x received a gradient")
	emit_result("ag_grad_x", gx)
	gy, has_gy := torch.grad(y)
	check(has_gy, "y received a gradient")
	emit_result("ag_grad_y", gy)

	torch.destroy(&x)
	torch.destroy(&y)
	torch.destroy(&product)
	torch.destroy(&shifted)
	torch.destroy(&squared)
	torch.destroy(&loss)
	torch.destroy(&gx)
	torch.destroy(&gy)
}

test_autograd_matmul :: proc() {
	a := torch.from_slice_f64([]f64{1, 2, 3, 4, 5, 6}, []i64{2, 3}, .F64, true)
	b := torch.from_slice_f64([]f64{0.5, -1.0, 2.0, 1.5, 0.0, -0.5}, []i64{3, 2}, .F64, true)
	c := torch.matmul(a, b)
	c_sum := torch.sum_all(c)
	weighted := torch.mul_scalar(c_sum, 0.5)
	a_squared := torch.mul(a, a)
	a_squared_sum := torch.sum_all(a_squared)
	loss := torch.add(weighted, a_squared_sum)
	torch.backward(loss)

	emit_result("ag2_loss", loss)
	ga, has_ga := torch.grad(a)
	check(has_ga, "matmul input a received a gradient")
	emit_result("ag2_grad_a", ga)
	gb, has_gb := torch.grad(b)
	check(has_gb, "matmul input b received a gradient")
	emit_result("ag2_grad_b", gb)

	torch.destroy(&a)
	torch.destroy(&b)
	torch.destroy(&c)
	torch.destroy(&c_sum)
	torch.destroy(&weighted)
	torch.destroy(&a_squared)
	torch.destroy(&a_squared_sum)
	torch.destroy(&loss)
	torch.destroy(&ga)
	torch.destroy(&gb)
}

test_autograd_vector_jacobian :: proc() {
	x := torch.from_slice_f64([]f64{2.0, -1.0, 0.5}, []i64{3}, .F64, true)
	y := torch.mul(x, x)
	v := torch.from_slice_f64([]f64{1.0, 2.0, 3.0}, []i64{3})
	torch.backward_with_grad(y, v)

	gx, has_gx := torch.grad(x)
	check(has_gx, "vector-Jacobian product produced a gradient")
	emit_result("ag3_grad", gx)

	torch.destroy(&x)
	torch.destroy(&y)
	torch.destroy(&v)
	torch.destroy(&gx)
}

test_autograd_accumulation :: proc() {
	x := torch.from_slice_f64([]f64{1.0, 2.0}, []i64{2}, .F64, true)

	scaled1 := torch.mul_scalar(x, 2.0)
	loss1 := torch.sum_all(scaled1)
	torch.backward(loss1)
	scaled2 := torch.mul_scalar(x, 3.0)
	loss2 := torch.sum_all(scaled2)
	torch.backward(loss2)

	check(torch.has_grad(x), "x has accumulated gradient")
	gx, has_gx := torch.grad(x)
	check(has_gx, "accumulated gradient handle")
	emit_result("ag4_grad", gx)

	torch.zero_grad(x)
	zeroed, has_zeroed := torch.grad(x)
	check(has_zeroed, "zero_grad keeps the gradient buffer")
	zeroed_data := torch.to_f64_slice(zeroed)
	defer delete(zeroed_data)
	check(zeroed_data[0] == 0 && zeroed_data[1] == 0, "gradient values are zeroed")
	emit_result("ag4_zeroed", zeroed)

	torch.destroy(&x)
	torch.destroy(&scaled1)
	torch.destroy(&loss1)
	torch.destroy(&scaled2)
	torch.destroy(&loss2)
	torch.destroy(&gx)
	torch.destroy(&zeroed)
}

test_autograd_extensions :: proc() {
	check(torch.grad_enabled(), "grad_enabled defaults to true")

	x := torch.from_slice_f64([]f64{2.0, -3.0, 0.5}, []i64{3}, .F64, true)
	guard := torch.begin_no_grad()
	check(!torch.grad_enabled(), "begin_no_grad disables grad tracking")
	no_grad_y := torch.mul(x, x)
	check(!torch.requires_grad(no_grad_y), "ops under no_grad do not require grad")
	torch.end_no_grad(guard)
	check(torch.grad_enabled(), "end_no_grad restores grad tracking")

	y := torch.mul(x, x)
	torch.retain_grad(y)
	loss := torch.sum_all(y)
	torch.backward_ex(loss, retain_graph = true)
	torch.backward_ex(loss, retain_graph = false)

	check(!torch.has_grad(loss), "unretained non-leaf has no grad")
	check(torch.has_grad(y), "retained non-leaf has grad")
	gx, has_gx := torch.grad(x)
	check(has_gx, "retain_graph leaf has grad")
	gy, has_gy := torch.grad(y)
	check(has_gy, "retained non-leaf grad handle")
	emit_result("ag5_retain_leaf_grad", gx)
	emit_result("ag5_retain_nonleaf_grad", gy)

	torch.zero_grad(x)
	torch.zero_grad(y)
	gx_zero, has_gx_zero := torch.grad(x)
	check(has_gx_zero, "leaf grad buffer kept after zero_grad")
	gy_zero, has_gy_zero := torch.grad(y)
	check(has_gy_zero, "non-leaf grad buffer kept after zero_grad")

	torch.destroy(&no_grad_y)
	torch.destroy(&loss)
	torch.destroy(&y)
	torch.destroy(&x)
	torch.destroy(&gx)
	torch.destroy(&gy)
	torch.destroy(&gx_zero)
	torch.destroy(&gy_zero)
}

test_recoverable_errors :: proc() {
	_, rocm_err := torch.try_zeros([]i64{2}, .F32, false, torch.Device{kind = .ROCM, index = 0})
	check(rocm_err != "", "try_zeros rejects ROCm without panicking")
	delete(rocm_err)

	a, err_a := torch.try_from_slice_f64([]f64{1, 2, 3, 4, 5, 6}, []i64{2, 3}, .F64, true)
	check(err_a == "", "try_from_slice_f64 succeeds")
	defer torch.destroy(&a)

	_, dev_err := torch.try_to_device(a, torch.Device{kind = .ROCM, index = 0})
	check(dev_err != "", "try_to_device rejects ROCm without panicking")
	delete(dev_err)

	_, mm_err := torch.try_matmul(a, a)
	check(mm_err != "", "try_matmul rejects incompatible shapes without panicking")
	delete(mm_err)

	_, rs_err := torch.try_reshape(a, []i64{5, 5})
	check(rs_err != "", "try_reshape rejects incompatible numel without panicking")
	delete(rs_err)

	_, sl_err := torch.try_slice(a, 0, 0, 1, 0)
	check(sl_err != "", "try_slice rejects zero step without panicking")
	delete(sl_err)

	sq := torch.mul(a, a)
	defer torch.destroy(&sq)
	loss := torch.sum_all(sq)
	defer torch.destroy(&loss)

	bw1_err := torch.try_backward_ex(loss, retain_graph = false)
	check(bw1_err == "", "first try_backward_ex succeeds")
	bw2_err := torch.try_backward_ex(loss, retain_graph = false)
	check(bw2_err != "", "second try_backward_ex without retain_graph returns error")
	delete(bw2_err)

	vals, copy_err := torch.try_to_f64_slice(a)
	check(copy_err == "", "try_to_f64_slice succeeds")
	defer delete(vals)
	check(len(vals) == 6 && vals[0] == 1.0 && vals[5] == 6.0, "try_to_f64_slice values")

	empty_t := torch.Tensor{}
	_, nil_err := torch.try_reshape(empty_t, []i64{1})
	check(nil_err != "", "try_reshape rejects zero-value Tensor without panicking")
	delete(nil_err)
}

test_futhark :: proc() {
	ctx := futhark.create_context()
	defer futhark.destroy_context(&ctx)

	a := []f32{1, 2, 3, 4, 5, 6, 7, 8}
	b := []f32{8, 7, 6, 5, 4, 3, 2, 1}

	sum_data := futhark.vector_add(&ctx, a, b)
	defer delete(sum_data)
	for value in sum_data {
		check(value == 9.0, "Futhark vector_add semantic value")
	}
	sum_tensor := torch.from_slice_f32(sum_data, []i64{i64(len(sum_data))})
	emit_result("futhark_vector_add", sum_tensor)
	torch.destroy(&sum_tensor)

	saxpy_data := futhark.saxpy(&ctx, 2.5, a, b)
	defer delete(saxpy_data)
	saxpy_tensor := torch.from_slice_f32(saxpy_data, []i64{i64(len(saxpy_data))})
	emit_result("futhark_saxpy", saxpy_tensor)
	torch.destroy(&saxpy_tensor)

	shape := []i64{i64(len(a))}
	ta := torch.from_slice_f32(a, shape)
	tb := torch.from_slice_f32(b, shape)
	tensor_sum := futhark.vector_add_tensor(&ctx, ta, tb)
	tensor_sum_data := torch.to_f32_slice(tensor_sum)
	defer delete(tensor_sum_data)
	for value in tensor_sum_data {
		check(value == 9.0, "Futhark vector_add_tensor semantic value")
	}
	emit_result("futhark_vector_add_tensor", tensor_sum)

	tensor_saxpy := futhark.saxpy_tensor(&ctx, 2.5, ta, tb)
	emit_result("futhark_saxpy_tensor", tensor_saxpy)

	empty_slice := []f32{}
	empty_add := futhark.vector_add(&ctx, empty_slice, empty_slice)
	defer delete(empty_add)
	check(len(empty_add) == 0, "Futhark empty vector_add")
	empty_saxpy := futhark.saxpy(&ctx, 2.5, empty_slice, empty_slice)
	defer delete(empty_saxpy)
	check(len(empty_saxpy) == 0, "Futhark empty saxpy")

	empty_ta := torch.zeros([]i64{0}, .F32)
	empty_tb := torch.zeros([]i64{0}, .F32)
	empty_t_add := futhark.vector_add_tensor(&ctx, empty_ta, empty_tb)
	check(torch.numel(empty_t_add) == 0, "Futhark empty vector_add_tensor")
	empty_t_saxpy := futhark.saxpy_tensor(&ctx, 2.5, empty_ta, empty_tb)
	check(torch.numel(empty_t_saxpy) == 0, "Futhark empty saxpy_tensor")

	m2a_data := []f32{1, 2, 3, 4, 5, 6}
	m2b_data := []f32{0.5, -1.0, 2.0, 1.5, 0.0, -0.5}
	row_sum_data := futhark.row_sum_2d(&ctx, m2a_data, 2, 3)
	defer delete(row_sum_data)
	row_sum_t := torch.from_slice_f32(row_sum_data, []i64{2})
	emit_result("futhark_row_sum", row_sum_t)

	mm_data := futhark.matmul_2d(&ctx, m2a_data, m2b_data, 2, 3, 2)
	defer delete(mm_data)
	mm_t := torch.from_slice_f32(mm_data, []i64{2, 2})
	emit_result("futhark_matmul_2d", mm_t)

	m2a_t := torch.from_slice_f32(m2a_data, []i64{2, 3})
	m2b_t := torch.from_slice_f32(m2b_data, []i64{3, 2})
	row_sum_tensor_res := futhark.row_sum_tensor(&ctx, m2a_t)
	emit_result("futhark_row_sum_tensor", row_sum_tensor_res)
	mm_tensor_res := futhark.matmul_tensor(&ctx, m2a_t, m2b_t)
	emit_result("futhark_matmul_tensor", mm_tensor_res)

	torch.destroy(&ta)
	torch.destroy(&tb)
	torch.destroy(&tensor_sum)
	torch.destroy(&tensor_saxpy)
	torch.destroy(&empty_ta)
	torch.destroy(&empty_tb)
	torch.destroy(&empty_t_add)
	torch.destroy(&empty_t_saxpy)
	torch.destroy(&row_sum_t)
	torch.destroy(&mm_t)
	torch.destroy(&m2a_t)
	torch.destroy(&m2b_t)
	torch.destroy(&row_sum_tensor_res)
	torch.destroy(&mm_tensor_res)
}

main :: proc() {
	fmt.printfln(
		"OdinTORCH tests: LibTorch %s, ABI %d, CPU=%t CUDA=%t ROCm=%t",
		torch.library_version(),
		torch.abi_version(),
		torch.device_available(.CPU),
		torch.device_available(.CUDA),
		torch.device_available(.ROCM),
	)
	check(torch.device_available(.CPU), "CPU backend must be available")
	check(torch.device_count(.CPU) == 1, "CPU backend must expose one device")

	test_creation_and_queries()
	test_layout_and_conversion()
	test_numerical_cases()
	test_autograd_scalar()
	test_autograd_matmul()
	test_autograd_vector_jacobian()
	test_autograd_accumulation()
	test_autograd_extensions()
	test_recoverable_errors()
	test_futhark()

	fmt.println("ODIN_TESTS_PASSED")
}
