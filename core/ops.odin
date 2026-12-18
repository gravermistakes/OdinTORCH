// Provider-aware Odin-owned primitives and public tensor semantics.
package core

import "core:math"
import "core:strings"

// Creation and byte conversion helpers --------------------------------------

@(private = "file")
fill_scalar_f64_bytes :: proc(dst: []u8, index: int, dtype: DType, value: f64) {
	switch dtype {
	case .F32:
		p := cast([^]f32)raw_data(dst)
		p[index] = f32(value)
	case .F64:
		p := cast([^]f64)raw_data(dst)
		p[index] = value
	case .I64:
		p := cast([^]i64)raw_data(dst)
		p[index] = i64(value)
	case .I32:
		p := cast([^]i32)raw_data(dst)
		p[index] = i32(value)
	}
}

@(private = "file")
create_with_bytes :: proc(
	backend: Backend_Kind,
	data: []u8,
	shape: []i64,
	dtype: DType,
	requires_grad: bool,
	device: Device,
) -> (Tensor_Id, string) {
	if derr := check_device(device); derr != "" {
		return Tensor_Id{}, derr
	}
	if dterr := check_dtype(dtype); dterr != "" {
		return Tensor_Id{}, dterr
	}
	if requires_grad && !is_floating_dtype(dtype) {
		return Tensor_Id{}, strings.clone("OdinTORCH: requires_grad requires a floating-point dtype")
	}
	n, nerr := checked_numel(shape)
	if nerr != "" {
		return Tensor_Id{}, nerr
	}
	if n > i64(max(int) / dtype_size(dtype)) {
		return Tensor_Id{}, strings.clone("OdinTORCH: tensor byte size overflows int")
	}
	need := int(n) * dtype_size(dtype)
	if len(data) != need {
		return Tensor_Id{}, strings.clone("OdinTORCH: creation byte count does not match shape and dtype")
	}
	strides := compute_c_strides(shape)
	defer delete(strides)
	req := Exec_Request{
		op          = .Create_From_Bytes,
		backend     = backend,
		out_shape   = shape,
		out_strides = strides,
		out_offset  = 0,
		out_dtype   = dtype,
		out_device  = device,
		data        = data,
	}
	tid, err := provider_execute(&req)
	if err != "" {
		return Tensor_Id{}, err
	}
	if verr := validate_result_contract(tid, backend, shape, strides, 0, dtype, device); verr != "" {
		r := tid
		release_tensor(&r)
		return Tensor_Id{}, verr
	}
	e, _ := get_tensor(tid)
	e.requires_grad = requires_grad
	e.is_leaf = true
	return tid, ""
}

create_f32_from_bytes :: proc(backend: Backend_Kind, data: []u8, shape: []i64, device: Device) -> (Tensor_Id, string) {
	return create_with_bytes(backend, data, shape, .F32, false, device)
}

create_zeros :: proc(backend: Backend_Kind, shape: []i64, dtype := DType.F32, requires_grad := false, device := Device{}) -> (Tensor_Id, string) {
	if derr := check_device(device); derr != "" { return Tensor_Id{}, derr }
	if dterr := check_dtype(dtype); dterr != "" { return Tensor_Id{}, dterr }
	n, nerr := checked_numel(shape)
	if nerr != "" { return Tensor_Id{}, nerr }
	if n > i64(max(int) / dtype_size(dtype)) {
		return Tensor_Id{}, strings.clone("OdinTORCH: tensor byte size overflows int")
	}
	data := make([]u8, int(n) * dtype_size(dtype))
	defer delete(data)
	return create_with_bytes(backend, data, shape, dtype, requires_grad, device)
}

create_ones :: proc(backend: Backend_Kind, shape: []i64, dtype := DType.F32, requires_grad := false, device := Device{}) -> (Tensor_Id, string) {
	return create_full(backend, shape, 1.0, dtype, requires_grad, device)
}

create_full :: proc(backend: Backend_Kind, shape: []i64, value: f64, dtype := DType.F32, requires_grad := false, device := Device{}) -> (Tensor_Id, string) {
	if derr := check_device(device); derr != "" { return Tensor_Id{}, derr }
	if dterr := check_dtype(dtype); dterr != "" { return Tensor_Id{}, dterr }
	n, nerr := checked_numel(shape)
	if nerr != "" { return Tensor_Id{}, nerr }
	if n > i64(max(int) / dtype_size(dtype)) {
		return Tensor_Id{}, strings.clone("OdinTORCH: tensor byte size overflows int")
	}
	data := make([]u8, int(n) * dtype_size(dtype))
	defer delete(data)
	for i in 0 ..< n {
		fill_scalar_f64_bytes(data, int(i), dtype, value)
	}
	return create_with_bytes(backend, data, shape, dtype, requires_grad, device)
}

create_eye :: proc(backend: Backend_Kind, n: i64, dtype := DType.F32, device := Device{}) -> (Tensor_Id, string) {
	if n < 0 {
		return Tensor_Id{}, strings.clone("OdinTORCH: eye size must be non-negative")
	}
	if derr := check_device(device); derr != "" { return Tensor_Id{}, derr }
	if dterr := check_dtype(dtype); dterr != "" { return Tensor_Id{}, dterr }
	if n != 0 && n > max(i64) / n {
		return Tensor_Id{}, strings.clone("OdinTORCH: eye element count overflows i64")
	}
	count := n * n
	if count > i64(max(int) / dtype_size(dtype)) {
		return Tensor_Id{}, strings.clone("OdinTORCH: eye byte size overflows int")
	}
	data := make([]u8, int(count) * dtype_size(dtype))
	defer delete(data)
	for i in 0 ..< n {
		fill_scalar_f64_bytes(data, int(i * n + i), dtype, 1.0)
	}
	return create_with_bytes(backend, data, []i64{n, n}, dtype, false, device)
}

create_arange :: proc(backend: Backend_Kind, start, end, step: f64, dtype := DType.F64, device := Device{}) -> (Tensor_Id, string) {
	if step == 0.0 || math.is_nan(step) || math.is_inf(start) || math.is_nan(start) || math.is_inf(end) || math.is_inf(step) {
		return Tensor_Id{}, strings.clone("OdinTORCH: arange parameters must be finite and step must be non-zero")
	}
	if derr := check_device(device); derr != "" { return Tensor_Id{}, derr }
	if dterr := check_dtype(dtype); dterr != "" { return Tensor_Id{}, dterr }
	raw_count := math.ceil((end - start) / step)
	if raw_count < 0 || math.is_nan(raw_count) {
		raw_count = 0
	}
	if raw_count > f64(max(i64)) {
		return Tensor_Id{}, strings.clone("OdinTORCH: arange length overflows i64")
	}
	count := i64(raw_count)
	if count > i64(max(int) / dtype_size(dtype)) {
		return Tensor_Id{}, strings.clone("OdinTORCH: arange byte size overflows int")
	}
	data := make([]u8, int(count) * dtype_size(dtype))
	defer delete(data)
	for i in 0 ..< count {
		fill_scalar_f64_bytes(data, int(i), dtype, start + f64(i) * step)
	}
	return create_with_bytes(backend, data, []i64{count}, dtype, false, device)
}

from_f64_slice :: proc(backend: Backend_Kind, data: []f64, shape: []i64, dtype := DType.F64, requires_grad := false, device := Device{}) -> (Tensor_Id, string) {
	if derr := check_device(device); derr != "" { return Tensor_Id{}, derr }
	if dterr := check_dtype(dtype); dterr != "" { return Tensor_Id{}, dterr }
	n, nerr := checked_numel(shape)
	if nerr != "" { return Tensor_Id{}, nerr }
	if i64(len(data)) < n {
		return Tensor_Id{}, strings.clone("OdinTORCH: data slice is shorter than the shape requires")
	}
	if n > i64(max(int) / dtype_size(dtype)) {
		return Tensor_Id{}, strings.clone("OdinTORCH: tensor byte size overflows int")
	}
	bytes := make([]u8, int(n) * dtype_size(dtype))
	defer delete(bytes)
	for i in 0 ..< n {
		fill_scalar_f64_bytes(bytes, int(i), dtype, data[i])
	}
	return create_with_bytes(backend, bytes, shape, dtype, requires_grad, device)
}

from_f32_slice :: proc(backend: Backend_Kind, data: []f32, shape: []i64, dtype := DType.F32, requires_grad := false, device := Device{}) -> (Tensor_Id, string) {
	if derr := check_device(device); derr != "" { return Tensor_Id{}, derr }
	if dterr := check_dtype(dtype); dterr != "" { return Tensor_Id{}, dterr }
	n, nerr := checked_numel(shape)
	if nerr != "" { return Tensor_Id{}, nerr }
	if i64(len(data)) < n {
		return Tensor_Id{}, strings.clone("OdinTORCH: data slice is shorter than the shape requires")
	}
	if n > i64(max(int) / dtype_size(dtype)) {
		return Tensor_Id{}, strings.clone("OdinTORCH: tensor byte size overflows int")
	}
	bytes := make([]u8, int(n) * dtype_size(dtype))
	defer delete(bytes)
	for i in 0 ..< n {
		fill_scalar_f64_bytes(bytes, int(i), dtype, f64(data[i]))
	}
	return create_with_bytes(backend, bytes, shape, dtype, requires_grad, device)
}

from_i64_slice :: proc(backend: Backend_Kind, data: []i64, shape: []i64, dtype := DType.I64, requires_grad := false, device := Device{}) -> (Tensor_Id, string) {
	if derr := check_device(device); derr != "" { return Tensor_Id{}, derr }
	if dterr := check_dtype(dtype); dterr != "" { return Tensor_Id{}, dterr }
	n, nerr := checked_numel(shape)
	if nerr != "" { return Tensor_Id{}, nerr }
	if i64(len(data)) < n {
		return Tensor_Id{}, strings.clone("OdinTORCH: data slice is shorter than the shape requires")
	}
	if n > i64(max(int) / dtype_size(dtype)) {
		return Tensor_Id{}, strings.clone("OdinTORCH: tensor byte size overflows int")
	}
	bytes := make([]u8, int(n) * dtype_size(dtype))
	defer delete(bytes)
	for i in 0 ..< n {
		switch dtype {
		case .F32:
			p := cast([^]f32)raw_data(bytes)
			p[i] = f32(data[i])
		case .F64:
			p := cast([^]f64)raw_data(bytes)
			p[i] = f64(data[i])
		case .I64:
			p := cast([^]i64)raw_data(bytes)
			p[i] = data[i]
		case .I32:
			p := cast([^]i32)raw_data(bytes)
			p[i] = i32(data[i])
		}
	}
	return create_with_bytes(backend, bytes, shape, dtype, requires_grad, device)
}

from_i32_slice :: proc(backend: Backend_Kind, data: []i32, shape: []i64, dtype := DType.I32, requires_grad := false, device := Device{}) -> (Tensor_Id, string) {
	if derr := check_device(device); derr != "" { return Tensor_Id{}, derr }
	if dterr := check_dtype(dtype); dterr != "" { return Tensor_Id{}, dterr }
	n, nerr := checked_numel(shape)
	if nerr != "" { return Tensor_Id{}, nerr }
	if i64(len(data)) < n {
		return Tensor_Id{}, strings.clone("OdinTORCH: data slice is shorter than the shape requires")
	}
	if n > i64(max(int) / dtype_size(dtype)) {
		return Tensor_Id{}, strings.clone("OdinTORCH: tensor byte size overflows int")
	}
	bytes := make([]u8, int(n) * dtype_size(dtype))
	defer delete(bytes)
	for i in 0 ..< n {
		fill_scalar_f64_bytes(bytes, int(i), dtype, f64(data[i]))
	}
	return create_with_bytes(backend, bytes, shape, dtype, requires_grad, device)
}

create_from_f64_values :: proc(backend: Backend_Kind, values: []f64, shape: []i64, dtype: DType, device: Device) -> (Tensor_Id, string) {
	if derr := check_device(device); derr != "" { return Tensor_Id{}, derr }
	if dterr := check_dtype(dtype); dterr != "" { return Tensor_Id{}, dterr }
	n, nerr := checked_numel(shape)
	if nerr != "" { return Tensor_Id{}, nerr }
	if i64(len(values)) != n {
		return Tensor_Id{}, strings.clone("OdinTORCH: value count does not match shape")
	}
	if n > i64(max(int) / dtype_size(dtype)) {
		return Tensor_Id{}, strings.clone("OdinTORCH: tensor byte size overflows int")
	}
	bytes := make([]u8, int(n) * dtype_size(dtype))
	defer delete(bytes)
	for i in 0 ..< n {
		fill_scalar_f64_bytes(bytes, int(i), dtype, values[i])
	}
	return create_with_bytes(backend, bytes, shape, dtype, false, device)
}

// Provider primitives --------------------------------------------------------

@(private = "file")
common_operand_check :: proc(a, b: ^Tensor_Entry) -> string {
	if a.backend != b.backend {
		return strings.clone("OdinTORCH: operands must use the same computational provider")
	}
	if a.device != b.device {
		return strings.clone("OdinTORCH: operands must be on the same device")
	}
	if dterr := check_dtype(a.dtype); dterr != "" { return dterr }
	if dterr := check_dtype(b.dtype); dterr != "" { return dterr }
	return ""
}

prim_binary :: proc(a_id, b_id: Tensor_Id, op: Binary_Op) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor a") }
	b, bok := get_tensor(b_id)
	if !bok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor b") }
	if err := common_operand_check(a, b); err != "" { return Tensor_Id{}, err }

	out_shape, berr := broadcast_shapes(a.shape, b.shape)
	if berr != "" { return Tensor_Id{}, berr }
	defer delete(out_shape)
	out_dtype := promote_dtypes(a.dtype, b.dtype)
	if op == .Div && !is_floating_dtype(out_dtype) {
		out_dtype = .F32
	}
	out_strides := compute_c_strides(out_shape)
	defer delete(out_strides)
	req := Exec_Request{
		op          = .Binary,
		backend     = a.backend,
		inputs      = [2]Tensor_Id{a_id, b_id},
		has_input_1 = true,
		out_shape   = out_shape,
		out_strides = out_strides,
		out_offset  = 0,
		out_dtype   = out_dtype,
		out_device  = a.device,
		binary_op   = op,
	}
	tid, err := provider_execute(&req)
	if err != "" { return Tensor_Id{}, err }
	if verr := validate_result_contract(tid, a.backend, out_shape, out_strides, 0, out_dtype, a.device); verr != "" {
		r := tid
		release_tensor(&r)
		return Tensor_Id{}, verr
	}
	return tid, ""
}

prim_scalar :: proc(a_id: Tensor_Id, scalar: f64, op: Binary_Op, is_pow := false) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	if dterr := check_dtype(a.dtype); dterr != "" { return Tensor_Id{}, dterr }
	out_dtype := a.dtype
	if !is_floating_dtype(out_dtype) {
		out_dtype = .F32
	}
	out_strides := compute_c_strides(a.shape)
	defer delete(out_strides)
	req := Exec_Request{
		op          = .Scalar,
		backend     = a.backend,
		inputs      = [2]Tensor_Id{a_id, {}},
		out_shape   = a.shape,
		out_strides = out_strides,
		out_offset  = 0,
		out_dtype   = out_dtype,
		out_device  = a.device,
		scalar      = scalar,
		scalar_kind = .Float,
		is_pow      = is_pow,
		binary_op   = op,
	}
	tid, err := provider_execute(&req)
	if err != "" { return Tensor_Id{}, err }
	if verr := validate_result_contract(tid, a.backend, a.shape, out_strides, 0, out_dtype, a.device); verr != "" {
		r := tid
		release_tensor(&r)
		return Tensor_Id{}, verr
	}
	return tid, ""
}

// Exact integer scalar operation. Semantics:
// - Integer tensor with integer scalar keeps the tensor dtype; the scalar is
//   truncated to I32 when needed, and add/sub/mul wrap two's complement.
// - Floating tensor with integer scalar keeps the tensor dtype; the scalar is
//   converted to the tensor's floating dtype before arithmetic.
// Floating scalar operations remain in prim_scalar: integer tensors promote to
// F32 for floating scalars, matching the weak-float-scalar rule.
prim_scalar_i64 :: proc(a_id: Tensor_Id, scalar: i64, op: Binary_Op) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	if dterr := check_dtype(a.dtype); dterr != "" { return Tensor_Id{}, dterr }
	if op != .Add && op != .Sub && op != .Mul {
		return Tensor_Id{}, strings.clone("OdinTORCH: integer scalar operations support add, sub and mul")
	}
	out_dtype := a.dtype
	out_strides := compute_c_strides(a.shape)
	defer delete(out_strides)
	req := Exec_Request{
		op          = .Scalar,
		backend     = a.backend,
		inputs      = [2]Tensor_Id{a_id, {}},
		out_shape   = a.shape,
		out_strides = out_strides,
		out_offset  = 0,
		out_dtype   = out_dtype,
		out_device  = a.device,
		scalar_kind = .Integer,
		scalar_i64  = scalar,
		binary_op   = op,
	}
	tid, err := provider_execute(&req)
	if err != "" { return Tensor_Id{}, err }
	if verr := validate_result_contract(tid, a.backend, a.shape, out_strides, 0, out_dtype, a.device); verr != "" {
		r := tid
		release_tensor(&r)
		return Tensor_Id{}, verr
	}
	return tid, ""
}

prim_unary :: proc(a_id: Tensor_Id, op: Unary_Op) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	if dterr := check_dtype(a.dtype); dterr != "" { return Tensor_Id{}, dterr }
	if !is_floating_dtype(a.dtype) && op != .Neg && op != .Abs {
		return Tensor_Id{}, strings.clone("OdinTORCH: unary operation requires a floating-point tensor")
	}
	out_strides := compute_c_strides(a.shape)
	defer delete(out_strides)
	req := Exec_Request{
		op          = .Unary,
		backend     = a.backend,
		inputs      = [2]Tensor_Id{a_id, {}},
		out_shape   = a.shape,
		out_strides = out_strides,
		out_offset  = 0,
		out_dtype   = a.dtype,
		out_device  = a.device,
		unary_op    = op,
	}
	tid, err := provider_execute(&req)
	if err != "" { return Tensor_Id{}, err }
	if verr := validate_result_contract(tid, a.backend, a.shape, out_strides, 0, a.dtype, a.device); verr != "" {
		r := tid
		release_tensor(&r)
		return Tensor_Id{}, verr
	}
	return tid, ""
}

prim_matmul :: proc(a_id, b_id: Tensor_Id) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor a") }
	b, bok := get_tensor(b_id)
	if !bok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor b") }
	if err := common_operand_check(a, b); err != "" { return Tensor_Id{}, err }
	if len(a.shape) != 2 || len(b.shape) != 2 {
		return Tensor_Id{}, strings.clone("OdinTORCH: matmul currently supports 2-D matrices")
	}
	if a.shape[1] != b.shape[0] {
		return Tensor_Id{}, strings.clone("OdinTORCH: matmul inner dimensions must match")
	}
	out_shape := []i64{a.shape[0], b.shape[1]}
	out_dtype := promote_dtypes(a.dtype, b.dtype)
	out_strides := compute_c_strides(out_shape)
	defer delete(out_strides)
	req := Exec_Request{
		op          = .Matmul,
		backend     = a.backend,
		inputs      = [2]Tensor_Id{a_id, b_id},
		has_input_1 = true,
		out_shape   = out_shape,
		out_strides = out_strides,
		out_offset  = 0,
		out_dtype   = out_dtype,
		out_device  = a.device,
	}
	tid, err := provider_execute(&req)
	if err != "" { return Tensor_Id{}, err }
	if verr := validate_result_contract(tid, a.backend, out_shape, out_strides, 0, out_dtype, a.device); verr != "" {
		r := tid
		release_tensor(&r)
		return Tensor_Id{}, verr
	}
	return tid, ""
}

@(private = "file")
reduction_dtype :: proc(a: ^Tensor_Entry) -> DType {
	if a.dtype == .I32 { return .I64 }
	return a.dtype
}

prim_sum_all :: proc(a_id: Tensor_Id) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	out_shape := make([]i64, 0)
	defer delete(out_shape)
	out_strides := make([]i64, 0)
	defer delete(out_strides)
	out_dtype := reduction_dtype(a)
	req := Exec_Request{
		op = .Sum_All, backend = a.backend, inputs = [2]Tensor_Id{a_id, {}},
		out_shape = out_shape, out_strides = out_strides, out_offset = 0,
		out_dtype = out_dtype, out_device = a.device,
	}
	tid, err := provider_execute(&req)
	if err != "" { return Tensor_Id{}, err }
	if verr := validate_result_contract(tid, a.backend, out_shape, out_strides, 0, out_dtype, a.device); verr != "" {
		r := tid; release_tensor(&r); return Tensor_Id{}, verr
	}
	return tid, ""
}

prim_sum_dim :: proc(a_id: Tensor_Id, dim: i64, keepdim: bool) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	rank := i64(len(a.shape))
	d, derr := normalize_axis(dim, rank, true)
	if derr != "" { return Tensor_Id{}, derr }
	out_shape := reduction_shape(a.shape, d, keepdim)
	defer delete(out_shape)
	out_strides := compute_c_strides(out_shape)
	defer delete(out_strides)
	out_dtype := a.dtype if rank == 0 else reduction_dtype(a)
	req := Exec_Request{
		op = .Sum_Dim, backend = a.backend, inputs = [2]Tensor_Id{a_id, {}},
		out_shape = out_shape, out_strides = out_strides, out_offset = 0,
		out_dtype = out_dtype, out_device = a.device, axis = d, keepdim = keepdim,
	}
	tid, err := provider_execute(&req)
	if err != "" { return Tensor_Id{}, err }
	if verr := validate_result_contract(tid, a.backend, out_shape, out_strides, 0, out_dtype, a.device); verr != "" {
		r := tid; release_tensor(&r); return Tensor_Id{}, verr
	}
	return tid, ""
}

prim_mean_all :: proc(a_id: Tensor_Id) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	if !is_floating_dtype(a.dtype) {
		return Tensor_Id{}, strings.clone("OdinTORCH: mean requires a floating-point tensor")
	}
	out_shape := make([]i64, 0)
	defer delete(out_shape)
	out_strides := make([]i64, 0)
	defer delete(out_strides)
	req := Exec_Request{
		op = .Mean_All, backend = a.backend, inputs = [2]Tensor_Id{a_id, {}},
		out_shape = out_shape, out_strides = out_strides, out_offset = 0,
		out_dtype = a.dtype, out_device = a.device,
	}
	tid, err := provider_execute(&req)
	if err != "" { return Tensor_Id{}, err }
	if verr := validate_result_contract(tid, a.backend, out_shape, out_strides, 0, a.dtype, a.device); verr != "" {
		r := tid; release_tensor(&r); return Tensor_Id{}, verr
	}
	return tid, ""
}

prim_mean_dim :: proc(a_id: Tensor_Id, dim: i64, keepdim: bool) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	if !is_floating_dtype(a.dtype) {
		return Tensor_Id{}, strings.clone("OdinTORCH: mean requires a floating-point tensor")
	}
	rank := i64(len(a.shape))
	d, derr := normalize_axis(dim, rank, true)
	if derr != "" { return Tensor_Id{}, derr }
	out_shape := reduction_shape(a.shape, d, keepdim)
	defer delete(out_shape)
	out_strides := compute_c_strides(out_shape)
	defer delete(out_strides)
	req := Exec_Request{
		op = .Mean_Dim, backend = a.backend, inputs = [2]Tensor_Id{a_id, {}},
		out_shape = out_shape, out_strides = out_strides, out_offset = 0,
		out_dtype = a.dtype, out_device = a.device, axis = d, keepdim = keepdim,
	}
	tid, err := provider_execute(&req)
	if err != "" { return Tensor_Id{}, err }
	if verr := validate_result_contract(tid, a.backend, out_shape, out_strides, 0, a.dtype, a.device); verr != "" {
		r := tid; release_tensor(&r); return Tensor_Id{}, verr
	}
	return tid, ""
}

prim_min_all :: proc(a_id: Tensor_Id) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	out_shape := make([]i64, 0)
	defer delete(out_shape)
	out_strides := make([]i64, 0)
	defer delete(out_strides)
	req := Exec_Request{
		op = .Min_All, backend = a.backend, inputs = [2]Tensor_Id{a_id, {}},
		out_shape = out_shape, out_strides = out_strides, out_offset = 0,
		out_dtype = a.dtype, out_device = a.device,
	}
	tid, err := provider_execute(&req)
	if err != "" { return Tensor_Id{}, err }
	if verr := validate_result_contract(tid, a.backend, out_shape, out_strides, 0, a.dtype, a.device); verr != "" {
		r := tid; release_tensor(&r); return Tensor_Id{}, verr
	}
	return tid, ""
}

prim_max_all :: proc(a_id: Tensor_Id) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	out_shape := make([]i64, 0)
	defer delete(out_shape)
	out_strides := make([]i64, 0)
	defer delete(out_strides)
	req := Exec_Request{
		op = .Max_All, backend = a.backend, inputs = [2]Tensor_Id{a_id, {}},
		out_shape = out_shape, out_strides = out_strides, out_offset = 0,
		out_dtype = a.dtype, out_device = a.device,
	}
	tid, err := provider_execute(&req)
	if err != "" { return Tensor_Id{}, err }
	if verr := validate_result_contract(tid, a.backend, out_shape, out_strides, 0, a.dtype, a.device); verr != "" {
		r := tid; release_tensor(&r); return Tensor_Id{}, verr
	}
	return tid, ""
}

prim_argmax :: proc(a_id: Tensor_Id, dim: i64, keepdim: bool) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	rank := i64(len(a.shape))
	d, derr := normalize_axis(dim, rank, true)
	if derr != "" { return Tensor_Id{}, derr }
	out_shape: []i64
	if rank == 0 {
		out_shape = make([]i64, 0)
	} else {
		out_shape = reduction_shape(a.shape, d, keepdim)
	}
	defer delete(out_shape)
	out_strides := compute_c_strides(out_shape)
	defer delete(out_strides)
	req := Exec_Request{
		op = .Argmax, backend = a.backend, inputs = [2]Tensor_Id{a_id, {}},
		out_shape = out_shape, out_strides = out_strides, out_offset = 0,
		out_dtype = .I64, out_device = a.device, axis = d, keepdim = keepdim,
	}
	tid, err := provider_execute(&req)
	if err != "" { return Tensor_Id{}, err }
	if verr := validate_result_contract(tid, a.backend, out_shape, out_strides, 0, .I64, a.device); verr != "" {
		r := tid; release_tensor(&r); return Tensor_Id{}, verr
	}
	return tid, ""
}

prim_clone :: proc(a_id: Tensor_Id) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	out_strides := compute_c_strides(a.shape)
	defer delete(out_strides)
	req := Exec_Request{
		op = .Clone, backend = a.backend, inputs = [2]Tensor_Id{a_id, {}},
		out_shape = a.shape, out_strides = out_strides, out_offset = 0,
		out_dtype = a.dtype, out_device = a.device,
	}
	tid, err := provider_execute(&req)
	if err != "" { return Tensor_Id{}, err }
	if verr := validate_result_contract(tid, a.backend, a.shape, out_strides, 0, a.dtype, a.device); verr != "" {
		r := tid; release_tensor(&r); return Tensor_Id{}, verr
	}
	return tid, ""
}

prim_reshape :: proc(a_id: Tensor_Id, new_shape: []i64) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	n, _ := checked_numel(a.shape)
	resolved, rerr := infer_reshape(n, new_shape)
	if rerr != "" { return Tensor_Id{}, rerr }
	defer delete(resolved)
	out_strides := compute_c_strides(resolved)
	defer delete(out_strides)
	out_offset: i64 = a.offset if is_contiguous_layout(a.shape, a.strides) else 0
	req := Exec_Request{
		op = .Reshape, backend = a.backend, inputs = [2]Tensor_Id{a_id, {}},
		out_shape = resolved, out_strides = out_strides, out_offset = out_offset,
		out_dtype = a.dtype, out_device = a.device,
	}
	tid, err := provider_execute(&req)
	if err != "" { return Tensor_Id{}, err }
	if verr := validate_result_contract(tid, a.backend, resolved, out_strides, out_offset, a.dtype, a.device); verr != "" {
		r := tid; release_tensor(&r); return Tensor_Id{}, verr
	}
	return tid, ""
}

prim_transpose :: proc(a_id: Tensor_Id, dim0, dim1: i64) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	rank := i64(len(a.shape))
	d0, e0 := normalize_axis(dim0, rank, false)
	if e0 != "" { return Tensor_Id{}, e0 }
	d1, e1 := normalize_axis(dim1, rank, false)
	if e1 != "" { return Tensor_Id{}, e1 }
	new_shape := make([]i64, len(a.shape))
	copy(new_shape, a.shape)
	new_strides := make([]i64, len(a.strides))
	copy(new_strides, a.strides)
	defer delete(new_shape)
	defer delete(new_strides)
	new_shape[d0], new_shape[d1] = new_shape[d1], new_shape[d0]
	new_strides[d0], new_strides[d1] = new_strides[d1], new_strides[d0]
	req := Exec_Request{
		op = .Transpose, backend = a.backend, inputs = [2]Tensor_Id{a_id, {}},
		out_shape = new_shape, out_strides = new_strides, out_offset = a.offset,
		out_dtype = a.dtype, out_device = a.device, dim0 = d0, dim1 = d1,
	}
	tid, err := provider_execute(&req)
	if err != "" { return Tensor_Id{}, err }
	if verr := validate_result_contract(tid, a.backend, new_shape, new_strides, a.offset, a.dtype, a.device); verr != "" {
		r := tid; release_tensor(&r); return Tensor_Id{}, verr
	}
	return tid, ""
}

prim_contiguous :: proc(a_id: Tensor_Id) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	out_strides := compute_c_strides(a.shape)
	defer delete(out_strides)
	out_offset: i64 = a.offset if is_contiguous_layout(a.shape, a.strides) else 0
	req := Exec_Request{
		op = .Contiguous, backend = a.backend, inputs = [2]Tensor_Id{a_id, {}},
		out_shape = a.shape, out_strides = out_strides, out_offset = out_offset,
		out_dtype = a.dtype, out_device = a.device,
	}
	tid, err := provider_execute(&req)
	if err != "" { return Tensor_Id{}, err }
	if verr := validate_result_contract(tid, a.backend, a.shape, out_strides, out_offset, a.dtype, a.device); verr != "" {
		r := tid; release_tensor(&r); return Tensor_Id{}, verr
	}
	return tid, ""
}

prim_to_dtype :: proc(a_id: Tensor_Id, target: DType) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	if dterr := check_dtype(target); dterr != "" { return Tensor_Id{}, dterr }
	out_strides := compute_c_strides(a.shape)
	defer delete(out_strides)
	req := Exec_Request{
		op = .To_Dtype, backend = a.backend, inputs = [2]Tensor_Id{a_id, {}},
		out_shape = a.shape, out_strides = out_strides, out_offset = 0,
		out_dtype = target, out_device = a.device,
	}
	tid, err := provider_execute(&req)
	if err != "" { return Tensor_Id{}, err }
	if verr := validate_result_contract(tid, a.backend, a.shape, out_strides, 0, target, a.device); verr != "" {
		r := tid; release_tensor(&r); return Tensor_Id{}, verr
	}
	return tid, ""
}

prim_to_device :: proc(a_id: Tensor_Id, target: Device) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	if derr := check_device(target); derr != "" {
		return Tensor_Id{}, derr
	}
	req := Exec_Request{
		op = .To_Device, backend = a.backend, inputs = [2]Tensor_Id{a_id, {}},
		out_shape = a.shape, out_strides = a.strides, out_offset = a.offset,
		out_dtype = a.dtype, out_device = target,
	}
	tid, err := provider_execute(&req)
	if err != "" { return Tensor_Id{}, err }
	if verr := validate_result_contract(tid, a.backend, a.shape, a.strides, a.offset, a.dtype, target); verr != "" {
		r := tid; release_tensor(&r); return Tensor_Id{}, verr
	}
	return tid, ""
}

prim_slice :: proc(a_id: Tensor_Id, dim, start, end: i64, step: i64 = 1) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	if step <= 0 {
		return Tensor_Id{}, strings.clone("OdinTORCH: slice step must be positive")
	}
	rank := i64(len(a.shape))
	d, derr := normalize_axis(dim, rank, false)
	if derr != "" { return Tensor_Id{}, derr }
	dim_len := a.shape[d]
	s := start
	e := end
	if s < 0 { s += dim_len }
	if e < 0 { e += dim_len }
	if s < 0 { s = 0 }
	if s > dim_len { s = dim_len }
	if e < s { e = s }
	if e > dim_len { e = dim_len }
	new_len := (e - s + step - 1) / step if e > s else 0
	new_shape := make([]i64, len(a.shape))
	copy(new_shape, a.shape)
	new_strides := make([]i64, len(a.strides))
	copy(new_strides, a.strides)
	defer delete(new_shape)
	defer delete(new_strides)
	new_shape[d] = new_len
	new_strides[d] *= step
	new_offset := a.offset + s * a.strides[d]
	req := Exec_Request{
		op = .Slice, backend = a.backend, inputs = [2]Tensor_Id{a_id, {}},
		out_shape = new_shape, out_strides = new_strides, out_offset = new_offset,
		out_dtype = a.dtype, out_device = a.device,
		axis = d, start = s, end = e, step = step,
	}
	tid, err := provider_execute(&req)
	if err != "" { return Tensor_Id{}, err }
	if verr := validate_result_contract(tid, a.backend, new_shape, new_strides, new_offset, a.dtype, a.device); verr != "" {
		r := tid; release_tensor(&r); return Tensor_Id{}, verr
	}
	return tid, ""
}

export_i64_values :: proc(t: ^Tensor_Entry) -> ([]i64, string) {
	n, nerr := checked_numel(t.shape)
	if nerr != "" { return nil, nerr }
	if dterr := check_dtype(t.dtype); dterr != "" { return nil, dterr }
	if n > i64(max(int) / dtype_size(t.dtype)) {
		return nil, strings.clone("OdinTORCH: tensor byte size overflows int")
	}
	bytes := make([]u8, int(n) * dtype_size(t.dtype))
	defer delete(bytes)
	if err := provider_copy_bytes(t, bytes); err != "" {
		return nil, err
	}
	out := make([]i64, int(n))
	switch t.dtype {
	case .I64:
		src := cast([^]i64)raw_data(bytes)
		for i in 0 ..< n { out[i] = src[i] }
	case .I32:
		src := cast([^]i32)raw_data(bytes)
		for i in 0 ..< n { out[i] = i64(src[i]) }
	case .F32:
		src := cast([^]f32)raw_data(bytes)
		for i in 0 ..< n { out[i] = i64(src[i]) }
	case .F64:
		src := cast([^]f64)raw_data(bytes)
		for i in 0 ..< n { out[i] = i64(src[i]) }
	}
	return out, ""
}

export_f64_values :: proc(t: ^Tensor_Entry) -> ([]f64, string) {
	n, nerr := checked_numel(t.shape)
	if nerr != "" { return nil, nerr }
	if dterr := check_dtype(t.dtype); dterr != "" { return nil, dterr }
	if n > i64(max(int) / dtype_size(t.dtype)) {
		return nil, strings.clone("OdinTORCH: tensor byte size overflows int")
	}
	bytes := make([]u8, int(n) * dtype_size(t.dtype))
	defer delete(bytes)
	if err := provider_copy_bytes(t, bytes); err != "" {
		return nil, err
	}
	out := make([]f64, int(n))
	switch t.dtype {
	case .F32:
		src := cast([^]f32)raw_data(bytes)
		for i in 0 ..< n { out[i] = f64(src[i]) }
	case .F64:
		src := cast([^]f64)raw_data(bytes)
		for i in 0 ..< n { out[i] = src[i] }
	case .I64:
		src := cast([^]i64)raw_data(bytes)
		for i in 0 ..< n { out[i] = f64(src[i]) }
	case .I32:
		src := cast([^]i32)raw_data(bytes)
		for i in 0 ..< n { out[i] = f64(src[i]) }
	}
	return out, ""
}

prim_index_select :: proc(a_id: Tensor_Id, dim: i64, index_id: Tensor_Id) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	idx_e, iok := get_tensor(index_id)
	if !iok { return Tensor_Id{}, strings.clone("OdinTORCH: stale index Tensor") }
	if idx_e.backend != a.backend || idx_e.device != a.device {
		return Tensor_Id{}, strings.clone("OdinTORCH: index tensor must use the same provider and device")
	}
	if len(idx_e.shape) != 1 || (idx_e.dtype != .I64 && idx_e.dtype != .I32) {
		return Tensor_Id{}, strings.clone("OdinTORCH: index_select requires a 1-D integer index tensor")
	}
	rank := i64(len(a.shape))
	d, derr := normalize_axis(dim, rank, false)
	if derr != "" { return Tensor_Id{}, derr }
	indices, ierr := export_i64_values(idx_e)
	if ierr != "" { return Tensor_Id{}, ierr }
	defer delete(indices)
	dim_len := a.shape[d]
	for ix in indices {
		if ix < 0 || ix >= dim_len {
			return Tensor_Id{}, strings.clone("OdinTORCH: index_select index out of bounds")
		}
	}
	new_shape := make([]i64, len(a.shape))
	copy(new_shape, a.shape)
	new_shape[d] = i64(len(indices))
	defer delete(new_shape)
	out_strides := compute_c_strides(new_shape)
	defer delete(out_strides)
	req := Exec_Request{
		op = .Index_Select, backend = a.backend,
		inputs = [2]Tensor_Id{a_id, index_id}, has_input_1 = true,
		out_shape = new_shape, out_strides = out_strides, out_offset = 0,
		out_dtype = a.dtype, out_device = a.device, axis = d,
	}
	tid, err := provider_execute(&req)
	if err != "" { return Tensor_Id{}, err }
	if verr := validate_result_contract(tid, a.backend, new_shape, out_strides, 0, a.dtype, a.device); verr != "" {
		r := tid; release_tensor(&r); return Tensor_Id{}, verr
	}
	return tid, ""
}

prim_detach :: proc(a_id: Tensor_Id) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	if !retain_storage(a.storage) {
		return Tensor_Id{}, strings.clone("OdinTORCH: stale storage")
	}
	tid := register_tensor(a.storage, a.shape, a.strides, a.dtype, a.device, a.backend, false, true, a.offset)
	return tid, ""
}

prim_mutate_zero :: proc(tid: Tensor_Id) -> string {
	e, ok := get_tensor(tid)
	if !ok { return strings.clone("OdinTORCH: stale Tensor") }
	return provider_mutate_zero(e)
}

// Data access primitives (dtype decoding is Odin-owned) ----------------------

prim_to_f64_slice :: proc(tid: Tensor_Id) -> ([]f64, string) {
	e, ok := get_tensor(tid)
	if !ok { return nil, strings.clone("OdinTORCH: stale or destroyed Tensor") }
	if e.dtype != .F64 {
		return nil, strings.clone("OdinTORCH: to_f64_slice requires an F64 tensor")
	}
	n, nerr := checked_numel(e.shape)
	if nerr != "" { return nil, nerr }
	if n > i64(max(int) / size_of(f64)) {
		return nil, strings.clone("OdinTORCH: tensor byte size overflows int")
	}
	bytes := make([]u8, int(n) * size_of(f64))
	defer delete(bytes)
	if err := provider_copy_bytes(e, bytes); err != "" { return nil, err }
	out := make([]f64, int(n))
	src := cast([^]f64)raw_data(bytes)
	for i in 0 ..< n { out[i] = src[i] }
	return out, ""
}

prim_to_f32_slice :: proc(tid: Tensor_Id) -> ([]f32, string) {
	e, ok := get_tensor(tid)
	if !ok { return nil, strings.clone("OdinTORCH: stale or destroyed Tensor") }
	if e.dtype != .F32 {
		return nil, strings.clone("OdinTORCH: to_f32_slice requires an F32 tensor")
	}
	n, nerr := checked_numel(e.shape)
	if nerr != "" { return nil, nerr }
	if n > i64(max(int) / size_of(f32)) {
		return nil, strings.clone("OdinTORCH: tensor byte size overflows int")
	}
	bytes := make([]u8, int(n) * size_of(f32))
	defer delete(bytes)
	if err := provider_copy_bytes(e, bytes); err != "" { return nil, err }
	out := make([]f32, int(n))
	src := cast([^]f32)raw_data(bytes)
	for i in 0 ..< n { out[i] = src[i] }
	return out, ""
}

prim_to_i64_slice :: proc(tid: Tensor_Id) -> ([]i64, string) {
	e, ok := get_tensor(tid)
	if !ok { return nil, strings.clone("OdinTORCH: stale or destroyed Tensor") }
	if e.dtype != .I64 {
		return nil, strings.clone("OdinTORCH: to_i64_slice requires an I64 tensor")
	}
	n, nerr := checked_numel(e.shape)
	if nerr != "" { return nil, nerr }
	if n > i64(max(int) / size_of(i64)) {
		return nil, strings.clone("OdinTORCH: tensor byte size overflows int")
	}
	bytes := make([]u8, int(n) * size_of(i64))
	defer delete(bytes)
	if err := provider_copy_bytes(e, bytes); err != "" { return nil, err }
	out := make([]i64, int(n))
	src := cast([^]i64)raw_data(bytes)
	for i in 0 ..< n { out[i] = src[i] }
	return out, ""
}

prim_to_i32_slice :: proc(tid: Tensor_Id) -> ([]i32, string) {
	e, ok := get_tensor(tid)
	if !ok { return nil, strings.clone("OdinTORCH: stale or destroyed Tensor") }
	if e.dtype != .I32 {
		return nil, strings.clone("OdinTORCH: to_i32_slice requires an I32 tensor")
	}
	n, nerr := checked_numel(e.shape)
	if nerr != "" { return nil, nerr }
	if n > i64(max(int) / size_of(i32)) {
		return nil, strings.clone("OdinTORCH: tensor byte size overflows int")
	}
	bytes := make([]u8, int(n) * size_of(i32))
	defer delete(bytes)
	if err := provider_copy_bytes(e, bytes); err != "" { return nil, err }
	out := make([]i32, int(n))
	src := cast([^]i32)raw_data(bytes)
	for i in 0 ..< n { out[i] = src[i] }
	return out, ""
}

prim_item_f64 :: proc(tid: Tensor_Id) -> (f64, string) {
	e, ok := get_tensor(tid)
	if !ok { return 0, strings.clone("OdinTORCH: stale or destroyed Tensor") }
	n, _ := checked_numel(e.shape)
	if n != 1 {
		return 0, strings.clone("OdinTORCH: item_f64 requires a tensor with one element")
	}
	vals, err := export_f64_values(e)
	if err != "" { return 0, err }
	defer delete(vals)
	return vals[0], ""
}

prim_item_i64 :: proc(tid: Tensor_Id) -> (i64, string) {
	e, ok := get_tensor(tid)
	if !ok { return 0, strings.clone("OdinTORCH: stale or destroyed Tensor") }
	n, _ := checked_numel(e.shape)
	if n != 1 {
		return 0, strings.clone("OdinTORCH: item_i64 requires a tensor with one element")
	}
	if e.dtype == .I64 || e.dtype == .I32 {
		vals, err := export_i64_values(e)
		if err != "" { return 0, err }
		defer delete(vals)
		return vals[0], ""
	}
	v, err := prim_item_f64(tid)
	if err != "" { return 0, err }
	if math.is_nan(v) || math.is_inf(v) || v < -9223372036854775808.0 || v >= 9223372036854775808.0 {
		return 0, strings.clone("OdinTORCH: scalar value is non-finite or out of i64 range")
	}
	return i64(v), ""
}
