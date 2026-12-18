// Pure Odin CPU reference provider and provider contract.
// Zero dependencies on LibTorch, Futhark, or C++.
package core

import "core:fmt"
import "core:math"
import "core:slice"
import "core:strings"

native_storage_capabilities :: proc "contextless" () -> Storage_Capabilities {
	return Storage_Capabilities{
		name = "Odin Native CPU",
		backend = .Native_CPU,
		supports_f32 = true,
		supports_f64 = true,
		supports_i64 = true,
		supports_i32 = true,
		supports_copy_bytes = true,
		supports_mutate_zero = true,
	}
}

native_kernel_capabilities :: proc "contextless" () -> Kernel_Capabilities {
	return Kernel_Capabilities{
		name = "Odin Native CPU",
		provider_id = "native_cpu",
		supports_f32 = true,
		supports_f64 = true,
		supports_i64 = true,
		supports_i32 = true,
		supports_elementwise = true,
		supports_scalar = true,
		supports_matmul = true,
		supports_reductions = true,
		supports_grad = true,
		failure_isolation = false,
	}
}

@(private = "file")
is_integer_dtype :: proc(dt: DType) -> bool {
	return dt == .I64 || dt == .I32
}

@(private = "file")
read_integer_elem :: proc(s: ^Storage_Entry, idx: i64) -> i64 {
	if s.dtype == .I32 {
		p := cast([^]i32)raw_data(s.raw_bytes)
		return i64(p[idx])
	}
	p := cast([^]i64)raw_data(s.raw_bytes)
	return p[idx]
}

@(private = "file")
wrap_add64 :: proc(a, b: i64) -> i64 { return i64(u64(a) + u64(b)) }
@(private = "file")
wrap_sub64 :: proc(a, b: i64) -> i64 { return i64(u64(a) - u64(b)) }
@(private = "file")
wrap_mul64 :: proc(a, b: i64) -> i64 { return i64(u64(a) * u64(b)) }
@(private = "file")
wrap_neg64 :: proc(a: i64) -> i64 { return i64(u64(0) - u64(a)) }

// Low-level typed element accessors over Storage_Entry.raw_bytes --------------

@(private = "file")
read_elem_f64 :: proc(s: ^Storage_Entry, idx: i64) -> f64 {
	switch s.dtype {
	case .F32:
		p := cast([^]f32)raw_data(s.raw_bytes)
		return f64(p[idx])
	case .F64:
		p := cast([^]f64)raw_data(s.raw_bytes)
		return p[idx]
	case .I64:
		p := cast([^]i64)raw_data(s.raw_bytes)
		return f64(p[idx])
	case .I32:
		p := cast([^]i32)raw_data(s.raw_bytes)
		return f64(p[idx])
	}
	return 0
}

@(private = "file")
write_elem_f64 :: proc(s: ^Storage_Entry, idx: i64, val: f64) {
	switch s.dtype {
	case .F32:
		p := cast([^]f32)raw_data(s.raw_bytes)
		p[idx] = f32(val)
	case .F64:
		p := cast([^]f64)raw_data(s.raw_bytes)
		p[idx] = val
	case .I64:
		p := cast([^]i64)raw_data(s.raw_bytes)
		p[idx] = i64(val)
	case .I32:
		p := cast([^]i32)raw_data(s.raw_bytes)
		p[idx] = i32(val)
	}
}

@(private = "file")
read_elem_i64 :: proc(s: ^Storage_Entry, idx: i64) -> i64 {
	switch s.dtype {
	case .I64:
		p := cast([^]i64)raw_data(s.raw_bytes)
		return p[idx]
	case .I32:
		p := cast([^]i32)raw_data(s.raw_bytes)
		return i64(p[idx])
	case .F32:
		p := cast([^]f32)raw_data(s.raw_bytes)
		return i64(p[idx])
	case .F64:
		p := cast([^]f64)raw_data(s.raw_bytes)
		return i64(p[idx])
	}
	return 0
}

@(private = "file")
write_elem_i64 :: proc(s: ^Storage_Entry, idx: i64, val: i64) {
	switch s.dtype {
	case .I64:
		p := cast([^]i64)raw_data(s.raw_bytes)
		p[idx] = val
	case .I32:
		p := cast([^]i32)raw_data(s.raw_bytes)
		p[idx] = i32(val)
	case .F32:
		p := cast([^]f32)raw_data(s.raw_bytes)
		p[idx] = f32(val)
	case .F64:
		p := cast([^]f64)raw_data(s.raw_bytes)
		p[idx] = f64(val)
	}
}

// Compute storage offset for logical flat index under arbitrary shape/strides.
@(private = "file")
logical_to_storage_idx :: proc(flat: i64, shape, strides: []i64, offset: i64) -> i64 {
	if len(shape) == 0 {
		return offset
	}
	rem := flat
	pos := offset
	for i := len(shape) - 1; i >= 0; i -= 1 {
		d := shape[i]
		if d > 0 {
			coord := rem % d
			rem /= d
			pos += coord * strides[i]
		}
	}
	return pos
}

// Compute broadcast storage index for output flat index into operand (shape, strides).
@(private = "file")
broadcast_storage_idx :: proc(out_coords: []i64, shape, strides: []i64, offset: i64) -> i64 {
	out_rank := len(out_coords)
	in_rank := len(shape)
	pos := offset
	for i in 0 ..< in_rank {
		coord := out_coords[out_rank - in_rank + i]
		if shape[i] == 1 {
			coord = 0
		}
		pos += coord * strides[i]
	}
	return pos
}

@(private = "file")
unflatten_coords :: proc(flat: i64, shape: []i64, coords: []i64) {
	rem := flat
	for i := len(shape) - 1; i >= 0; i -= 1 {
		d := shape[i]
		if d > 0 {
			coords[i] = rem % d
			rem /= d
		} else {
			coords[i] = 0
		}
	}
}

// Native CPU allocation & creation -------------------------------------------

native_alloc_tensor :: proc(
	shape: []i64,
	dtype: DType,
	requires_grad := false,
	device := Device{},
) -> (Tensor_Id, string) {
	if dev_err := check_device(device); dev_err != "" {
		return Tensor_Id{}, dev_err
	}
	n, err := checked_numel(shape)
	if err != "" {
		return Tensor_Id{}, err
	}
	nbytes := int(n) * dtype_size(dtype)
	raw := make([]u8, nbytes)
	sid := alloc_storage(.Native_CPU, dtype, device, n, raw)
	strides := compute_c_strides(shape)
	defer delete(strides)
	tid := register_tensor(sid, shape, strides, dtype, device, .Native_CPU, requires_grad, true)
	return tid, ""
}

native_zeros :: proc(shape: []i64, dtype := DType.F32, requires_grad := false, device := Device{}) -> (Tensor_Id, string) {
	return native_alloc_tensor(shape, dtype, requires_grad, device)
}

native_ones :: proc(shape: []i64, dtype := DType.F32, requires_grad := false, device := Device{}) -> (Tensor_Id, string) {
	return native_full(shape, 1.0, dtype, requires_grad, device)
}

native_full :: proc(shape: []i64, value: f64, dtype := DType.F32, requires_grad := false, device := Device{}) -> (Tensor_Id, string) {
	tid, err := native_alloc_tensor(shape, dtype, requires_grad, device)
	if err != "" {
		return Tensor_Id{}, err
	}
	entry, _ := get_tensor(tid)
	s, _ := get_storage(entry.storage)
	for i in 0 ..< s.numel {
		write_elem_f64(s, i, value)
	}
	return tid, ""
}

native_eye :: proc(n: i64, dtype := DType.F32, device := Device{}) -> (Tensor_Id, string) {
	if n < 0 {
		return Tensor_Id{}, strings.clone("OdinTORCH: eye size must be non-negative")
	}
	tid, err := native_zeros([]i64{n, n}, dtype, false, device)
	if err != "" {
		return Tensor_Id{}, err
	}
	entry, _ := get_tensor(tid)
	s, _ := get_storage(entry.storage)
	for i in 0 ..< n {
		write_elem_f64(s, i * n + i, 1.0)
	}
	return tid, ""
}

native_arange :: proc(start, end, step: f64, dtype := DType.F64, device := Device{}) -> (Tensor_Id, string) {
	if step == 0.0 {
		return Tensor_Id{}, strings.clone("OdinTORCH: arange step must be non-zero")
	}
	count := i64(math.ceil((end - start) / step))
	if count < 0 {
		count = 0
	}
	tid, err := native_alloc_tensor([]i64{count}, dtype, false, device)
	if err != "" {
		return Tensor_Id{}, err
	}
	entry, _ := get_tensor(tid)
	s, _ := get_storage(entry.storage)
	for i in 0 ..< count {
		write_elem_f64(s, i, start + f64(i) * step)
	}
	return tid, ""
}

native_from_f64 :: proc(data: []f64, shape: []i64, dtype := DType.F64, requires_grad := false, device := Device{}) -> (Tensor_Id, string) {
	n, n_err := checked_numel(shape)
	if n_err != "" {
		return Tensor_Id{}, n_err
	}
	if i64(len(data)) < n {
		return Tensor_Id{}, strings.clone("OdinTORCH: data slice is shorter than the shape requires")
	}
	tid, err := native_alloc_tensor(shape, dtype, requires_grad, device)
	if err != "" {
		return Tensor_Id{}, err
	}
	entry, _ := get_tensor(tid)
	s, _ := get_storage(entry.storage)
	for i in 0 ..< n {
		write_elem_f64(s, i, data[i])
	}
	return tid, ""
}

native_from_f32 :: proc(data: []f32, shape: []i64, dtype := DType.F32, requires_grad := false, device := Device{}) -> (Tensor_Id, string) {
	n, n_err := checked_numel(shape)
	if n_err != "" {
		return Tensor_Id{}, n_err
	}
	if i64(len(data)) < n {
		return Tensor_Id{}, strings.clone("OdinTORCH: data slice is shorter than the shape requires")
	}
	tid, err := native_alloc_tensor(shape, dtype, requires_grad, device)
	if err != "" {
		return Tensor_Id{}, err
	}
	entry, _ := get_tensor(tid)
	s, _ := get_storage(entry.storage)
	for i in 0 ..< n {
		write_elem_f64(s, i, f64(data[i]))
	}
	return tid, ""
}

native_from_i64 :: proc(data: []i64, shape: []i64, dtype := DType.I64, requires_grad := false, device := Device{}) -> (Tensor_Id, string) {
	n, n_err := checked_numel(shape)
	if n_err != "" {
		return Tensor_Id{}, n_err
	}
	if i64(len(data)) < n {
		return Tensor_Id{}, strings.clone("OdinTORCH: data slice is shorter than the shape requires")
	}
	tid, err := native_alloc_tensor(shape, dtype, requires_grad, device)
	if err != "" {
		return Tensor_Id{}, err
	}
	entry, _ := get_tensor(tid)
	s, _ := get_storage(entry.storage)
	for i in 0 ..< n {
		write_elem_i64(s, i, data[i])
	}
	return tid, ""
}

native_from_i32 :: proc(data: []i32, shape: []i64, dtype := DType.I32, requires_grad := false, device := Device{}) -> (Tensor_Id, string) {
	n, n_err := checked_numel(shape)
	if n_err != "" {
		return Tensor_Id{}, n_err
	}
	if i64(len(data)) < n {
		return Tensor_Id{}, strings.clone("OdinTORCH: data slice is shorter than the shape requires")
	}
	tid, err := native_alloc_tensor(shape, dtype, requires_grad, device)
	if err != "" {
		return Tensor_Id{}, err
	}
	entry, _ := get_tensor(tid)
	s, _ := get_storage(entry.storage)
	for i in 0 ..< n {
		write_elem_i64(s, i, i64(data[i]))
	}
	return tid, ""
}

// Data copy & scalar extraction ----------------------------------------------

native_to_f64_slice :: proc(tid: Tensor_Id) -> ([]f64, string) {
	entry, ok := get_tensor(tid)
	if !ok {
		return nil, strings.clone("OdinTORCH: stale or destroyed Tensor")
	}
	s, sok := get_storage(entry.storage)
	if !sok {
		return nil, strings.clone("OdinTORCH: stale storage")
	}
	n, _ := checked_numel(entry.shape)
	out := make([]f64, int(n))
	for i in 0 ..< n {
		idx := logical_to_storage_idx(i, entry.shape, entry.strides, entry.offset)
		out[i] = read_elem_f64(s, idx)
	}
	return out, ""
}

native_to_f32_slice :: proc(tid: Tensor_Id) -> ([]f32, string) {
	entry, ok := get_tensor(tid)
	if !ok {
		return nil, strings.clone("OdinTORCH: stale or destroyed Tensor")
	}
	s, sok := get_storage(entry.storage)
	if !sok {
		return nil, strings.clone("OdinTORCH: stale storage")
	}
	n, _ := checked_numel(entry.shape)
	out := make([]f32, int(n))
	for i in 0 ..< n {
		idx := logical_to_storage_idx(i, entry.shape, entry.strides, entry.offset)
		out[i] = f32(read_elem_f64(s, idx))
	}
	return out, ""
}

native_to_i64_slice :: proc(tid: Tensor_Id) -> ([]i64, string) {
	entry, ok := get_tensor(tid)
	if !ok {
		return nil, strings.clone("OdinTORCH: stale or destroyed Tensor")
	}
	s, sok := get_storage(entry.storage)
	if !sok {
		return nil, strings.clone("OdinTORCH: stale storage")
	}
	n, _ := checked_numel(entry.shape)
	out := make([]i64, int(n))
	for i in 0 ..< n {
		idx := logical_to_storage_idx(i, entry.shape, entry.strides, entry.offset)
		out[i] = read_elem_i64(s, idx)
	}
	return out, ""
}

native_item_f64 :: proc(tid: Tensor_Id) -> (f64, string) {
	entry, ok := get_tensor(tid)
	if !ok {
		return 0, strings.clone("OdinTORCH: stale or destroyed Tensor")
	}
	n, _ := checked_numel(entry.shape)
	if n != 1 {
		return 0, strings.clone("OdinTORCH: item_f64 requires a tensor with one element")
	}
	s, _ := get_storage(entry.storage)
	return read_elem_f64(s, entry.offset), ""
}

native_item_i64 :: proc(tid: Tensor_Id) -> (i64, string) {
	entry, ok := get_tensor(tid)
	if !ok {
		return 0, strings.clone("OdinTORCH: stale or destroyed Tensor")
	}
	n, _ := checked_numel(entry.shape)
	if n != 1 {
		return 0, strings.clone("OdinTORCH: item_i64 requires a tensor with one element")
	}
	s, _ := get_storage(entry.storage)
	if is_floating_dtype(s.dtype) {
		v := read_elem_f64(s, entry.offset)
		if math.is_nan(v) || math.is_inf(v) || v < -9223372036854775808.0 || v >= 9223372036854775808.0 {
			return 0, strings.clone("OdinTORCH: scalar value is non-finite or out of i64 range")
		}
		return i64(v), ""
	}
	return read_elem_i64(s, entry.offset), ""
}

// Layout & conversion --------------------------------------------------------

native_clone :: proc(tid: Tensor_Id) -> (Tensor_Id, string) {
	entry, ok := get_tensor(tid)
	if !ok {
		return Tensor_Id{}, strings.clone("OdinTORCH: stale or destroyed Tensor")
	}
	s, _ := get_storage(entry.storage)
	out_id, err := native_alloc_tensor(entry.shape, entry.dtype, false, entry.device)
	if err != "" {
		return Tensor_Id{}, err
	}
	out_e, _ := get_tensor(out_id)
	out_s, _ := get_storage(out_e.storage)
	n, _ := checked_numel(entry.shape)
	for i in 0 ..< n {
		idx := logical_to_storage_idx(i, entry.shape, entry.strides, entry.offset)
		if is_floating_dtype(entry.dtype) {
			write_elem_f64(out_s, i, read_elem_f64(s, idx))
		} else {
			write_elem_i64(out_s, i, read_elem_i64(s, idx))
		}
	}
	return out_id, ""
}

native_to_dtype :: proc(tid: Tensor_Id, target: DType) -> (Tensor_Id, string) {
	entry, ok := get_tensor(tid)
	if !ok {
		return Tensor_Id{}, strings.clone("OdinTORCH: stale or destroyed Tensor")
	}
	s, _ := get_storage(entry.storage)
	out_id, err := native_alloc_tensor(entry.shape, target, false, entry.device)
	if err != "" {
		return Tensor_Id{}, err
	}
	out_e, _ := get_tensor(out_id)
	out_s, _ := get_storage(out_e.storage)
	n, _ := checked_numel(entry.shape)
	for i in 0 ..< n {
		idx := logical_to_storage_idx(i, entry.shape, entry.strides, entry.offset)
		if is_floating_dtype(entry.dtype) {
			write_elem_f64(out_s, i, read_elem_f64(s, idx))
		} else {
			write_elem_i64(out_s, i, read_elem_i64(s, idx))
		}
	}
	return out_id, ""
}

native_reshape :: proc(tid: Tensor_Id, new_shape: []i64) -> (Tensor_Id, string) {
	entry, ok := get_tensor(tid)
	if !ok {
		return Tensor_Id{}, strings.clone("OdinTORCH: stale or destroyed Tensor")
	}
	n, _ := checked_numel(entry.shape)
	resolved, err := infer_reshape(n, new_shape)
	if err != "" {
		return Tensor_Id{}, err
	}
	defer delete(resolved)

	if is_contiguous_layout(entry.shape, entry.strides) {
		retain_storage(entry.storage)
		strides := compute_c_strides(resolved)
		defer delete(strides)
		return register_tensor(entry.storage, resolved, strides, entry.dtype, entry.device, .Native_CPU, false, false, entry.offset), ""
	}
	// Non-contiguous reshape copies to contiguous storage.
	cloned, cerr := native_clone(tid)
	if cerr != "" {
		return Tensor_Id{}, cerr
	}
	ce, _ := get_tensor(cloned)
	retain_storage(ce.storage)
	strides := compute_c_strides(resolved)
	defer delete(strides)
	res := register_tensor(ce.storage, resolved, strides, ce.dtype, ce.device, .Native_CPU, false, false, 0)
	release_tensor(&cloned)
	return res, ""
}

native_transpose :: proc(tid: Tensor_Id, dim0, dim1: i64) -> (Tensor_Id, string) {
	entry, ok := get_tensor(tid)
	if !ok {
		return Tensor_Id{}, strings.clone("OdinTORCH: stale or destroyed Tensor")
	}
	rank := i64(len(entry.shape))
	d0, e0 := normalize_axis(dim0, rank, false)
	if e0 != "" {
		return Tensor_Id{}, e0
	}
	d1, e1 := normalize_axis(dim1, rank, false)
	if e1 != "" {
		return Tensor_Id{}, e1
	}
	new_shape := slice.clone(entry.shape)
	new_strides := slice.clone(entry.strides)
	defer delete(new_shape)
	defer delete(new_strides)
	new_shape[d0], new_shape[d1] = new_shape[d1], new_shape[d0]
	new_strides[d0], new_strides[d1] = new_strides[d1], new_strides[d0]
	retain_storage(entry.storage)
	return register_tensor(entry.storage, new_shape, new_strides, entry.dtype, entry.device, .Native_CPU, false, false, entry.offset), ""
}

native_slice :: proc(tid: Tensor_Id, dim, start, end: i64, step: i64 = 1) -> (Tensor_Id, string) {
	entry, ok := get_tensor(tid)
	if !ok {
		return Tensor_Id{}, strings.clone("OdinTORCH: stale or destroyed Tensor")
	}
	if step <= 0 {
		return Tensor_Id{}, strings.clone("OdinTORCH: slice step must be positive")
	}
	rank := i64(len(entry.shape))
	d, err := normalize_axis(dim, rank, false)
	if err != "" {
		return Tensor_Id{}, err
	}
	dim_len := entry.shape[d]
	s := start
	e := end
	if s < 0 { s += dim_len }
	if e < 0 { e += dim_len }
	if s < 0 { s = 0 }
	if s > dim_len { s = dim_len }
	if e < s { e = s }
	if e > dim_len { e = dim_len }
	new_len := (e - s + step - 1) / step if e > s else 0

	new_shape := slice.clone(entry.shape)
	new_strides := slice.clone(entry.strides)
	defer delete(new_shape)
	defer delete(new_strides)
	new_shape[d] = new_len
	new_strides[d] *= step
	new_offset := entry.offset + s * entry.strides[d]
	retain_storage(entry.storage)
	return register_tensor(entry.storage, new_shape, new_strides, entry.dtype, entry.device, .Native_CPU, false, false, new_offset), ""
}

native_index_select :: proc(tid: Tensor_Id, dim: i64, index_tid: Tensor_Id) -> (Tensor_Id, string) {
	entry, ok := get_tensor(tid)
	if !ok {
		return Tensor_Id{}, strings.clone("OdinTORCH: stale or destroyed Tensor")
	}
	idx_e, iok := get_tensor(index_tid)
	if !iok {
		return Tensor_Id{}, strings.clone("OdinTORCH: stale or destroyed index Tensor")
	}
	if len(idx_e.shape) != 1 || (idx_e.dtype != .I64 && idx_e.dtype != .I32) {
		return Tensor_Id{}, strings.clone("OdinTORCH: index_select requires a 1-D integer index tensor")
	}
	rank := i64(len(entry.shape))
	d, err := normalize_axis(dim, rank, false)
	if err != "" {
		return Tensor_Id{}, err
	}
	indices, _ := native_to_i64_slice(index_tid)
	defer delete(indices)
	dim_len := entry.shape[d]
	for ix in indices {
		if ix < 0 || ix >= dim_len {
			return Tensor_Id{}, fmt.aprintf("OdinTORCH: index %d out of bounds for size %d", ix, dim_len)
		}
	}
	out_shape := slice.clone(entry.shape)
	defer delete(out_shape)
	out_shape[d] = i64(len(indices))
	out_id, aerr := native_alloc_tensor(out_shape, entry.dtype, false, entry.device)
	if aerr != "" {
		return Tensor_Id{}, aerr
	}
	out_e, _ := get_tensor(out_id)
	out_s, _ := get_storage(out_e.storage)
	in_s, _ := get_storage(entry.storage)

	out_n, _ := checked_numel(out_shape)
	coords := make([]i64, len(out_shape))
	defer delete(coords)
	for i in 0 ..< out_n {
		unflatten_coords(i, out_shape, coords)
		coords[d] = indices[coords[d]]
		pos := entry.offset
		for k in 0 ..< len(coords) {
			pos += coords[k] * entry.strides[k]
		}
		if is_integer_dtype(entry.dtype) {
			write_elem_i64(out_s, i, read_integer_elem(in_s, pos))
		} else {
			write_elem_f64(out_s, i, read_elem_f64(in_s, pos))
		}
	}
	return out_id, ""
}

// Elementwise, scalar, unary, matmul & reductions ----------------------------

Binary_Op :: enum { Add, Sub, Mul, Div }
Unary_Op  :: enum { Neg, Abs, Exp, Log, Sqrt, Sin, Cos }

native_binary :: proc(a_id, b_id: Tensor_Id, op: Binary_Op) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor a") }
	b, bok := get_tensor(b_id)
	if !bok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor b") }

	out_shape, berr := broadcast_shapes(a.shape, b.shape)
	if berr != "" { return Tensor_Id{}, berr }
	defer delete(out_shape)

	out_dt := promote_dtypes(a.dtype, b.dtype)
	if op == .Div && !is_floating_dtype(out_dt) {
		out_dt = .F32
	}
	out_id, aerr := native_alloc_tensor(out_shape, out_dt, false, a.device)
	if aerr != "" { return Tensor_Id{}, aerr }

	out_e, _ := get_tensor(out_id)
	out_s, _ := get_storage(out_e.storage)
	sa, _ := get_storage(a.storage)
	sb, _ := get_storage(b.storage)
	out_n, _ := checked_numel(out_shape)
	coords := make([]i64, len(out_shape))
	defer delete(coords)

	for i in 0 ..< out_n {
		unflatten_coords(i, out_shape, coords)
		ia := broadcast_storage_idx(coords, a.shape, a.strides, a.offset)
		ib := broadcast_storage_idx(coords, b.shape, b.strides, b.offset)
		if is_integer_dtype(out_dt) {
			va := read_integer_elem(sa, ia)
			vb := read_integer_elem(sb, ib)
			res: i64
			switch op {
			case .Add: res = wrap_add64(va, vb)
			case .Sub: res = wrap_sub64(va, vb)
			case .Mul: res = wrap_mul64(va, vb)
			case .Div: res = 0
			}
			write_elem_i64(out_s, i, res)
		} else {
			va := read_elem_f64(sa, ia)
			vb := read_elem_f64(sb, ib)
			res: f64
			switch op {
			case .Add: res = va + vb
			case .Sub: res = va - vb
			case .Mul: res = va * vb
			case .Div: res = va / vb
			}
			write_elem_f64(out_s, i, res)
		}
	}
	return out_id, ""
}

native_scalar_op_with_dtype :: proc(a_id: Tensor_Id, scalar: f64, op: Binary_Op, is_pow: bool, out_dtype: DType) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	out_id, aerr := native_alloc_tensor(a.shape, out_dtype, false, a.device)
	if aerr != "" { return Tensor_Id{}, aerr }
	out_e, _ := get_tensor(out_id)
	out_s, _ := get_storage(out_e.storage)
	sa, _ := get_storage(a.storage)
	n, _ := checked_numel(a.shape)
	for i in 0 ..< n {
		ia := logical_to_storage_idx(i, a.shape, a.strides, a.offset)
		va := read_elem_f64(sa, ia)
		res: f64
		if is_pow {
			res = math.pow(va, scalar)
		} else {
			switch op {
			case .Add: res = va + scalar
			case .Sub: res = va - scalar
			case .Mul: res = va * scalar
			case .Div: res = va / scalar
			}
		}
		write_elem_f64(out_s, i, res)
	}
	return out_id, ""
}

native_scalar_op :: proc(a_id: Tensor_Id, scalar: f64, op: Binary_Op, is_pow := false) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	return native_scalar_op_with_dtype(a_id, scalar, op, is_pow, a.dtype)
}

// Exact integer scalar path: no f64 conversion for integer tensors. Integer
// scalars truncate to the output integer dtype and wrap; floating tensors
// convert the scalar to their own floating dtype.
native_scalar_op_i64_with_dtype :: proc(a_id: Tensor_Id, scalar: i64, op: Binary_Op, out_dtype: DType) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	out_id, aerr := native_alloc_tensor(a.shape, out_dtype, false, a.device)
	if aerr != "" { return Tensor_Id{}, aerr }
	out_e, _ := get_tensor(out_id)
	out_s, _ := get_storage(out_e.storage)
	sa, _ := get_storage(a.storage)
	n, _ := checked_numel(a.shape)
	if is_integer_dtype(out_dtype) {
		scalar_value := i64(i32(scalar)) if out_dtype == .I32 else scalar
		for i in 0 ..< n {
			ia := logical_to_storage_idx(i, a.shape, a.strides, a.offset)
			va := read_integer_elem(sa, ia)
			res: i64
			switch op {
			case .Add: res = wrap_add64(va, scalar_value)
			case .Sub: res = wrap_sub64(va, scalar_value)
			case .Mul: res = wrap_mul64(va, scalar_value)
			case .Div: res = 0
			}
			write_elem_i64(out_s, i, res)
		}
	} else {
		scalar_value := f64(f32(scalar)) if out_dtype == .F32 else f64(scalar)
		for i in 0 ..< n {
			ia := logical_to_storage_idx(i, a.shape, a.strides, a.offset)
			va := read_elem_f64(sa, ia)
			res: f64
			switch op {
			case .Add: res = va + scalar_value
			case .Sub: res = va - scalar_value
			case .Mul: res = va * scalar_value
			case .Div: res = va / scalar_value
			}
			write_elem_f64(out_s, i, res)
		}
	}
	return out_id, ""
}

native_unary :: proc(a_id: Tensor_Id, op: Unary_Op) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	out_id, aerr := native_alloc_tensor(a.shape, a.dtype, false, a.device)
	if aerr != "" { return Tensor_Id{}, aerr }
	out_e, _ := get_tensor(out_id)
	out_s, _ := get_storage(out_e.storage)
	sa, _ := get_storage(a.storage)
	n, _ := checked_numel(a.shape)
	for i in 0 ..< n {
		ia := logical_to_storage_idx(i, a.shape, a.strides, a.offset)
		if is_integer_dtype(a.dtype) && (op == .Neg || op == .Abs) {
			va := read_integer_elem(sa, ia)
			res: i64
			if op == .Neg {
				res = wrap_neg64(va)
			} else {
				res = wrap_neg64(va) if va < 0 else va
			}
			write_elem_i64(out_s, i, res)
			continue
		}
		va := read_elem_f64(sa, ia)
		res: f64
		switch op {
		case .Neg:  res = -va
		case .Abs:  res = math.abs(va)
		case .Exp:  res = math.exp(va)
		case .Log:  res = math.ln(va)
		case .Sqrt: res = math.sqrt(va)
		case .Sin:  res = math.sin(va)
		case .Cos:  res = math.cos(va)
		}
		write_elem_f64(out_s, i, res)
	}
	return out_id, ""
}

native_matmul :: proc(a_id, b_id: Tensor_Id) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor a") }
	b, bok := get_tensor(b_id)
	if !bok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor b") }
	if len(a.shape) != 2 || len(b.shape) != 2 {
		return Tensor_Id{}, strings.clone("OdinTORCH: native_matmul currently supports 2-D matrices")
	}
	m := a.shape[0]
	k := a.shape[1]
	n := b.shape[1]
	if k != b.shape[0] {
		return Tensor_Id{}, fmt.aprintf("OdinTORCH: matmul shape mismatch (%dx%d vs %dx%d)", m, k, b.shape[0], n)
	}
	out_dt := promote_dtypes(a.dtype, b.dtype)
	out_id, aerr := native_alloc_tensor([]i64{m, n}, out_dt, false, a.device)
	if aerr != "" { return Tensor_Id{}, aerr }
	out_e, _ := get_tensor(out_id)
	out_s, _ := get_storage(out_e.storage)
	sa, _ := get_storage(a.storage)
	sb, _ := get_storage(b.storage)
	if is_integer_dtype(out_dt) {
		for i in 0 ..< m {
			for j in 0 ..< n {
				acc: i64 = 0
				for p in 0 ..< k {
					va := read_integer_elem(sa, a.offset + i * a.strides[0] + p * a.strides[1])
					vb := read_integer_elem(sb, b.offset + p * b.strides[0] + j * b.strides[1])
					acc = wrap_add64(acc, wrap_mul64(va, vb))
				}
				write_elem_i64(out_s, i * n + j, acc)
			}
		}
	} else {
		for i in 0 ..< m {
			for j in 0 ..< n {
				acc: f64 = 0.0
				for p in 0 ..< k {
					va := read_elem_f64(sa, a.offset + i * a.strides[0] + p * a.strides[1])
					vb := read_elem_f64(sb, b.offset + p * b.strides[0] + j * b.strides[1])
					acc += va * vb
				}
				write_elem_f64(out_s, i * n + j, acc)
			}
		}
	}
	return out_id, ""
}

native_sum_all :: proc(a_id: Tensor_Id) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	out_dt := a.dtype
	if out_dt == .I32 { out_dt = .I64 }
	out_id, aerr := native_alloc_tensor([]i64{}, out_dt, false, a.device)
	if aerr != "" { return Tensor_Id{}, aerr }
	out_e, _ := get_tensor(out_id)
	out_s, _ := get_storage(out_e.storage)
	sa, _ := get_storage(a.storage)
	n, _ := checked_numel(a.shape)
	if is_integer_dtype(out_dt) {
		acc: i64 = 0
		for i in 0 ..< n {
			ia := logical_to_storage_idx(i, a.shape, a.strides, a.offset)
			acc = wrap_add64(acc, read_integer_elem(sa, ia))
		}
		write_elem_i64(out_s, 0, acc)
	} else {
		acc: f64 = 0.0
		for i in 0 ..< n {
			ia := logical_to_storage_idx(i, a.shape, a.strides, a.offset)
			acc += read_elem_f64(sa, ia)
		}
		write_elem_f64(out_s, 0, acc)
	}
	return out_id, ""
}

native_mean_all :: proc(a_id: Tensor_Id) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	n, _ := checked_numel(a.shape)
	s_id, serr := native_sum_all(a_id)
	if serr != "" { return Tensor_Id{}, serr }
	se, _ := get_tensor(s_id)
	ss, _ := get_storage(se.storage)
	val := read_elem_f64(ss, 0) / f64(n)
	write_elem_f64(ss, 0, val)
	return s_id, ""
}

native_min_all :: proc(a_id: Tensor_Id) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	n, _ := checked_numel(a.shape)
	if n == 0 { return Tensor_Id{}, strings.clone("OdinTORCH: min_all on empty tensor") }
	out_id, aerr := native_alloc_tensor([]i64{}, a.dtype, false, a.device)
	if aerr != "" { return Tensor_Id{}, aerr }
	out_e, _ := get_tensor(out_id)
	out_s, _ := get_storage(out_e.storage)
	sa, _ := get_storage(a.storage)
	if is_integer_dtype(a.dtype) {
		best := read_integer_elem(sa, logical_to_storage_idx(0, a.shape, a.strides, a.offset))
		for i in 1 ..< n {
			v := read_integer_elem(sa, logical_to_storage_idx(i, a.shape, a.strides, a.offset))
			if v < best { best = v }
		}
		write_elem_i64(out_s, 0, best)
	} else {
		best := read_elem_f64(sa, logical_to_storage_idx(0, a.shape, a.strides, a.offset))
		for i in 1 ..< n {
			v := read_elem_f64(sa, logical_to_storage_idx(i, a.shape, a.strides, a.offset))
			if v < best { best = v }
		}
		write_elem_f64(out_s, 0, best)
	}
	return out_id, ""
}

native_max_all :: proc(a_id: Tensor_Id) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	n, _ := checked_numel(a.shape)
	if n == 0 { return Tensor_Id{}, strings.clone("OdinTORCH: max_all on empty tensor") }
	out_id, aerr := native_alloc_tensor([]i64{}, a.dtype, false, a.device)
	if aerr != "" { return Tensor_Id{}, aerr }
	out_e, _ := get_tensor(out_id)
	out_s, _ := get_storage(out_e.storage)
	sa, _ := get_storage(a.storage)
	if is_integer_dtype(a.dtype) {
		best := read_integer_elem(sa, logical_to_storage_idx(0, a.shape, a.strides, a.offset))
		for i in 1 ..< n {
			v := read_integer_elem(sa, logical_to_storage_idx(i, a.shape, a.strides, a.offset))
			if v > best { best = v }
		}
		write_elem_i64(out_s, 0, best)
	} else {
		best := read_elem_f64(sa, logical_to_storage_idx(0, a.shape, a.strides, a.offset))
		for i in 1 ..< n {
			v := read_elem_f64(sa, logical_to_storage_idx(i, a.shape, a.strides, a.offset))
			if v > best { best = v }
		}
		write_elem_f64(out_s, 0, best)
	}
	return out_id, ""
}

native_sum_dim :: proc(a_id: Tensor_Id, dim: i64, keepdim: bool) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	rank := i64(len(a.shape))
	d, derr := normalize_axis(dim, rank, true)
	if derr != "" { return Tensor_Id{}, derr }
	if rank == 0 {
		return native_clone(a_id)
	}
	out_shape := reduction_shape(a.shape, d, keepdim)
	defer delete(out_shape)
	out_dt := a.dtype
	if out_dt == .I32 { out_dt = .I64 }
	out_id, aerr := native_zeros(out_shape, out_dt, false, a.device)
	if aerr != "" { return Tensor_Id{}, aerr }
	out_e, _ := get_tensor(out_id)
	out_s, _ := get_storage(out_e.storage)
	sa, _ := get_storage(a.storage)

	in_n, _ := checked_numel(a.shape)
	in_coords := make([]i64, len(a.shape))
	defer delete(in_coords)
	out_coords := make([]i64, len(out_shape))
	defer delete(out_coords)

	for i in 0 ..< in_n {
		unflatten_coords(i, a.shape, in_coords)
		ia := a.offset
		for k in 0 ..< len(in_coords) {
			ia += in_coords[k] * a.strides[k]
		}
		if keepdim {
			copy(out_coords, in_coords)
			out_coords[d] = 0
		} else {
			j := 0
			for k in 0 ..< len(in_coords) {
				if i64(k) != d {
					out_coords[j] = in_coords[k]
					j += 1
				}
			}
		}
		oi: i64 = 0
		for k in 0 ..< len(out_coords) {
			oi += out_coords[k] * out_e.strides[k]
		}
		if is_integer_dtype(a.dtype) {
			cur := read_integer_elem(out_s, oi)
			val := read_integer_elem(sa, ia)
			write_elem_i64(out_s, oi, wrap_add64(cur, val))
		} else {
			write_elem_f64(out_s, oi, read_elem_f64(out_s, oi) + read_elem_f64(sa, ia))
		}
	}
	return out_id, ""
}

native_mean_dim :: proc(a_id: Tensor_Id, dim: i64, keepdim: bool) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	rank := i64(len(a.shape))
	d, derr := normalize_axis(dim, rank, true)
	if derr != "" { return Tensor_Id{}, derr }
	if rank == 0 {
		return native_clone(a_id)
	}
	s_id, serr := native_sum_dim(a_id, d, keepdim)
	if serr != "" { return Tensor_Id{}, serr }
	se, _ := get_tensor(s_id)
	ss, _ := get_storage(se.storage)
	denom := f64(a.shape[d])
	for i in 0 ..< ss.numel {
		write_elem_f64(ss, i, read_elem_f64(ss, i) / denom)
	}
	return s_id, ""
}

native_argmax :: proc(a_id: Tensor_Id, dim: i64, keepdim: bool) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	rank := i64(len(a.shape))
	d, derr := normalize_axis(dim, rank, true)
	if derr != "" { return Tensor_Id{}, derr }
	if rank == 0 {
		return native_zeros([]i64{}, .I64, false, a.device)
	}
	out_shape := reduction_shape(a.shape, d, keepdim)
	defer delete(out_shape)
	out_id, aerr := native_zeros(out_shape, .I64, false, a.device)
	if aerr != "" { return Tensor_Id{}, aerr }
	out_e, _ := get_tensor(out_id)
	out_s, _ := get_storage(out_e.storage)
	sa, _ := get_storage(a.storage)

	out_n, _ := checked_numel(out_shape)
	out_coords := make([]i64, len(out_shape))
	defer delete(out_coords)
	in_coords := make([]i64, len(a.shape))
	defer delete(in_coords)

	for oi in 0 ..< out_n {
		unflatten_coords(oi, out_shape, out_coords)
		if keepdim {
			copy(in_coords, out_coords)
		} else {
			j := 0
			for k in 0 ..< len(a.shape) {
				if i64(k) != d {
					in_coords[k] = out_coords[j]
					j += 1
				}
			}
		}
		best_idx: i64 = 0
		in_coords[d] = 0
		pos0 := a.offset
		for k in 0 ..< len(in_coords) { pos0 += in_coords[k] * a.strides[k] }
		if is_integer_dtype(a.dtype) {
			best_val := read_integer_elem(sa, pos0)
			for idx in 1 ..< a.shape[d] {
				in_coords[d] = idx
				pos := a.offset
				for k in 0 ..< len(in_coords) { pos += in_coords[k] * a.strides[k] }
				v := read_integer_elem(sa, pos)
				if v > best_val {
					best_val = v
					best_idx = idx
				}
			}
		} else {
			best_val := read_elem_f64(sa, pos0)
			for idx in 1 ..< a.shape[d] {
				in_coords[d] = idx
				pos := a.offset
				for k in 0 ..< len(in_coords) { pos += in_coords[k] * a.strides[k] }
				v := read_elem_f64(sa, pos)
				if v > best_val {
					best_val = v
					best_idx = idx
				}
			}
		}
		write_elem_i64(out_s, oi, best_idx)
	}
	return out_id, ""
}


// Provider execution contract -------------------------------------------------

native_contiguous :: proc(tid: Tensor_Id) -> (Tensor_Id, string) {
	entry, ok := get_tensor(tid)
	if !ok {
		return Tensor_Id{}, strings.clone("OdinTORCH: stale or destroyed Tensor")
	}
	if is_contiguous_layout(entry.shape, entry.strides) {
		if !retain_storage(entry.storage) {
			return Tensor_Id{}, strings.clone("OdinTORCH: stale storage")
		}
		return register_tensor(entry.storage, entry.shape, entry.strides, entry.dtype, entry.device, .Native_CPU, false, false, entry.offset), ""
	}
	return native_clone(tid)
}

native_to_device :: proc(tid: Tensor_Id, target: Device) -> (Tensor_Id, string) {
	entry, ok := get_tensor(tid)
	if !ok {
		return Tensor_Id{}, strings.clone("OdinTORCH: stale or destroyed Tensor")
	}
	if derr := check_device(target); derr != "" {
		delete(derr)
		return Tensor_Id{}, strings.clone("OdinTORCH: native device transfer rejected; only CPU device 0 is available")
	}
	if target.kind != entry.device.kind || target.index != entry.device.index {
		return Tensor_Id{}, strings.clone("OdinTORCH: native provider cannot transfer between devices")
	}
	if !retain_storage(entry.storage) {
		return Tensor_Id{}, strings.clone("OdinTORCH: stale storage")
	}
	return register_tensor(entry.storage, entry.shape, entry.strides, entry.dtype, entry.device, .Native_CPU, false, true, entry.offset), ""
}

native_copy_bytes :: proc(e: ^Tensor_Entry, out: []u8) -> string {
	s, sok := get_storage(e.storage)
	if !sok {
		return strings.clone("OdinTORCH: stale storage")
	}
	if decoder_err := check_dtype(e.dtype); decoder_err != "" {
		return decoder_err
	}
	n, _ := checked_numel(e.shape)
	need := int(n) * dtype_size(e.dtype)
	if len(out) < need {
		return strings.clone("OdinTORCH: output byte buffer is too small")
	}
	if n == 0 {
		return ""
	}
	switch e.dtype {
	case .F32:
		dst := cast([^]f32)raw_data(out)
		src := cast([^]f32)raw_data(s.raw_bytes)
		for i in 0 ..< n {
			dst[i] = src[logical_to_storage_idx(i, e.shape, e.strides, e.offset)]
		}
	case .F64:
		dst := cast([^]f64)raw_data(out)
		src := cast([^]f64)raw_data(s.raw_bytes)
		for i in 0 ..< n {
			dst[i] = src[logical_to_storage_idx(i, e.shape, e.strides, e.offset)]
		}
	case .I64:
		dst := cast([^]i64)raw_data(out)
		src := cast([^]i64)raw_data(s.raw_bytes)
		for i in 0 ..< n {
			dst[i] = src[logical_to_storage_idx(i, e.shape, e.strides, e.offset)]
		}
	case .I32:
		dst := cast([^]i32)raw_data(out)
		src := cast([^]i32)raw_data(s.raw_bytes)
		for i in 0 ..< n {
			dst[i] = src[logical_to_storage_idx(i, e.shape, e.strides, e.offset)]
		}
	}
	return ""
}

native_mutate_zero :: proc(e: ^Tensor_Entry) -> string {
	s, sok := get_storage(e.storage)
	if !sok {
		return strings.clone("OdinTORCH: stale storage")
	}
	n, _ := checked_numel(e.shape)
	for i in 0 ..< n {
		idx := logical_to_storage_idx(i, e.shape, e.strides, e.offset)
		write_elem_f64(s, idx, 0.0)
	}
	return ""
}

native_execute :: proc(req: ^Exec_Request) -> (Tensor_Id, string) {
	switch req.op {
	case .Create_From_Bytes:
		if req.out_dtype != DType.F32 && req.out_dtype != DType.F64 && req.out_dtype != DType.I64 && req.out_dtype != DType.I32 {
			return Tensor_Id{}, strings.clone("OdinTORCH: invalid dtype")
		}
		n, nerr := checked_numel(req.out_shape)
		if nerr != "" { return Tensor_Id{}, nerr }
		nbytes := int(n) * dtype_size(req.out_dtype)
		if len(req.data) < nbytes {
			return Tensor_Id{}, strings.clone("OdinTORCH: creation data is shorter than the declared shape")
		}
		raw := make([]u8, nbytes)
		if nbytes > 0 {
			copy(raw, req.data[:nbytes])
		}
		sid := alloc_storage(.Native_CPU, req.out_dtype, req.out_device, n, raw)
		return register_tensor(sid, req.out_shape, req.out_strides, req.out_dtype, req.out_device, .Native_CPU, false, true, req.out_offset), ""
	case .Clone:
		return native_clone(req.inputs[0])
	case .Reshape:
		return native_reshape(req.inputs[0], req.out_shape)
	case .Transpose:
		return native_transpose(req.inputs[0], req.dim0, req.dim1)
	case .Contiguous:
		return native_contiguous(req.inputs[0])
	case .To_Dtype:
		return native_to_dtype(req.inputs[0], req.out_dtype)
	case .To_Device:
		return native_to_device(req.inputs[0], req.out_device)
	case .Slice:
		return native_slice(req.inputs[0], req.axis, req.start, req.end, req.step)
	case .Index_Select:
		return native_index_select(req.inputs[0], req.axis, req.inputs[1])
	case .Binary:
		return native_binary(req.inputs[0], req.inputs[1], req.binary_op)
	case .Scalar:
		if req.scalar_kind == .Integer {
			return native_scalar_op_i64_with_dtype(req.inputs[0], req.scalar_i64, req.binary_op, req.out_dtype)
		}
		return native_scalar_op_with_dtype(req.inputs[0], req.scalar, req.binary_op, req.is_pow, req.out_dtype)
	case .Unary:
		return native_unary(req.inputs[0], req.unary_op)
	case .Matmul:
		return native_matmul(req.inputs[0], req.inputs[1])
	case .Sum_All:
		return native_sum_all(req.inputs[0])
	case .Sum_Dim:
		return native_sum_dim(req.inputs[0], req.axis, req.keepdim)
	case .Mean_All:
		return native_mean_all(req.inputs[0])
	case .Mean_Dim:
		return native_mean_dim(req.inputs[0], req.axis, req.keepdim)
	case .Min_All:
		return native_min_all(req.inputs[0])
	case .Max_All:
		return native_max_all(req.inputs[0])
	case .Argmax:
		return native_argmax(req.inputs[0], req.axis, req.keepdim)
	}
	return Tensor_Id{}, strings.clone("OdinTORCH: unsupported native execution request")
}

native_inspect_output :: proc(tid: Tensor_Id) -> (Actual_Output_Metadata, string) {
	m := Actual_Output_Metadata{}
	e, ok := get_tensor(tid)
	if !ok {
		return m, strings.clone("OdinTORCH: native provider cannot inspect stale tensor")
	}
	s, sok := get_storage(e.storage)
	if !sok {
		return m, strings.clone("OdinTORCH: native provider cannot inspect stale storage")
	}
	if len(e.shape) > 64 || len(e.shape) != len(e.strides) {
		return m, strings.clone("OdinTORCH: native provider output metadata is malformed")
	}
	m.backend = e.backend
	m.dtype = e.dtype
	m.device = e.device
	m.rank = len(e.shape)
	m.offset = e.offset
	n, _ := checked_numel(e.shape)
	m.numel = n
	for i in 0 ..< m.rank {
		m.shape[i] = e.shape[i]
		m.strides[i] = e.strides[i]
	}
	if s.dtype != e.dtype || s.device != e.device {
		return m, strings.clone("OdinTORCH: actual provider output storage dtype/device mismatch")
	}
	expected_bytes := int(s.numel) * dtype_size(s.dtype)
	if len(s.raw_bytes) != expected_bytes {
		return m, strings.clone("OdinTORCH: actual provider output storage byte count mismatch")
	}
	if n > 0 {
		min_index := e.offset
		max_index := e.offset
		for i in 0 ..< m.rank {
			if e.shape[i] > 0 {
				span := (e.shape[i] - 1) * e.strides[i]
				if span < 0 {
					return m, strings.clone("OdinTORCH: actual provider output has unsupported negative view span")
				}
				max_index += span
			}
		}
		if min_index < 0 || max_index >= s.numel {
			return m, strings.clone("OdinTORCH: actual provider output view exceeds native storage")
		}
	}
	return m, ""
}

native_provider_ops :: proc "contextless" () -> Provider_Ops {
	return Provider_Ops{
		backend = .Native_CPU,
		storage_capabilities = native_storage_capabilities,
		kernel_capabilities = native_kernel_capabilities,
		execute = native_execute,
		copy_bytes = native_copy_bytes,
		mutate_zero = native_mutate_zero,
		inspect_output = native_inspect_output,
	}
}

@(init)
init_native_provider :: proc "contextless" () {
	_ = register_provider(native_provider_ops())
}
