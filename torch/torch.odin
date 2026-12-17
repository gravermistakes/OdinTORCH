// OdinTORCH: Odin-native tensor mathematics over LibTorch and ATen.
//
// Handles are explicit and owned. Every operation returns a new handle and
// never consumes its inputs. Release handles with destroy(&tensor).
package torch

import "core:c"
import "core:fmt"
import "core:strings"

DType :: enum i32 {
	F32 = 0,
	F64 = 1,
	I64 = 2,
	I32 = 3,
}

Device_Kind :: enum i32 {
	CPU  = 0,
	CUDA = 1,
	ROCM = 2,
}

Device :: struct {
	kind:  Device_Kind,
	index: i32,
}

// A owned handle to a LibTorch tensor. The zero value is invalid.
Tensor :: struct {
	handle: ^OT_Tensor,
}

library_version :: proc() -> string {
	version := ot_libtorch_version()
	if version == nil {
		return ""
	}
	return string(version)
}

abi_version :: proc() -> u32 {
	return ot_abi_version()
}

device_available :: proc(kind: Device_Kind) -> bool {
	return ot_device_available(i32(kind))
}

device_count :: proc(kind: Device_Kind) -> i32 {
	count := ot_device_count(i32(kind))
	if count < 0 {
		fail()
	}
	return count
}

@(private = "file")
native_error_string :: proc() -> string {
	if message := ot_last_error(); message != nil {
		return strings.clone_from_cstring(message)
	}
	return strings.clone("OdinTORCH: native operation failed without an error message")
}

@(private = "file")
fail :: proc() -> ! {
	if message := ot_last_error(); message != nil {
		panic(fmt.aprintf("OdinTORCH: %s", string(message)))
	}
	panic("OdinTORCH: native operation failed without an error message")
}

@(private = "file")
handle_of :: proc(t: Tensor) -> ^OT_Tensor {
	if t.handle == nil {
		panic("OdinTORCH: use of an uninitialized or destroyed Tensor")
	}
	return t.handle
}

@(private = "file")
wrap :: proc(handle: ^OT_Tensor) -> Tensor {
	if handle == nil {
		fail()
	}
	return Tensor{handle = handle}
}

@(private = "file")
shape_ptr :: proc(shape: []i64) -> [^]i64 {
	if len(shape) == 0 {
		return nil
	}
	return raw_data(shape)
}

@(private = "file")
checked_numel :: proc(shape: []i64) -> i64 {
	count: i64 = 1
	for dim in shape {
		if dim < 0 {
			panic("OdinTORCH: shape dimensions must be non-negative")
		}
		if dim != 0 && count > max(i64) / dim {
			panic("OdinTORCH: shape element count overflows i64")
		}
		count *= dim
	}
	return count
}

// Creation -------------------------------------------------------------------

// zeros creates a tensor filled with zeros. An empty shape creates a scalar.
zeros :: proc(shape: []i64, dtype := DType.F32, requires_grad := false, device := Device{}) -> Tensor {
	return wrap(ot_tensor_zeros(
		shape_ptr(shape),
		c.size_t(len(shape)),
		i32(dtype),
		i32(device.kind),
		device.index,
		requires_grad,
	))
}

ones :: proc(shape: []i64, dtype := DType.F32, requires_grad := false, device := Device{}) -> Tensor {
	return wrap(ot_tensor_ones(
		shape_ptr(shape),
		c.size_t(len(shape)),
		i32(dtype),
		i32(device.kind),
		device.index,
		requires_grad,
	))
}

full :: proc(shape: []i64, value: f64, dtype := DType.F32, requires_grad := false, device := Device{}) -> Tensor {
	return wrap(ot_tensor_full(
		shape_ptr(shape),
		c.size_t(len(shape)),
		value,
		i32(dtype),
		i32(device.kind),
		device.index,
		requires_grad,
	))
}

eye :: proc(n: i64, dtype := DType.F32, device := Device{}) -> Tensor {
	return wrap(ot_tensor_eye(n, i32(dtype), i32(device.kind), device.index))
}

arange :: proc(start, end: f64, step := 1.0, dtype := DType.F64, device := Device{}) -> Tensor {
	return wrap(ot_tensor_arange(start, end, step, i32(dtype), i32(device.kind), device.index))
}

// from_slice_* copies the caller's slice into LibTorch-owned storage. The
// slice must contain at least prod(shape) elements.
from_slice_f32 :: proc(data: []f32, shape: []i64, dtype := DType.F32, requires_grad := false, device := Device{}) -> Tensor {
	count := checked_numel(shape)
	if i64(len(data)) < count {
		panic("OdinTORCH: data slice is shorter than the shape requires")
	}
	ptr: [^]f32 = nil
	if count > 0 {
		ptr = raw_data(data)
	}
	return wrap(ot_tensor_from_f32(
		ptr,
		shape_ptr(shape),
		c.size_t(len(shape)),
		i32(dtype),
		i32(device.kind),
		device.index,
		requires_grad,
	))
}

from_slice_f64 :: proc(data: []f64, shape: []i64, dtype := DType.F64, requires_grad := false, device := Device{}) -> Tensor {
	count := checked_numel(shape)
	if i64(len(data)) < count {
		panic("OdinTORCH: data slice is shorter than the shape requires")
	}
	ptr: [^]f64 = nil
	if count > 0 {
		ptr = raw_data(data)
	}
	return wrap(ot_tensor_from_f64(
		ptr,
		shape_ptr(shape),
		c.size_t(len(shape)),
		i32(dtype),
		i32(device.kind),
		device.index,
		requires_grad,
	))
}

from_slice_i64 :: proc(data: []i64, shape: []i64, dtype := DType.I64, requires_grad := false, device := Device{}) -> Tensor {
	count := checked_numel(shape)
	if i64(len(data)) < count {
		panic("OdinTORCH: data slice is shorter than the shape requires")
	}
	ptr: [^]i64 = nil
	if count > 0 {
		ptr = raw_data(data)
	}
	return wrap(ot_tensor_from_i64(
		ptr,
		shape_ptr(shape),
		c.size_t(len(shape)),
		i32(dtype),
		i32(device.kind),
		device.index,
		requires_grad,
	))
}

from_slice_i32 :: proc(data: []i32, shape: []i64, dtype := DType.I32, requires_grad := false, device := Device{}) -> Tensor {
	count := checked_numel(shape)
	if i64(len(data)) < count {
		panic("OdinTORCH: data slice is shorter than the shape requires")
	}
	ptr: [^]i32 = nil
	if count > 0 {
		ptr = raw_data(data)
	}
	return wrap(ot_tensor_from_i32(
		ptr,
		shape_ptr(shape),
		c.size_t(len(shape)),
		i32(dtype),
		i32(device.kind),
		device.index,
		requires_grad,
	))
}

// Metadata -------------------------------------------------------------------

rank :: proc(t: Tensor) -> i32 {
	value := ot_tensor_rank(handle_of(t))
	if value < 0 {
		fail()
	}
	return value
}

numel :: proc(t: Tensor) -> i64 {
	value := ot_tensor_numel(handle_of(t))
	if value < 0 {
		fail()
	}
	return value
}

shape :: proc(t: Tensor) -> []i64 {
	handle := handle_of(t)
	count := int(rank(t))
	result := make([]i64, count)
	for i in 0 ..< count {
		dim := ot_tensor_dim(handle, c.size_t(i))
		if dim < 0 {
			fail()
		}
		result[i] = dim
	}
	return result
}

dtype :: proc(t: Tensor) -> DType {
	value := ot_tensor_dtype(handle_of(t))
	if value < 0 {
		fail()
	}
	return DType(value)
}

device :: proc(t: Tensor) -> Device {
	handle := handle_of(t)
	kind := ot_tensor_device_kind(handle)
	if kind < 0 {
		fail()
	}
	index := ot_tensor_device_index(handle)
	if index < 0 {
		fail()
	}
	return Device{kind = Device_Kind(kind), index = index}
}

requires_grad :: proc(t: Tensor) -> bool {
	value := ot_tensor_requires_grad(handle_of(t))
	if value < 0 {
		fail()
	}
	return value != 0
}

is_leaf :: proc(t: Tensor) -> bool {
	value := ot_tensor_is_leaf(handle_of(t))
	if value < 0 {
		fail()
	}
	return value != 0
}

is_contiguous :: proc(t: Tensor) -> bool {
	value := ot_tensor_is_contiguous(handle_of(t))
	if value < 0 {
		fail()
	}
	return value != 0
}

// Data access ----------------------------------------------------------------

// item_f64 requires a tensor with exactly one element.
item_f64 :: proc(t: Tensor) -> f64 {
	out: f64
	if !ot_tensor_item_f64(handle_of(t), &out) {
		fail()
	}
	return out
}

// item_i64 converts floating-point scalars by truncation.
item_i64 :: proc(t: Tensor) -> i64 {
	out: i64
	if !ot_tensor_item_i64(handle_of(t), &out) {
		fail()
	}
	return out
}

// to_*_slice returns a new slice owned by the caller. These are explicit copies.
to_f32_slice :: proc(t: Tensor) -> []f32 {
	if dtype(t) != .F32 {
		panic("OdinTORCH: to_f32_slice requires an F32 tensor")
	}
	count := int(numel(t))
	result := make([]f32, count)
	if count == 0 {
		return result
	}
	if !ot_tensor_copy_data(handle_of(t), rawptr(raw_data(result)), c.size_t(count * size_of(f32))) {
		fail()
	}
	return result
}

to_f64_slice :: proc(t: Tensor) -> []f64 {
	if dtype(t) != .F64 {
		panic("OdinTORCH: to_f64_slice requires an F64 tensor")
	}
	count := int(numel(t))
	result := make([]f64, count)
	if count == 0 {
		return result
	}
	if !ot_tensor_copy_data(handle_of(t), rawptr(raw_data(result)), c.size_t(count * size_of(f64))) {
		fail()
	}
	return result
}

to_i64_slice :: proc(t: Tensor) -> []i64 {
	if dtype(t) != .I64 {
		panic("OdinTORCH: to_i64_slice requires an I64 tensor")
	}
	count := int(numel(t))
	result := make([]i64, count)
	if count == 0 {
		return result
	}
	if !ot_tensor_copy_data(handle_of(t), rawptr(raw_data(result)), c.size_t(count * size_of(i64))) {
		fail()
	}
	return result
}

to_i32_slice :: proc(t: Tensor) -> []i32 {
	if dtype(t) != .I32 {
		panic("OdinTORCH: to_i32_slice requires an I32 tensor")
	}
	count := int(numel(t))
	result := make([]i32, count)
	if count == 0 {
		return result
	}
	if !ot_tensor_copy_data(handle_of(t), rawptr(raw_data(result)), c.size_t(count * size_of(i32))) {
		fail()
	}
	return result
}

// Shape, layout and device operations ----------------------------------------

clone :: proc(t: Tensor) -> Tensor {
	return wrap(ot_tensor_clone(handle_of(t)))
}

detach :: proc(t: Tensor) -> Tensor {
	return wrap(ot_tensor_detach(handle_of(t)))
}

// reshape accepts one -1 dimension to infer its size.
reshape :: proc(t: Tensor, new_shape: []i64) -> Tensor {
	return wrap(ot_tensor_reshape(handle_of(t), shape_ptr(new_shape), c.size_t(len(new_shape))))
}

transpose :: proc(t: Tensor, dim0, dim1: i64) -> Tensor {
	return wrap(ot_tensor_transpose(handle_of(t), dim0, dim1))
}

contiguous :: proc(t: Tensor) -> Tensor {
	return wrap(ot_tensor_contiguous(handle_of(t)))
}

to_dtype :: proc(t: Tensor, target: DType) -> Tensor {
	return wrap(ot_tensor_to_dtype(handle_of(t), i32(target)))
}

to_device :: proc(t: Tensor, target := Device{}) -> Tensor {
	return wrap(ot_tensor_to_device(handle_of(t), i32(target.kind), target.index))
}

slice :: proc(t: Tensor, dim, start, end: i64, step: i64 = 1) -> Tensor {
	return wrap(ot_tensor_slice(handle_of(t), dim, start, end, step))
}

index_select :: proc(t: Tensor, dim: i64, index: Tensor) -> Tensor {
	return wrap(ot_tensor_index_select(handle_of(t), dim, handle_of(index)))
}

// Mathematics ----------------------------------------------------------------

add :: proc(a, b: Tensor) -> Tensor {
	return wrap(ot_tensor_add(handle_of(a), handle_of(b)))
}

sub :: proc(a, b: Tensor) -> Tensor {
	return wrap(ot_tensor_sub(handle_of(a), handle_of(b)))
}

mul :: proc(a, b: Tensor) -> Tensor {
	return wrap(ot_tensor_mul(handle_of(a), handle_of(b)))
}

div :: proc(a, b: Tensor) -> Tensor {
	return wrap(ot_tensor_div(handle_of(a), handle_of(b)))
}

matmul :: proc(a, b: Tensor) -> Tensor {
	return wrap(ot_tensor_matmul(handle_of(a), handle_of(b)))
}

add_scalar :: proc(a: Tensor, value: f64) -> Tensor {
	return wrap(ot_tensor_add_scalar(handle_of(a), value))
}

sub_scalar :: proc(a: Tensor, value: f64) -> Tensor {
	return wrap(ot_tensor_sub_scalar(handle_of(a), value))
}

mul_scalar :: proc(a: Tensor, value: f64) -> Tensor {
	return wrap(ot_tensor_mul_scalar(handle_of(a), value))
}

div_scalar :: proc(a: Tensor, value: f64) -> Tensor {
	return wrap(ot_tensor_div_scalar(handle_of(a), value))
}

pow_scalar :: proc(a: Tensor, exponent: f64) -> Tensor {
	return wrap(ot_tensor_pow_scalar(handle_of(a), exponent))
}

neg :: proc(a: Tensor) -> Tensor {
	return wrap(ot_tensor_neg(handle_of(a)))
}

abs :: proc(a: Tensor) -> Tensor {
	return wrap(ot_tensor_abs(handle_of(a)))
}

exp :: proc(a: Tensor) -> Tensor {
	return wrap(ot_tensor_exp(handle_of(a)))
}

log :: proc(a: Tensor) -> Tensor {
	return wrap(ot_tensor_log(handle_of(a)))
}

sqrt :: proc(a: Tensor) -> Tensor {
	return wrap(ot_tensor_sqrt(handle_of(a)))
}

sin :: proc(a: Tensor) -> Tensor {
	return wrap(ot_tensor_sin(handle_of(a)))
}

cos :: proc(a: Tensor) -> Tensor {
	return wrap(ot_tensor_cos(handle_of(a)))
}

sum_all :: proc(a: Tensor) -> Tensor {
	return wrap(ot_tensor_sum_all(handle_of(a)))
}

sum_dim :: proc(a: Tensor, dim: i64, keepdim := false) -> Tensor {
	return wrap(ot_tensor_sum_dim(handle_of(a), dim, keepdim))
}

mean_all :: proc(a: Tensor) -> Tensor {
	return wrap(ot_tensor_mean_all(handle_of(a)))
}

mean_dim :: proc(a: Tensor, dim: i64, keepdim := false) -> Tensor {
	return wrap(ot_tensor_mean_dim(handle_of(a), dim, keepdim))
}

min_all :: proc(a: Tensor) -> Tensor {
	return wrap(ot_tensor_min_all(handle_of(a)))
}

max_all :: proc(a: Tensor) -> Tensor {
	return wrap(ot_tensor_max_all(handle_of(a)))
}

argmax :: proc(a: Tensor, dim: i64, keepdim := false) -> Tensor {
	return wrap(ot_tensor_argmax(handle_of(a), dim, keepdim))
}

// Autograd -------------------------------------------------------------------

No_Grad_Guard :: struct {
	previous: bool,
}

grad_enabled :: proc() -> bool {
	return ot_grad_enabled()
}

set_grad_enabled :: proc(enabled: bool) -> bool {
	return ot_set_grad_enabled(enabled)
}

// begin_no_grad disables gradient tracking and returns a guard for end_no_grad.
begin_no_grad :: proc() -> No_Grad_Guard {
	return No_Grad_Guard{previous = ot_set_grad_enabled(false)}
}

end_no_grad :: proc(guard: No_Grad_Guard) {
	_ = ot_set_grad_enabled(guard.previous)
}

// set_requires_grad changes a leaf tensor in place.
set_requires_grad :: proc(t: Tensor, value: bool) {
	if !ot_tensor_set_requires_grad(handle_of(t), value) {
		fail()
	}
}

// retain_grad enables .grad() accumulation on a non-leaf tensor.
retain_grad :: proc(t: Tensor) {
	if !ot_tensor_retain_grad(handle_of(t)) {
		fail()
	}
}

// backward requires a scalar tensor unless a gradient is supplied.
backward :: proc(t: Tensor) {
	if !ot_tensor_backward(handle_of(t), nil) {
		fail()
	}
}

// backward_with_grad supplies the vector for a vector-Jacobian product.
backward_with_grad :: proc(t, gradient: Tensor) {
	if !ot_tensor_backward(handle_of(t), handle_of(gradient)) {
		fail()
	}
}

// backward_ex runs backward with explicit retain_graph and create_graph flags.
backward_ex :: proc(t: Tensor, gradient := Tensor{}, retain_graph := false, create_graph := false) {
	grad_handle: ^OT_Tensor = nil
	if gradient.handle != nil {
		grad_handle = gradient.handle
	}
	if !ot_tensor_backward_ex(handle_of(t), grad_handle, retain_graph, create_graph) {
		fail()
	}
}

// zero_grad zeroes an existing leaf gradient in place. It is a no-op when no
// gradient exists yet. It does not free the gradient buffer.
zero_grad :: proc(t: Tensor) {
	if !ot_tensor_zero_grad(handle_of(t)) {
		fail()
	}
}

// has_grad reports whether a leaf tensor has an accumulated gradient.
has_grad :: proc(t: Tensor) -> bool {
	value := ot_tensor_has_grad(handle_of(t))
	if value < 0 {
		fail()
	}
	return value != 0
}

// grad returns a handle to the leaf gradient. The bool is false when no
// gradient has been accumulated. Destroy the returned handle when done.
grad :: proc(t: Tensor) -> (Tensor, bool) {
	handle := ot_tensor_grad(handle_of(t))
	if handle == nil {
		if ot_last_error() != nil {
			fail()
		}
		return Tensor{}, false
	}
	return Tensor{handle = handle}, true
}

// Destruction ----------------------------------------------------------------

// destroy releases the native tensor. It is safe to call more than once.
destroy :: proc(t: ^Tensor) {
	if t == nil || t.handle == nil {
		return
	}
	ot_tensor_free(t.handle)
	t.handle = nil
}

// Recoverable API ------------------------------------------------------------
//
// Each try_* procedure returns an empty string on success, or a heap-allocated
// error message (free with delete(err)) on failure instead of panicking.

@(private = "file")
try_wrap :: proc(handle: ^OT_Tensor) -> (Tensor, string) {
	if handle == nil {
		return Tensor{}, native_error_string()
	}
	return Tensor{handle = handle}, ""
}

@(private = "file")
try_handle_of :: proc(t: Tensor) -> (^OT_Tensor, string) {
	if t.handle == nil {
		return nil, strings.clone("OdinTORCH: use of an uninitialized or destroyed Tensor")
	}
	return t.handle, ""
}

try_zeros :: proc(shape: []i64, dtype := DType.F32, requires_grad := false, device := Device{}) -> (Tensor, string) {
	return try_wrap(ot_tensor_zeros(
		shape_ptr(shape),
		c.size_t(len(shape)),
		i32(dtype),
		i32(device.kind),
		device.index,
		requires_grad,
	))
}

try_from_slice_f64 :: proc(data: []f64, shape: []i64, dtype := DType.F64, requires_grad := false, device := Device{}) -> (Tensor, string) {
	count: i64 = 1
	for dim in shape {
		if dim < 0 {
			return Tensor{}, strings.clone("OdinTORCH: shape dimensions must be non-negative")
		}
		if dim != 0 && count > max(i64) / dim {
			return Tensor{}, strings.clone("OdinTORCH: shape element count overflows i64")
		}
		count *= dim
	}
	if i64(len(data)) < count {
		return Tensor{}, strings.clone("OdinTORCH: data slice is shorter than the shape requires")
	}
	ptr: [^]f64 = nil
	if count > 0 {
		ptr = raw_data(data)
	}
	return try_wrap(ot_tensor_from_f64(
		ptr,
		shape_ptr(shape),
		c.size_t(len(shape)),
		i32(dtype),
		i32(device.kind),
		device.index,
		requires_grad,
	))
}

try_reshape :: proc(t: Tensor, new_shape: []i64) -> (Tensor, string) {
	h, err := try_handle_of(t)
	if err != "" {
		return Tensor{}, err
	}
	return try_wrap(ot_tensor_reshape(h, shape_ptr(new_shape), c.size_t(len(new_shape))))
}

try_slice :: proc(t: Tensor, dim, start, end: i64, step: i64 = 1) -> (Tensor, string) {
	h, err := try_handle_of(t)
	if err != "" {
		return Tensor{}, err
	}
	return try_wrap(ot_tensor_slice(h, dim, start, end, step))
}

try_to_device :: proc(t: Tensor, target := Device{}) -> (Tensor, string) {
	h, err := try_handle_of(t)
	if err != "" {
		return Tensor{}, err
	}
	return try_wrap(ot_tensor_to_device(h, i32(target.kind), target.index))
}

try_matmul :: proc(a, b: Tensor) -> (Tensor, string) {
	ha, err_a := try_handle_of(a)
	if err_a != "" {
		return Tensor{}, err_a
	}
	hb, err_b := try_handle_of(b)
	if err_b != "" {
		return Tensor{}, err_b
	}
	return try_wrap(ot_tensor_matmul(ha, hb))
}

try_backward_ex :: proc(t: Tensor, gradient := Tensor{}, retain_graph := false, create_graph := false) -> string {
	h, err := try_handle_of(t)
	if err != "" {
		return err
	}
	grad_handle: ^OT_Tensor = nil
	if gradient.handle != nil {
		grad_handle = gradient.handle
	}
	if !ot_tensor_backward_ex(h, grad_handle, retain_graph, create_graph) {
		return native_error_string()
	}
	return ""
}

try_to_f64_slice :: proc(t: Tensor) -> ([]f64, string) {
	h, err := try_handle_of(t)
	if err != "" {
		return nil, err
	}
	dt := ot_tensor_dtype(h)
	if dt < 0 {
		return nil, native_error_string()
	}
	if DType(dt) != .F64 {
		return nil, strings.clone("OdinTORCH: try_to_f64_slice requires an F64 tensor")
	}
	n := ot_tensor_numel(h)
	if n < 0 {
		return nil, native_error_string()
	}
	count := int(n)
	result := make([]f64, count)
	if count == 0 {
		return result, ""
	}
	if !ot_tensor_copy_data(h, rawptr(raw_data(result)), c.size_t(count * size_of(f64))) {
		delete(result)
		return nil, native_error_string()
	}
	return result, ""
}
