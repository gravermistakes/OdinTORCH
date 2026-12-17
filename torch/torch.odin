// OdinTORCH: Odin-native tensor mathematics over LibTorch and ATen.
//
// Handles are explicit and owned. Tensor results own new handles. Inputs are borrowed.
// Release each owned handle once with destroy(&tensor).
package torch

import "core:c"
import "core:fmt"
import "core:strings"
import "odintorch:core"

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

Provider :: enum {
	LibTorch,
	Native_CPU,
}

@(private = "file")
g_provider := Provider.LibTorch

set_provider :: proc(p: Provider) -> Provider {
	prev := g_provider
	g_provider = p
	return prev
}

current_provider :: proc() -> Provider {
	return g_provider
}

provider_of :: proc(t: Tensor) -> Provider {
	e := require_entry(t)
	return .Native_CPU if e.backend == .Native_CPU else .LibTorch
}

from_native_id :: proc(id: core.Tensor_Id) -> Tensor {
	return Tensor{id = id, handle = nil}
}

// The zero value is invalid. Handles are generation-checked via odintorch:core:
// destroying one alias invalidates stale copies safely. Use retain(t) to share
// an owned handle or clone(t) for independent storage.
Tensor :: struct {
	id:     core.Tensor_Id,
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
owned_error :: proc(message: string) -> string {
	// Returning an empty string would signal success to try_* callers.
	result, err := strings.clone(message, context.allocator)
	if err != nil || result == "" {
		panic("OdinTORCH: failed to allocate an error message")
	}
	return result
}

// Borrowed until the next bridge operation on this thread.
@(private = "file")
native_error_string :: proc() -> string {
	if message := ot_last_error(); message != nil {
		return string(message)
	}
	return "OdinTORCH: native operation failed without an error message"
}

@(private = "file")
fail :: proc() -> ! {
	if message := ot_last_error(); message != nil {
		panic(fmt.aprintf("OdinTORCH: %s", string(message)))
	}
	panic("OdinTORCH: native operation failed without an error message")
}

@(private = "file")
release_ot_tensor :: proc(h: rawptr) {
	if h != nil {
		ot_tensor_free(cast(^OT_Tensor)h)
	}
}

@(private = "file")
register_handle :: proc(handle: ^OT_Tensor) -> Tensor {
	r := int(ot_tensor_rank(handle))
	dims := make([]i64, max(r, 0), context.temp_allocator)
	for i in 0 ..< r {
		dims[i] = ot_tensor_dim(handle, c.size_t(i))
	}
	strides := core.compute_c_strides(dims)
	defer delete(strides)
	n := ot_tensor_numel(handle)
	dt := core.DType(ot_tensor_dtype(handle))
	dk := core.Device_Kind(ot_tensor_device_kind(handle))
	di := ot_tensor_device_index(handle)
	rg := ot_tensor_requires_grad(handle) != 0
	leaf := ot_tensor_is_leaf(handle) != 0
	sid := core.alloc_storage(
		.LibTorch,
		dt,
		core.Device{kind = dk, index = di},
		n,
		nil,
		rawptr(handle),
		release_ot_tensor,
	)
	tid := core.register_tensor(sid, dims, strides, dt, core.Device{kind = dk, index = di}, .LibTorch, rg, leaf)
	return Tensor{id = tid, handle = handle}
}

@(private = "file")
require_entry :: proc(t: Tensor) -> ^core.Tensor_Entry {
	entry, ok := core.get_tensor(t.id)
	if !ok {
		panic("OdinTORCH: use of an uninitialized, stale, or destroyed Tensor")
	}
	return entry
}

@(private = "file")
is_native :: proc(t: Tensor) -> bool {
	entry, ok := core.get_tensor(t.id)
	return ok && entry.backend == .Native_CPU
}

@(private = "file")
wrap_native :: proc(tid: core.Tensor_Id, err: string) -> Tensor {
	if err != "" {
		msg := err
		panic(fmt.aprintf("OdinTORCH: %s", msg))
	}
	return Tensor{id = tid, handle = nil}
}

@(private = "file")
handle_of :: proc(t: Tensor) -> ^OT_Tensor {
	if _, ok := core.get_tensor(t.id); !ok {
		panic("OdinTORCH: use of an uninitialized, stale, or destroyed Tensor")
	}
	if t.handle == nil {
		panic("OdinTORCH: native Odin tensor has no LibTorch handle")
	}
	return t.handle
}

@(private = "file")
wrap :: proc(handle: ^OT_Tensor) -> Tensor {
	if handle == nil {
		fail()
	}
	return register_handle(handle)
}

@(private = "file")
shape_ptr :: proc(shape: []i64) -> [^]i64 {
	if len(shape) == 0 {
		return nil
	}
	return raw_data(shape)
}

@(private = "file")
slice_input :: proc(data: []$T, shape: []i64) -> ([^]T, string) {
	// Both results are borrowed. Only try_* callers need an owned error.
	count: i64 = 1
	for dim in shape {
		if dim < 0 {
			return nil, "OdinTORCH: shape dimensions must be non-negative"
		}
		if dim != 0 && count > max(i64) / dim {
			return nil, "OdinTORCH: shape element count overflows i64"
		}
		count *= dim
	}
	if i64(len(data)) < count {
		return nil, "OdinTORCH: data slice is shorter than the shape requires"
	}
	if count == 0 {
		return nil, ""
	}
	return raw_data(data), ""
}

@(private = "file")
checked_input :: proc(data: []$T, shape: []i64) -> [^]T {
	ptr, err := slice_input(data, shape)
	if err != "" {
		panic(err)
	}
	return ptr
}

// Creation -------------------------------------------------------------------

// zeros creates a tensor filled with zeros. An empty shape creates a scalar.
zeros :: proc(shape: []i64, dtype := DType.F32, requires_grad := false, device := Device{}) -> Tensor {
	if g_provider == .Native_CPU {
		return wrap_native(core.native_zeros(shape, core.DType(dtype), requires_grad, core.Device{kind = core.Device_Kind(device.kind), index = device.index}))
	}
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
	if g_provider == .Native_CPU {
		return wrap_native(core.native_ones(shape, core.DType(dtype), requires_grad, core.Device{kind = core.Device_Kind(device.kind), index = device.index}))
	}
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
	if g_provider == .Native_CPU {
		return wrap_native(core.native_full(shape, value, core.DType(dtype), requires_grad, core.Device{kind = core.Device_Kind(device.kind), index = device.index}))
	}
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
	if g_provider == .Native_CPU {
		return wrap_native(core.native_from_f32(data, shape, core.DType(dtype), requires_grad, core.Device{kind = core.Device_Kind(device.kind), index = device.index}))
	}
	return wrap(ot_tensor_from_f32(
		checked_input(data, shape),
		shape_ptr(shape),
		c.size_t(len(shape)),
		i32(dtype),
		i32(device.kind),
		device.index,
		requires_grad,
	))
}

from_slice_f64 :: proc(data: []f64, shape: []i64, dtype := DType.F64, requires_grad := false, device := Device{}) -> Tensor {
	if g_provider == .Native_CPU {
		return wrap_native(core.native_from_f64(data, shape, core.DType(dtype), requires_grad, core.Device{kind = core.Device_Kind(device.kind), index = device.index}))
	}
	return wrap(ot_tensor_from_f64(
		checked_input(data, shape),
		shape_ptr(shape),
		c.size_t(len(shape)),
		i32(dtype),
		i32(device.kind),
		device.index,
		requires_grad,
	))
}

from_slice_i64 :: proc(data: []i64, shape: []i64, dtype := DType.I64, requires_grad := false, device := Device{}) -> Tensor {
	return wrap(ot_tensor_from_i64(
		checked_input(data, shape),
		shape_ptr(shape),
		c.size_t(len(shape)),
		i32(dtype),
		i32(device.kind),
		device.index,
		requires_grad,
	))
}

from_slice_i32 :: proc(data: []i32, shape: []i64, dtype := DType.I32, requires_grad := false, device := Device{}) -> Tensor {
	return wrap(ot_tensor_from_i32(
		checked_input(data, shape),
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
	if is_native(t) {
		return i32(len(require_entry(t).shape))
	}
	value := ot_tensor_rank(handle_of(t))
	if value < 0 {
		fail()
	}
	return value
}

numel :: proc(t: Tensor) -> i64 {
	if is_native(t) {
		n, _ := core.checked_numel(require_entry(t).shape)
		return n
	}
	value := ot_tensor_numel(handle_of(t))
	if value < 0 {
		fail()
	}
	return value
}

// Delete the returned dimensions with the same allocator used by this call.
shape :: proc(t: Tensor) -> []i64 {
	if is_native(t) {
		e := require_entry(t)
		res := make([]i64, len(e.shape), context.allocator)
		copy(res, e.shape)
		return res
	}
	handle := handle_of(t)
	count := int(rank(t))
	result, err := make([]i64, count, context.allocator)
	if err != nil || len(result) != count {
		panic("OdinTORCH: failed to allocate tensor dimensions")
	}
	for i in 0 ..< count {
		dim := ot_tensor_dim(handle, c.size_t(i))
		if dim < 0 {
			delete(result)
			fail()
		}
		result[i] = dim
	}
	return result
}

dtype :: proc(t: Tensor) -> DType {
	if is_native(t) {
		return DType(require_entry(t).dtype)
	}
	value := ot_tensor_dtype(handle_of(t))
	if value < 0 {
		fail()
	}
	return DType(value)
}

device :: proc(t: Tensor) -> Device {
	if is_native(t) {
		d := require_entry(t).device
		return Device{kind = Device_Kind(d.kind), index = d.index}
	}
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
	if is_native(t) {
		return require_entry(t).requires_grad
	}
	value := ot_tensor_requires_grad(handle_of(t))
	if value < 0 {
		fail()
	}
	return value != 0
}

is_leaf :: proc(t: Tensor) -> bool {
	if is_native(t) {
		return require_entry(t).is_leaf
	}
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
	if is_native(t) {
		v, err := core.native_item_f64(t.id)
		if err != "" {
			panic(err)
		}
		return v
	}
	out: f64
	if !ot_tensor_item_f64(handle_of(t), &out) {
		fail()
	}
	return out
}

// item_i64 truncates toward zero and rejects nonfinite or out-of-range values.
item_i64 :: proc(t: Tensor) -> i64 {
	out: i64
	if !ot_tensor_item_i64(handle_of(t), &out) {
		fail()
	}
	return out
}

// The caller checks the dtype before requesting a copy. On failure this
// helper releases any allocation and returns a borrowed diagnostic.
@(private = "file")
copy_data :: proc($T: typeid, handle: ^OT_Tensor, count: i64) -> ([]T, string) {
	if count > i64(max(int) / size_of(T)) {
		return nil, "OdinTORCH: tensor byte size overflows int"
	}
	result, err := make([]T, int(count), context.allocator)
	if err != nil || len(result) != int(count) {
		return nil, "OdinTORCH: failed to allocate tensor data"
	}
	if count > 0 && !ot_tensor_copy_data(handle, raw_data(result), c.size_t(len(result) * size_of(T))) {
		delete(result)
		return nil, native_error_string()
	}
	return result, ""
}

// The caller owns each typed copy and must delete it with the same allocator.
to_f32_slice :: proc(t: Tensor) -> []f32 {
	if dtype(t) != .F32 {
		panic("OdinTORCH: to_f32_slice requires an F32 tensor")
	}
	if is_native(t) {
		res, err := core.native_to_f32_slice(t.id)
		if err != "" {
			panic(err)
		}
		return res
	}
	result, err := copy_data(f32, t.handle, numel(t))
	if err != "" {
		panic(err)
	}
	return result
}

to_f64_slice :: proc(t: Tensor) -> []f64 {
	if dtype(t) != .F64 {
		panic("OdinTORCH: to_f64_slice requires an F64 tensor")
	}
	if is_native(t) {
		res, err := core.native_to_f64_slice(t.id)
		if err != "" {
			panic(err)
		}
		return res
	}
	result, err := copy_data(f64, t.handle, numel(t))
	if err != "" {
		panic(err)
	}
	return result
}

to_i64_slice :: proc(t: Tensor) -> []i64 {
	if dtype(t) != .I64 {
		panic("OdinTORCH: to_i64_slice requires an I64 tensor")
	}
	result, err := copy_data(i64, t.handle, numel(t))
	if err != "" {
		panic(err)
	}
	return result
}

to_i32_slice :: proc(t: Tensor) -> []i32 {
	if dtype(t) != .I32 {
		panic("OdinTORCH: to_i32_slice requires an I32 tensor")
	}
	result, err := copy_data(i32, t.handle, numel(t))
	if err != "" {
		panic(err)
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
	if is_native(a) && is_native(b) {
		return wrap_native(core.op_binary(a.id, b.id, .Add))
	}
	return wrap(ot_tensor_add(handle_of(a), handle_of(b)))
}

sub :: proc(a, b: Tensor) -> Tensor {
	if is_native(a) && is_native(b) {
		return wrap_native(core.op_binary(a.id, b.id, .Sub))
	}
	return wrap(ot_tensor_sub(handle_of(a), handle_of(b)))
}

mul :: proc(a, b: Tensor) -> Tensor {
	if is_native(a) && is_native(b) {
		return wrap_native(core.op_binary(a.id, b.id, .Mul))
	}
	return wrap(ot_tensor_mul(handle_of(a), handle_of(b)))
}

div :: proc(a, b: Tensor) -> Tensor {
	if is_native(a) && is_native(b) {
		return wrap_native(core.op_binary(a.id, b.id, .Div))
	}
	return wrap(ot_tensor_div(handle_of(a), handle_of(b)))
}

matmul :: proc(a, b: Tensor) -> Tensor {
	if is_native(a) && is_native(b) {
		return wrap_native(core.op_matmul(a.id, b.id))
	}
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
	if is_native(a) {
		return wrap_native(core.op_sum_all(a.id))
	}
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
	if g_provider == .Native_CPU {
		return core.grad_enabled()
	}
	return ot_grad_enabled()
}

set_grad_enabled :: proc(enabled: bool) -> bool {
	prev_core := core.set_grad_enabled(enabled)
	prev_ot := ot_set_grad_enabled(enabled)
	return prev_core if g_provider == .Native_CPU else prev_ot
}

// begin_no_grad disables gradient tracking and returns a guard for end_no_grad.
begin_no_grad :: proc() -> No_Grad_Guard {
	return No_Grad_Guard{previous = set_grad_enabled(false)}
}

end_no_grad :: proc(guard: No_Grad_Guard) {
	_ = set_grad_enabled(guard.previous)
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
	if is_native(t) {
		if err := core.op_backward_ex(t.id); err != "" {
			panic(err)
		}
		return
	}
	if !ot_tensor_backward(handle_of(t), nil) {
		fail()
	}
}

// The gradient for a vector-Jacobian product must match the output shape.
backward_with_grad :: proc(t, gradient: Tensor) {
	if !ot_tensor_backward(handle_of(t), handle_of(gradient)) {
		fail()
	}
}

// backward_ex runs backward with explicit retain_graph and create_graph flags.
// An explicit gradient (even if destroyed) is distinguished from an omitted one.
backward_ex :: proc(t: Tensor, gradient: Maybe(Tensor) = nil, retain_graph := false, create_graph := false) {
	grad_handle: ^OT_Tensor = nil
	if g, has_grad := gradient.?; has_grad {
		grad_handle = handle_of(g)
	}
	if !ot_tensor_backward_ex(handle_of(t), grad_handle, retain_graph, create_graph) {
		fail()
	}
}

// zero_grad zeroes an existing gradient in place. It is a no-op when no
// gradient exists yet. It does not free the gradient buffer.
zero_grad :: proc(t: Tensor) {
	if !ot_tensor_zero_grad(handle_of(t)) {
		fail()
	}
}

// clear_grad drops the accumulated gradient, breaking create_graph reference
// cycles. Previously returned gradient handles remain owned by the caller.
clear_grad :: proc(t: Tensor) {
	if !ot_tensor_clear_grad(handle_of(t)) {
		fail()
	}
}

// has_grad reports whether a leaf or retained non-leaf has an accumulated gradient.
has_grad :: proc(t: Tensor) -> bool {
	value := ot_tensor_has_grad(handle_of(t))
	if value < 0 {
		fail()
	}
	return value != 0
}

// grad returns an owned handle to the accumulated gradient. The bool is false when no
// gradient has been accumulated. Destroy the returned handle when done.
grad :: proc(t: Tensor) -> (Tensor, bool) {
	if is_native(t) {
		gid, ok, err := core.op_grad(t.id)
		if err != "" {
			panic(err)
		}
		if !ok {
			return Tensor{}, false
		}
		return Tensor{id = gid, handle = nil}, true
	}
	handle := ot_tensor_grad(handle_of(t))
	if handle == nil {
		if ot_last_error() != nil {
			fail()
		}
		return Tensor{}, false
	}
	return register_handle(handle), true
}

// Destruction and retention --------------------------------------------------

// retain increments the generation-checked reference count for explicit sharing.
retain :: proc(t: Tensor) -> Tensor {
	_ = handle_of(t)
	new_id, ok := core.retain_tensor(t.id)
	if !ok {
		panic("OdinTORCH: cannot retain a stale or destroyed Tensor")
	}
	return Tensor{id = new_id, handle = t.handle}
}

// destroy releases one ownership reference to the tensor. Repeated calls on the
// same variable are safe, and stale aliases are invalidated via generation checks.
destroy :: proc(t: ^Tensor) {
	if t == nil || t.id.generation == 0 {
		return
	}
	core.release_tensor(&t.id)
	t.handle = nil
}

// Recoverable API ------------------------------------------------------------
//
// Each try_* procedure returns an empty string on success, or an error string
// owned by the caller (delete with the same context.allocator).

@(private = "file")
try_wrap :: proc(handle: ^OT_Tensor) -> (Tensor, string) {
	if handle == nil {
		return Tensor{}, owned_error(native_error_string())
	}
	return register_handle(handle), ""
}

@(private = "file")
try_handle_of :: proc(t: Tensor) -> (^OT_Tensor, string) {
	if _, ok := core.get_tensor(t.id); !ok {
		return nil, owned_error("OdinTORCH: use of an uninitialized, stale, or destroyed Tensor")
	}
	if t.handle == nil {
		return nil, owned_error("OdinTORCH: native Odin tensor has no LibTorch handle")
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
	ptr, err := slice_input(data, shape)
	if err != "" {
		return Tensor{}, owned_error(err)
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

try_backward_ex :: proc(t: Tensor, gradient: Maybe(Tensor) = nil, retain_graph := false, create_graph := false) -> string {
	h, err := try_handle_of(t)
	if err != "" {
		return err
	}
	grad_handle: ^OT_Tensor = nil
	if g, has_grad := gradient.?; has_grad {
		gh, g_err := try_handle_of(g)
		if g_err != "" {
			return g_err
		}
		grad_handle = gh
	}
	if !ot_tensor_backward_ex(h, grad_handle, retain_graph, create_graph) {
		return owned_error(native_error_string())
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
		return nil, owned_error(native_error_string())
	}
	if DType(dt) != .F64 {
		return nil, owned_error("OdinTORCH: try_to_f64_slice requires an F64 tensor")
	}
	n := ot_tensor_numel(h)
	if n < 0 {
		return nil, owned_error(native_error_string())
	}
	result, copy_err := copy_data(f64, h, n)
	if copy_err != "" {
		return nil, owned_error(copy_err)
	}
	return result, ""
}
