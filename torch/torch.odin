// OdinTORCH public tensor API.
//
// Odin owns tensor identity, semantics, providers and differentiation. The
// LibTorch and native CPU providers implement primitive execution beneath the
// core provider contract.
package torch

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

@(private = "file")
provider_backend :: proc(p: Provider) -> core.Backend_Kind {
	return .Native_CPU if p == .Native_CPU else .LibTorch
}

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

provider_storage_capabilities :: proc(p: Provider) -> core.Storage_Capabilities {
	caps, ok := core.provider_storage_capabilities_for(provider_backend(p))
	if !ok {
		panic("OdinTORCH: requested provider is not registered")
	}
	return caps
}

provider_kernel_capabilities :: proc(p: Provider) -> core.Kernel_Capabilities {
	caps, ok := core.provider_kernel_capabilities_for(provider_backend(p))
	if !ok {
		panic("OdinTORCH: requested provider is not registered")
	}
	return caps
}

from_native_id :: proc(id: core.Tensor_Id) -> Tensor {
	return tensor_of_id(id)
}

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
	switch kind {
	case .CPU:
		return true
	case .CUDA, .ROCM:
		return false
	}
	return false
}

device_count :: proc(kind: Device_Kind) -> i32 {
	switch kind {
	case .CPU:
		return 1
	case .CUDA, .ROCM:
		return 0
	}
	panic(fmt.aprintf("OdinTORCH: unknown device kind %d", int(kind)))
}

@(private = "file")
owned_error :: proc(message: string) -> string {
	result, err := strings.clone(message, context.allocator)
	if err != nil || result == "" {
		panic("OdinTORCH: failed to allocate an error message")
	}
	return result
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
tensor_of_id :: proc(tid: core.Tensor_Id) -> Tensor {
	e, ok := core.get_tensor(tid)
	if !ok {
		return Tensor{}
	}
	handle: ^OT_Tensor = nil
	if s, sok := core.get_storage(e.storage); sok && e.backend == .LibTorch {
		handle = cast(^OT_Tensor)s.native_handle
	}
	return Tensor{id = tid, handle = handle}
}

@(private = "file")
wrap_id :: proc(tid: core.Tensor_Id, err: string) -> Tensor {
	if err != "" {
		panic(err)
	}
	return tensor_of_id(tid)
}

@(private = "file")
to_core_device :: proc(d: Device) -> core.Device {
	return core.Device{kind = core.Device_Kind(d.kind), index = d.index}
}

@(private = "file")
to_core_dtype :: proc(d: DType) -> core.DType {
	return core.DType(d)
}

// Creation -------------------------------------------------------------------

zeros :: proc(shape: []i64, dtype := DType.F32, requires_grad := false, device := Device{}) -> Tensor {
	tid, err := core.create_zeros(provider_backend(g_provider), shape, to_core_dtype(dtype), requires_grad, to_core_device(device))
	return wrap_id(tid, err)
}

ones :: proc(shape: []i64, dtype := DType.F32, requires_grad := false, device := Device{}) -> Tensor {
	tid, err := core.create_ones(provider_backend(g_provider), shape, to_core_dtype(dtype), requires_grad, to_core_device(device))
	return wrap_id(tid, err)
}

full :: proc(shape: []i64, value: f64, dtype := DType.F32, requires_grad := false, device := Device{}) -> Tensor {
	tid, err := core.create_full(provider_backend(g_provider), shape, value, to_core_dtype(dtype), requires_grad, to_core_device(device))
	return wrap_id(tid, err)
}

eye :: proc(n: i64, dtype := DType.F32, device := Device{}) -> Tensor {
	tid, err := core.create_eye(provider_backend(g_provider), n, to_core_dtype(dtype), to_core_device(device))
	return wrap_id(tid, err)
}

arange :: proc(start, end: f64, step := 1.0, dtype := DType.F64, device := Device{}) -> Tensor {
	tid, err := core.create_arange(provider_backend(g_provider), start, end, step, to_core_dtype(dtype), to_core_device(device))
	return wrap_id(tid, err)
}

from_slice_f32 :: proc(data: []f32, shape: []i64, dtype := DType.F32, requires_grad := false, device := Device{}) -> Tensor {
	tid, err := core.from_f32_slice(provider_backend(g_provider), data, shape, to_core_dtype(dtype), requires_grad, to_core_device(device))
	return wrap_id(tid, err)
}

from_slice_f64 :: proc(data: []f64, shape: []i64, dtype := DType.F64, requires_grad := false, device := Device{}) -> Tensor {
	tid, err := core.from_f64_slice(provider_backend(g_provider), data, shape, to_core_dtype(dtype), requires_grad, to_core_device(device))
	return wrap_id(tid, err)
}

from_slice_i64 :: proc(data: []i64, shape: []i64, dtype := DType.I64, requires_grad := false, device := Device{}) -> Tensor {
	tid, err := core.from_i64_slice(provider_backend(g_provider), data, shape, to_core_dtype(dtype), requires_grad, to_core_device(device))
	return wrap_id(tid, err)
}

from_slice_i32 :: proc(data: []i32, shape: []i64, dtype := DType.I32, requires_grad := false, device := Device{}) -> Tensor {
	tid, err := core.from_i32_slice(provider_backend(g_provider), data, shape, to_core_dtype(dtype), requires_grad, to_core_device(device))
	return wrap_id(tid, err)
}

// Metadata -------------------------------------------------------------------

rank :: proc(t: Tensor) -> i32 {
	return i32(len(require_entry(t).shape))
}

numel :: proc(t: Tensor) -> i64 {
	e := require_entry(t)
	n, _ := core.checked_numel(e.shape)
	return n
}

shape :: proc(t: Tensor) -> []i64 {
	e := require_entry(t)
	result := make([]i64, len(e.shape), context.allocator)
	copy(result, e.shape)
	return result
}

dtype :: proc(t: Tensor) -> DType {
	return DType(require_entry(t).dtype)
}

device :: proc(t: Tensor) -> Device {
	d := require_entry(t).device
	return Device{kind = Device_Kind(d.kind), index = d.index}
}

requires_grad :: proc(t: Tensor) -> bool {
	return require_entry(t).requires_grad
}

is_leaf :: proc(t: Tensor) -> bool {
	return require_entry(t).is_leaf
}

is_contiguous :: proc(t: Tensor) -> bool {
	e := require_entry(t)
	return core.is_contiguous_layout(e.shape, e.strides)
}

// Data access ----------------------------------------------------------------

item_f64 :: proc(t: Tensor) -> f64 {
	v, err := core.prim_item_f64(t.id)
	if err != "" {
		panic(err)
	}
	return v
}

item_i64 :: proc(t: Tensor) -> i64 {
	v, err := core.prim_item_i64(t.id)
	if err != "" {
		panic(err)
	}
	return v
}

to_f32_slice :: proc(t: Tensor) -> []f32 {
	res, err := core.prim_to_f32_slice(t.id)
	if err != "" {
		panic(err)
	}
	return res
}

to_f64_slice :: proc(t: Tensor) -> []f64 {
	res, err := core.prim_to_f64_slice(t.id)
	if err != "" {
		panic(err)
	}
	return res
}

to_i64_slice :: proc(t: Tensor) -> []i64 {
	res, err := core.prim_to_i64_slice(t.id)
	if err != "" {
		panic(err)
	}
	return res
}

to_i32_slice :: proc(t: Tensor) -> []i32 {
	res, err := core.prim_to_i32_slice(t.id)
	if err != "" {
		panic(err)
	}
	return res
}

// Shape, layout and device operations ----------------------------------------

clone :: proc(t: Tensor) -> Tensor {
	tid, err := core.op_clone(t.id)
	return wrap_id(tid, err)
}

detach :: proc(t: Tensor) -> Tensor {
	tid, err := core.op_detach(t.id)
	return wrap_id(tid, err)
}

reshape :: proc(t: Tensor, new_shape: []i64) -> Tensor {
	tid, err := core.op_reshape(t.id, new_shape)
	return wrap_id(tid, err)
}

transpose :: proc(t: Tensor, dim0, dim1: i64) -> Tensor {
	tid, err := core.op_transpose(t.id, dim0, dim1)
	return wrap_id(tid, err)
}

contiguous :: proc(t: Tensor) -> Tensor {
	tid, err := core.op_contiguous(t.id)
	return wrap_id(tid, err)
}

to_dtype :: proc(t: Tensor, target: DType) -> Tensor {
	tid, err := core.op_to_dtype(t.id, to_core_dtype(target))
	return wrap_id(tid, err)
}

to_device :: proc(t: Tensor, target := Device{}) -> Tensor {
	tid, err := core.op_to_device(t.id, to_core_device(target))
	return wrap_id(tid, err)
}

slice :: proc(t: Tensor, dim, start, end: i64, step: i64 = 1) -> Tensor {
	tid, err := core.op_slice(t.id, dim, start, end, step)
	return wrap_id(tid, err)
}

index_select :: proc(t: Tensor, dim: i64, index: Tensor) -> Tensor {
	tid, err := core.op_index_select(t.id, dim, index.id)
	return wrap_id(tid, err)
}

// Mathematics ----------------------------------------------------------------

add :: proc(a, b: Tensor) -> Tensor {
	tid, err := core.op_binary(a.id, b.id, .Add)
	return wrap_id(tid, err)
}

sub :: proc(a, b: Tensor) -> Tensor {
	tid, err := core.op_binary(a.id, b.id, .Sub)
	return wrap_id(tid, err)
}

mul :: proc(a, b: Tensor) -> Tensor {
	tid, err := core.op_binary(a.id, b.id, .Mul)
	return wrap_id(tid, err)
}

div :: proc(a, b: Tensor) -> Tensor {
	tid, err := core.op_binary(a.id, b.id, .Div)
	return wrap_id(tid, err)
}

matmul :: proc(a, b: Tensor) -> Tensor {
	tid, err := core.op_matmul(a.id, b.id)
	return wrap_id(tid, err)
}

add_scalar :: proc(a: Tensor, value: f64) -> Tensor {
	tid, err := core.op_scalar(a.id, value, .Add)
	return wrap_id(tid, err)
}

sub_scalar :: proc(a: Tensor, value: f64) -> Tensor {
	tid, err := core.op_scalar(a.id, value, .Sub)
	return wrap_id(tid, err)
}

mul_scalar :: proc(a: Tensor, value: f64) -> Tensor {
	tid, err := core.op_scalar(a.id, value, .Mul)
	return wrap_id(tid, err)
}

div_scalar :: proc(a: Tensor, value: f64) -> Tensor {
	tid, err := core.op_scalar(a.id, value, .Div)
	return wrap_id(tid, err)
}

add_scalar_i64 :: proc(a: Tensor, value: i64) -> Tensor {
	tid, err := core.op_scalar_i64(a.id, value, .Add)
	return wrap_id(tid, err)
}

sub_scalar_i64 :: proc(a: Tensor, value: i64) -> Tensor {
	tid, err := core.op_scalar_i64(a.id, value, .Sub)
	return wrap_id(tid, err)
}

mul_scalar_i64 :: proc(a: Tensor, value: i64) -> Tensor {
	tid, err := core.op_scalar_i64(a.id, value, .Mul)
	return wrap_id(tid, err)
}

pow_scalar :: proc(a: Tensor, exponent: f64) -> Tensor {
	tid, err := core.op_scalar(a.id, exponent, .Mul, true)
	return wrap_id(tid, err)
}

neg :: proc(a: Tensor) -> Tensor {
	tid, err := core.op_unary(a.id, .Neg)
	return wrap_id(tid, err)
}

abs :: proc(a: Tensor) -> Tensor {
	tid, err := core.op_unary(a.id, .Abs)
	return wrap_id(tid, err)
}

exp :: proc(a: Tensor) -> Tensor {
	tid, err := core.op_unary(a.id, .Exp)
	return wrap_id(tid, err)
}

log :: proc(a: Tensor) -> Tensor {
	tid, err := core.op_unary(a.id, .Log)
	return wrap_id(tid, err)
}

sqrt :: proc(a: Tensor) -> Tensor {
	tid, err := core.op_unary(a.id, .Sqrt)
	return wrap_id(tid, err)
}

sin :: proc(a: Tensor) -> Tensor {
	tid, err := core.op_unary(a.id, .Sin)
	return wrap_id(tid, err)
}

cos :: proc(a: Tensor) -> Tensor {
	tid, err := core.op_unary(a.id, .Cos)
	return wrap_id(tid, err)
}

sum_all :: proc(a: Tensor) -> Tensor {
	tid, err := core.op_sum_all(a.id)
	return wrap_id(tid, err)
}

sum_dim :: proc(a: Tensor, dim: i64, keepdim := false) -> Tensor {
	tid, err := core.op_sum_dim(a.id, dim, keepdim)
	return wrap_id(tid, err)
}

mean_all :: proc(a: Tensor) -> Tensor {
	tid, err := core.op_mean_all(a.id)
	return wrap_id(tid, err)
}

mean_dim :: proc(a: Tensor, dim: i64, keepdim := false) -> Tensor {
	tid, err := core.op_mean_dim(a.id, dim, keepdim)
	return wrap_id(tid, err)
}

min_all :: proc(a: Tensor) -> Tensor {
	tid, err := core.op_min_all(a.id)
	return wrap_id(tid, err)
}

max_all :: proc(a: Tensor) -> Tensor {
	tid, err := core.op_max_all(a.id)
	return wrap_id(tid, err)
}

argmax :: proc(a: Tensor, dim: i64, keepdim := false) -> Tensor {
	tid, err := core.op_argmax(a.id, dim, keepdim)
	return wrap_id(tid, err)
}

// Autograd -------------------------------------------------------------------

No_Grad_Guard :: struct {
	previous: bool,
}

grad_enabled :: proc() -> bool {
	return core.grad_enabled()
}

set_grad_enabled :: proc(enabled: bool) -> bool {
	return core.set_grad_enabled(enabled)
}

begin_no_grad :: proc() -> No_Grad_Guard {
	return No_Grad_Guard{previous = set_grad_enabled(false)}
}

end_no_grad :: proc(guard: No_Grad_Guard) {
	_ = set_grad_enabled(guard.previous)
}

set_requires_grad :: proc(t: Tensor, value: bool) {
	if err := core.op_set_requires_grad(t.id, value); err != "" {
		panic(err)
	}
}

retain_grad :: proc(t: Tensor) {
	if err := core.op_retain_grad(t.id); err != "" {
		panic(err)
	}
}

backward :: proc(t: Tensor) {
	if err := core.op_backward_ex(t.id); err != "" {
		panic(err)
	}
}

backward_with_grad :: proc(t, gradient: Tensor) {
	if err := core.op_backward_ex(t.id, gradient.id); err != "" {
		panic(err)
	}
}

backward_ex :: proc(t: Tensor, gradient: Maybe(Tensor) = nil, retain_graph := false, create_graph := false) {
	gradient_id: Maybe(core.Tensor_Id) = nil
	if g, has_grad := gradient.?; has_grad {
		gradient_id = g.id
	}
	if err := core.op_backward_ex(t.id, gradient_id, retain_graph, create_graph); err != "" {
		panic(err)
	}
}

zero_grad :: proc(t: Tensor) {
	if err := core.op_zero_grad(t.id); err != "" {
		panic(err)
	}
}

clear_grad :: proc(t: Tensor) {
	if err := core.op_clear_grad(t.id); err != "" {
		panic(err)
	}
}

has_grad :: proc(t: Tensor) -> bool {
	value, err := core.op_has_grad(t.id)
	if err != "" {
		panic(err)
	}
	return value
}

grad :: proc(t: Tensor) -> (Tensor, bool) {
	gid, ok, err := core.op_grad(t.id)
	if err != "" {
		panic(err)
	}
	if !ok {
		return Tensor{}, false
	}
	return tensor_of_id(gid), true
}

// Destruction and retention --------------------------------------------------

retain :: proc(t: Tensor) -> Tensor {
	_ = require_entry(t)
	new_id, ok := core.retain_tensor(t.id)
	if !ok {
		panic("OdinTORCH: cannot retain a stale or destroyed Tensor")
	}
	return Tensor{id = new_id, handle = t.handle}
}

destroy :: proc(t: ^Tensor) {
	if t == nil || t.id.generation == 0 {
		return
	}
	core.release_tensor(&t.id)
	t.handle = nil
}

// Recoverable API ------------------------------------------------------------
// Each try_* procedure returns "" on success or an owned error string.

try_zeros :: proc(shape: []i64, dtype := DType.F32, requires_grad := false, device := Device{}) -> (Tensor, string) {
	tid, err := core.create_zeros(provider_backend(g_provider), shape, to_core_dtype(dtype), requires_grad, to_core_device(device))
	if err != "" { return Tensor{}, err }
	return tensor_of_id(tid), ""
}

try_from_slice_f64 :: proc(data: []f64, shape: []i64, dtype := DType.F64, requires_grad := false, device := Device{}) -> (Tensor, string) {
	tid, err := core.from_f64_slice(provider_backend(g_provider), data, shape, to_core_dtype(dtype), requires_grad, to_core_device(device))
	if err != "" { return Tensor{}, err }
	return tensor_of_id(tid), ""
}

try_reshape :: proc(t: Tensor, new_shape: []i64) -> (Tensor, string) {
	tid, err := core.op_reshape(t.id, new_shape)
	if err != "" { return Tensor{}, err }
	return tensor_of_id(tid), ""
}

try_slice :: proc(t: Tensor, dim, start, end: i64, step: i64 = 1) -> (Tensor, string) {
	tid, err := core.op_slice(t.id, dim, start, end, step)
	if err != "" { return Tensor{}, err }
	return tensor_of_id(tid), ""
}

try_to_device :: proc(t: Tensor, target := Device{}) -> (Tensor, string) {
	tid, err := core.op_to_device(t.id, to_core_device(target))
	if err != "" { return Tensor{}, err }
	return tensor_of_id(tid), ""
}

try_matmul :: proc(a, b: Tensor) -> (Tensor, string) {
	tid, err := core.op_matmul(a.id, b.id)
	if err != "" { return Tensor{}, err }
	return tensor_of_id(tid), ""
}

try_backward_ex :: proc(t: Tensor, gradient: Maybe(Tensor) = nil, retain_graph := false, create_graph := false) -> string {
	gradient_id: Maybe(core.Tensor_Id) = nil
	if g, has_grad := gradient.?; has_grad {
		if _, ok := core.get_tensor(g.id); !ok {
			return owned_error("OdinTORCH: explicit gradient tensor is stale or destroyed")
		}
		gradient_id = g.id
	}
	err := core.op_backward_ex(t.id, gradient_id, retain_graph, create_graph)
	if err != "" { return err }
	return ""
}

try_to_f64_slice :: proc(t: Tensor) -> ([]f64, string) {
	return core.prim_to_f64_slice(t.id)
}
