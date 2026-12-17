// Coherent Odin-owned provider execution interface.
//
// Providers implement primitive capabilities beneath this contract. Public
// tensor semantics (shape, strides, dtype, device, graph) are computed and
// validated by Odin before a provider primitive is invoked.
package core

import "core:strings"

Exec_Op :: enum {
	Create_From_Bytes,
	Clone,
	Reshape,
	Transpose,
	Contiguous,
	To_Dtype,
	To_Device,
	Slice,
	Index_Select,
	Binary,
	Scalar,
	Unary,
	Matmul,
	Sum_All,
	Sum_Dim,
	Mean_All,
	Mean_Dim,
	Min_All,
	Max_All,
	Argmax,
}

Exec_Request :: struct {
	op:          Exec_Op,
	backend:     Backend_Kind,
	inputs:      [2]Tensor_Id,
	has_input_1: bool,
	out_shape:   []i64,
	out_strides: []i64,
	out_offset:  i64,
	out_dtype:   DType,
	out_device:  Device,
	scalar:      f64,
	axis:        i64,
	dim0:        i64,
	dim1:        i64,
	start:       i64,
	end:         i64,
	step:        i64,
	keepdim:     bool,
	is_pow:      bool,
	binary_op:   Binary_Op,
	unary_op:    Unary_Op,
	data:        []u8,
}

Provider_Ops :: struct {
	backend:      Backend_Kind,
	capabilities: proc "contextless" () -> Provider_Capabilities,
	execute:      proc(req: ^Exec_Request) -> (Tensor_Id, string),
	copy_bytes:   proc(t: ^Tensor_Entry, out: []u8) -> string,
	mutate_zero:  proc(t: ^Tensor_Entry) -> string,
}

MAX_PROVIDERS :: 4

@(private = "file")
g_providers: [MAX_PROVIDERS]Provider_Ops
@(private = "file")
g_provider_registered: [MAX_PROVIDERS]bool

register_provider :: proc "contextless" (ops: Provider_Ops) -> bool {
	idx := int(ops.backend)
	if idx < 0 || idx >= MAX_PROVIDERS {
		return false
	}
	g_providers[idx] = ops
	g_provider_registered[idx] = true
	return true
}

provider_ops :: proc(backend: Backend_Kind) -> (^Provider_Ops, bool) {
	idx := int(backend)
	if idx < 0 || idx >= MAX_PROVIDERS || !g_provider_registered[idx] {
		return nil, false
	}
	return &g_providers[idx], true
}

provider_capabilities_for :: proc(backend: Backend_Kind) -> (Provider_Capabilities, bool) {
	ops, ok := provider_ops(backend)
	if !ok || ops.capabilities == nil {
		return {}, false
	}
	return ops.capabilities(), true
}

provider_execute :: proc(req: ^Exec_Request) -> (Tensor_Id, string) {
	ops, ok := provider_ops(req.backend)
	if !ok {
		return Tensor_Id{}, strings.clone("OdinTORCH: computational provider is not registered")
	}
	return ops.execute(req)
}

provider_copy_bytes :: proc(t: ^Tensor_Entry, out: []u8) -> string {
	ops, ok := provider_ops(t.backend)
	if !ok || ops.copy_bytes == nil {
		return strings.clone("OdinTORCH: provider cannot export tensor bytes")
	}
	return ops.copy_bytes(t, out)
}

provider_mutate_zero :: proc(t: ^Tensor_Entry) -> string {
	ops, ok := provider_ops(t.backend)
	if !ok || ops.mutate_zero == nil {
		return strings.clone("OdinTORCH: provider cannot mutate tensor storage")
	}
	return ops.mutate_zero(t)
}

register_external_tensor :: proc(
	backend: Backend_Kind,
	handle: rawptr,
	release: proc(h: rawptr),
	shape: []i64,
	strides: []i64,
	offset: i64,
	dtype: DType,
	device: Device,
) -> Tensor_Id {
	n, _ := checked_numel(shape)
	sid := alloc_storage(backend, dtype, device, n, nil, handle, release)
	return register_tensor(sid, shape, strides, dtype, device, backend, false, true, offset)
}

validate_result_contract :: proc(
	tid: Tensor_Id,
	backend: Backend_Kind,
	shape: []i64,
	strides: []i64,
	offset: i64,
	dtype: DType,
	device: Device,
) -> string {
	e, ok := get_tensor(tid)
	if !ok {
		return strings.clone("OdinTORCH: provider returned a stale tensor")
	}
	if e.backend != backend {
		return strings.clone("OdinTORCH: provider returned a tensor with the wrong backend")
	}
	if e.dtype != dtype {
		return strings.clone("OdinTORCH: provider violated Odin-owned dtype semantics")
	}
	if e.device != device {
		return strings.clone("OdinTORCH: provider violated Odin-owned device semantics")
	}
	if !shapes_equal(e.shape, shape) {
		return strings.clone("OdinTORCH: provider violated Odin-owned shape semantics")
	}
	if !shapes_equal(e.strides, strides) {
		return strings.clone("OdinTORCH: provider violated Odin-owned layout semantics")
	}
	if e.offset != offset {
		return strings.clone("OdinTORCH: provider violated Odin-owned storage offset semantics")
	}
	return ""
}
