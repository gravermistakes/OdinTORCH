// Coherent Odin-owned provider execution interface.
//
// Providers implement primitive capabilities beneath this contract. Public
// tensor semantics (shape, strides, dtype, device, graph) are computed and
// validated by Odin before a provider primitive is invoked. Storage capability
// and computational kernel capability are distinct contracts so kernel-only
// providers (Futhark, BLAS, LAPACK, ROCm, CUDA kernels) do not have to
// implement an artificial tensor-storage framework.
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

Storage_Capabilities :: struct {
	name:                 string,
	backend:              Backend_Kind,
	supports_f32:         bool,
	supports_f64:         bool,
	supports_i64:         bool,
	supports_i32:         bool,
	supports_copy_bytes:  bool,
	supports_mutate_zero: bool,
}

Kernel_Capabilities :: struct {
	name:               string,
	provider_id:        string,
	supports_f32:       bool,
	supports_f64:       bool,
	supports_i64:       bool,
	supports_i32:       bool,
	supports_elementwise: bool,
	supports_scalar:    bool,
	supports_matmul:    bool,
	supports_reductions: bool,
	supports_vector_add: bool,
	supports_saxpy:     bool,
	supports_row_sum:   bool,
	supports_grad:      bool,
	failure_isolation:  bool,
}

// Verification record reported by a provider's own inspection hook. It is
// compared against Odin-owned expectations; it never supplies metadata to the
// registry or to public tensor semantics.
Actual_Output_Metadata :: struct {
	backend: Backend_Kind,
	dtype:   DType,
	device:  Device,
	rank:    int,
	shape:   [64]i64,
	strides: [64]i64,
	offset:  i64,
	numel:   i64,
}

Provider_Ops :: struct {
	backend:               Backend_Kind,
	storage_capabilities:  proc "contextless" () -> Storage_Capabilities,
	kernel_capabilities:   proc "contextless" () -> Kernel_Capabilities,
	execute:               proc(req: ^Exec_Request) -> (Tensor_Id, string),
	copy_bytes:            proc(t: ^Tensor_Entry, out: []u8) -> string,
	mutate_zero:           proc(t: ^Tensor_Entry) -> string,
	inspect_output:        proc(tid: Tensor_Id) -> (Actual_Output_Metadata, string),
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

provider_storage_capabilities_for :: proc(backend: Backend_Kind) -> (Storage_Capabilities, bool) {
	ops, ok := provider_ops(backend)
	if !ok || ops.storage_capabilities == nil {
		return {}, false
	}
	return ops.storage_capabilities(), true
}

provider_kernel_capabilities_for :: proc(backend: Backend_Kind) -> (Kernel_Capabilities, bool) {
	ops, ok := provider_ops(backend)
	if !ok || ops.kernel_capabilities == nil {
		return {}, false
	}
	return ops.kernel_capabilities(), true
}

// Kernel-only provider registry ----------------------------------------------
// Computational kernel providers register against their own contract and do
// not provide tensor storage, copy, mutation, or metadata handling.

Kernel_Provider_Ops :: struct {
	provider_id:  string,
	capabilities: proc "contextless" () -> Kernel_Capabilities,
}

MAX_KERNEL_PROVIDERS :: 8

@(private = "file")
g_kernel_providers: [MAX_KERNEL_PROVIDERS]Kernel_Provider_Ops
@(private = "file")
g_kernel_provider_count: int

register_kernel_provider :: proc "contextless" (ops: Kernel_Provider_Ops) -> bool {
	if ops.provider_id == "" || ops.capabilities == nil {
		return false
	}
	for i in 0 ..< g_kernel_provider_count {
		if g_kernel_providers[i].provider_id == ops.provider_id {
			g_kernel_providers[i] = ops
			return true
		}
	}
	if g_kernel_provider_count >= MAX_KERNEL_PROVIDERS {
		return false
	}
	g_kernel_providers[g_kernel_provider_count] = ops
	g_kernel_provider_count += 1
	return true
}

kernel_provider_capabilities_for :: proc(provider_id: string) -> (Kernel_Capabilities, bool) {
	for i in 0 ..< g_kernel_provider_count {
		if g_kernel_providers[i].provider_id == provider_id {
			return g_kernel_providers[i].capabilities(), true
		}
	}
	return {}, false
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

@(private = "file")
validate_registered_contract :: proc(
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

// Independent output verification --------------------------------------------
// The registered contract above only proves that the provider accepted the
// request metadata. This step asks the provider what its actual output is and
// compares that independently reported metadata to Odin-owned expectations.

validate_actual_output :: proc(
	tid: Tensor_Id,
	backend: Backend_Kind,
	shape: []i64,
	strides: []i64,
	offset: i64,
	dtype: DType,
	device: Device,
) -> string {
	ops, ok := provider_ops(backend)
	if !ok || ops.inspect_output == nil {
		return strings.clone("OdinTORCH: actual provider output cannot be inspected")
	}
	actual, ierr := ops.inspect_output(tid)
	if ierr != "" {
		return ierr
	}
	expected_numel, nerr := checked_numel(shape)
	if nerr != "" {
		delete(nerr)
		return strings.clone("OdinTORCH: actual provider output expectation has invalid shape")
	}
	if actual.backend != backend ||
	   actual.dtype != dtype ||
	   actual.device != device ||
	   actual.offset != offset ||
	   actual.numel != expected_numel ||
	   actual.rank != len(shape) {
		return strings.clone("OdinTORCH: actual provider output does not match Odin-owned expectations")
	}
	if len(strides) != len(shape) {
		return strings.clone("OdinTORCH: actual provider output does not match Odin-owned expectations")
	}
	for i in 0 ..< len(shape) {
		if actual.shape[i] != shape[i] || actual.strides[i] != strides[i] {
			return strings.clone("OdinTORCH: actual provider output does not match Odin-owned expectations")
		}
	}
	return ""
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
	if err := validate_registered_contract(tid, backend, shape, strides, offset, dtype, device); err != "" {
		return err
	}
	return validate_actual_output(tid, backend, shape, strides, offset, dtype, device)
}

execute_and_validate :: proc(
	req: ^Exec_Request,
	shape: []i64,
	strides: []i64,
	offset: i64,
	dtype: DType,
	device: Device,
) -> (Tensor_Id, string) {
	tid, err := provider_execute(req)
	if err != "" {
		return Tensor_Id{}, err
	}
	if verr := validate_result_contract(tid, req.backend, shape, strides, offset, dtype, device); verr != "" {
		r := tid
		release_tensor(&r)
		return Tensor_Id{}, verr
	}
	return tid, ""
}
