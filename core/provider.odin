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

Scalar_Kind :: enum {
	Float,
	Integer,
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
	scalar_kind: Scalar_Kind,
	scalar_i64:  i64,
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

Kernel_Op :: enum {
	Vector_Add,
	Saxpy,
	Row_Sum,
	Matmul,
}

// A kernel request carries contiguous input bytes prepared by Odin from
// tensor storage. Providers never receive tensor-storage handles. The result
// carries independently reported actual metadata plus owned result bytes.
Kernel_Request :: struct {
	op:          Kernel_Op,
	dtype:       DType,
	device:      Device,
	inputs:      [2][]u8,
	input_count: int,
	out_shape:   []i64,
	m:           i64,
	k:           i64,
	n:           i64,
	alpha:       f32,
}

Kernel_Result :: struct {
	provider_id: string,
	op:          Kernel_Op,
	dtype:       DType,
	device:      Device,
	rank:        int,
	shape:       [64]i64,
	numel:       i64,
	data:        []u8,
}

Kernel_Provider_Ops :: struct {
	provider_id:  string,
	capabilities: proc "contextless" () -> Kernel_Capabilities,
	execute:      proc(req: ^Kernel_Request) -> (Kernel_Result, string),
}

MAX_KERNEL_PROVIDERS :: 8

@(private = "file")
g_kernel_providers: [MAX_KERNEL_PROVIDERS]Kernel_Provider_Ops
@(private = "file")
g_kernel_provider_count: int

register_kernel_provider :: proc "contextless" (ops: Kernel_Provider_Ops) -> bool {
	if ops.provider_id == "" || ops.capabilities == nil || ops.execute == nil {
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

kernel_provider_ops_for :: proc(provider_id: string) -> (^Kernel_Provider_Ops, bool) {
	for i in 0 ..< g_kernel_provider_count {
		if g_kernel_providers[i].provider_id == provider_id {
			return &g_kernel_providers[i], true
		}
	}
	return nil, false
}

kernel_provider_capabilities_for :: proc(provider_id: string) -> (Kernel_Capabilities, bool) {
	ops, ok := kernel_provider_ops_for(provider_id)
	if !ok || ops.capabilities == nil {
		return {}, false
	}
	return ops.capabilities(), true
}

@(private = "file")
kernel_capabilities_support :: proc(caps: Kernel_Capabilities, op: Kernel_Op, dtype: DType) -> bool {
	switch dtype {
	case .F32:
		if !caps.supports_f32 { return false }
	case .F64:
		if !caps.supports_f64 { return false }
	case .I64:
		if !caps.supports_i64 { return false }
	case .I32:
		if !caps.supports_i32 { return false }
	}
	switch op {
	case .Vector_Add: return caps.supports_vector_add
	case .Saxpy:      return caps.supports_saxpy
	case .Row_Sum:    return caps.supports_row_sum
	case .Matmul:     return caps.supports_matmul
	}
	return false
}

@(private = "file")
kernel_request_counts :: proc(req: ^Kernel_Request, elem_bytes: int) -> (in0_bytes, in1_bytes, expected_count: int, ok: bool) {
	max_bytes := i64(max(int))
	switch req.op {
	case .Vector_Add, .Saxpy:
		if len(req.out_shape) != 1 || req.out_shape[0] < 0 {
			return 0, 0, 0, false
		}
		n := req.out_shape[0]
		if n > max_bytes / i64(elem_bytes) {
			return 0, 0, 0, false
		}
		count := int(n * i64(elem_bytes))
		return count, count, 2, true
	case .Row_Sum:
		if req.m < 0 || req.n < 0 || len(req.out_shape) != 1 || req.out_shape[0] != req.m {
			return 0, 0, 0, false
		}
		if req.m != 0 && req.n > max_bytes / i64(elem_bytes) / req.m {
			return 0, 0, 0, false
		}
		return int(req.m * req.n * i64(elem_bytes)), 0, 1, true
	case .Matmul:
		if req.m < 0 || req.k < 0 || req.n < 0 || len(req.out_shape) != 2 ||
		   req.out_shape[0] != req.m || req.out_shape[1] != req.n {
			return 0, 0, 0, false
		}
		if (req.m != 0 && req.k > max_bytes / i64(elem_bytes) / req.m) ||
		   (req.k != 0 && req.n > max_bytes / i64(elem_bytes) / req.k) {
			return 0, 0, 0, false
		}
		return int(req.m * req.k * i64(elem_bytes)), int(req.k * req.n * i64(elem_bytes)), 2, true
	}
	return 0, 0, 0, false
}

kernel_result_destroy :: proc(res: ^Kernel_Result) {
	if res == nil {
		return
	}
	if res.data != nil {
		delete(res.data)
	}
	res^ = {}
}

// kernel_dispatch selects a registered kernel-only provider, invokes its
// execution callback, and validates the actual output metadata and byte count
// against Odin-owned expectations. Returned result bytes are owned by caller.
kernel_dispatch :: proc(provider_id: string, req: ^Kernel_Request) -> (Kernel_Result, string) {
	ops, ok := kernel_provider_ops_for(provider_id)
	if !ok || ops.execute == nil || ops.capabilities == nil {
		return {}, strings.clone("OdinTORCH: kernel provider is not registered or has no execution callback")
	}
	if ops.provider_id != provider_id {
		return {}, strings.clone("OdinTORCH: kernel provider selection mismatch")
	}
	caps := ops.capabilities()
	if caps.provider_id != provider_id || !kernel_capabilities_support(caps, req.op, req.dtype) {
		return {}, strings.clone("OdinTORCH: selected kernel provider does not support the requested operation or dtype")
	}
	if len(req.out_shape) > 64 {
		return {}, strings.clone("OdinTORCH: kernel request output rank exceeds 64")
	}
	if dterr := check_dtype(req.dtype); dterr != "" {
		return {}, dterr
	}
	expected_numel, nerr := checked_numel(req.out_shape)
	if nerr != "" {
		delete(nerr)
		return {}, strings.clone("OdinTORCH: kernel request output shape is invalid")
	}
	elem_bytes := dtype_size(req.dtype)
	if expected_numel > i64(max(int)) / i64(elem_bytes) {
		return {}, strings.clone("OdinTORCH: kernel request output byte size overflows int")
	}
	in0, in1, expected_inputs, counts_ok := kernel_request_counts(req, elem_bytes)
	if !counts_ok || req.input_count != expected_inputs {
		return {}, strings.clone("OdinTORCH: kernel request dimensions are invalid")
	}
	if len(req.inputs[0]) != in0 || (expected_inputs == 2 && len(req.inputs[1]) != in1) {
		return {}, strings.clone("OdinTORCH: kernel request input byte counts do not match dimensions")
	}

	res, err := ops.execute(req)
	if err != "" {
		if res.data != nil {
			delete(res.data)
		}
		return {}, err
	}
	expected_bytes := int(expected_numel) * elem_bytes
	valid := res.provider_id == provider_id &&
		res.op == req.op &&
		res.dtype == req.dtype &&
		res.device == req.device &&
		res.rank == len(req.out_shape) &&
		res.numel == expected_numel &&
		len(res.data) == expected_bytes
	actual_numel: i64 = 1
	if valid {
		for i in 0 ..< res.rank {
			if res.shape[i] != req.out_shape[i] || res.shape[i] < 0 {
				valid = false
				break
			}
			if res.shape[i] != 0 && actual_numel > max(i64) / res.shape[i] {
				valid = false
				break
			}
			actual_numel *= res.shape[i]
		}
	}
	if !valid || actual_numel != expected_numel {
		if res.data != nil {
			delete(res.data)
		}
		return {}, strings.clone("OdinTORCH: kernel provider output does not match Odin-owned expectations")
	}
	return res, ""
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
