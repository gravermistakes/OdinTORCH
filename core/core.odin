// Package core owns OdinTORCH's canonical tensor identity, generation-checked
// ownership, semantic validation, provider contracts, and differentiation graph.
//
// This package has zero dependencies on LibTorch, Futhark, or C++.
package core

import "core:fmt"
import "core:math"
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

Backend_Kind :: enum {
	Native_CPU,
	LibTorch,
	Futhark_C,
	Futhark_Multicore,
}

Tensor_Id :: struct {
	index:      u32,
	generation: u64,
}

Storage_Id :: struct {
	index:      u32,
	generation: u64,
}

Storage_Entry :: struct {
	generation:     u64,
	alive:          bool,
	ref_count:      int,
	backend:        Backend_Kind,
	dtype:          DType,
	device:         Device,
	numel:          i64,
	// Native CPU backing storage (stored as f64 or i64/bytes depending on dtype).
	raw_bytes:      []u8,
	// Opaque external provider handle (e.g. ^OT_Tensor) and release callback.
	native_handle:  rawptr,
	release_native: proc(h: rawptr),
}

Tensor_Entry :: struct {
	generation:    u64,
	alive:         bool,
	ref_count:     int,
	storage:       Storage_Id,
	offset:        i64,
	shape:         []i64,
	strides:       []i64,
	dtype:         DType,
	device:        Device,
	backend:       Backend_Kind,
	requires_grad: bool,
	retains_grad:  bool,
	is_leaf:       bool,
	grad_id:       Tensor_Id,
	grad_node:     ^Grad_Node,
}

Registry :: struct {
	storages: [dynamic]Storage_Entry,
	tensors:  [dynamic]Tensor_Entry,
}

@(private = "file")
g_registry: Registry

// Semantic validation --------------------------------------------------------

check_dtype :: proc(dt: DType) -> string {
	switch dt {
	case .F32, .F64, .I64, .I32:
		return ""
	}
	return strings.clone("OdinTORCH: unknown dtype id")
}

dtype_size :: proc(dt: DType) -> int {
	switch dt {
	case .F32:
		return 4
	case .F64:
		return 8
	case .I64:
		return 8
	case .I32:
		return 4
	}
	return 0
}

is_floating_dtype :: proc(dt: DType) -> bool {
	return dt == .F32 || dt == .F64
}

promote_dtypes :: proc(a, b: DType) -> DType {
	if a == b {
		return a
	}
	if a == .F64 || b == .F64 {
		return .F64
	}
	if a == .F32 || b == .F32 {
		return .F32
	}
	if a == .I64 || b == .I64 {
		return .I64
	}
	return .I32
}

check_device :: proc(d: Device) -> string {
	switch d.kind {
	case .CPU:
		if d.index != 0 {
			return strings.clone("OdinTORCH: CPU device index must be 0")
		}
		return ""
	case .CUDA:
		return strings.clone("OdinTORCH: CUDA device requested, but only CPU is available in this build")
	case .ROCM:
		return strings.clone("OdinTORCH: ROCm/HIP device requested, but ROCm execution is not verified or enabled")
	}
	return strings.clone("OdinTORCH: unknown device kind")
}

checked_numel :: proc(shape: []i64) -> (i64, string) {
	if len(shape) > 64 {
		return 0, strings.clone("OdinTORCH: tensor rank exceeds limit of 64")
	}
	count: i64 = 1
	for dim in shape {
		if dim < 0 {
			return 0, strings.clone("OdinTORCH: shape dimensions must be non-negative")
		}
		if dim != 0 && count > max(i64) / dim {
			return 0, strings.clone("OdinTORCH: shape element count overflows i64")
		}
		count *= dim
	}
	return count, ""
}

compute_c_strides :: proc(shape: []i64) -> []i64 {
	rank := len(shape)
	strides := make([]i64, rank)
	if rank == 0 {
		return strides
	}
	stride: i64 = 1
	for i := rank - 1; i >= 0; i -= 1 {
		strides[i] = stride
		if shape[i] > 0 {
			stride *= shape[i]
		}
	}
	return strides
}

shapes_equal :: proc(a, b: []i64) -> bool {
	if len(a) != len(b) {
		return false
	}
	for i in 0 ..< len(a) {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

broadcast_shapes :: proc(a, b: []i64) -> ([]i64, string) {
	ra := len(a)
	rb := len(b)
	rmax := max(ra, rb)
	out := make([]i64, rmax)
	for i in 0 ..< rmax {
		da := a[ra - 1 - i] if i < ra else 1
		db := b[rb - 1 - i] if i < rb else 1
		if da == db {
			out[rmax - 1 - i] = da
		} else if da == 1 {
			out[rmax - 1 - i] = db
		} else if db == 1 {
			out[rmax - 1 - i] = da
		} else {
			delete(out)
			return nil, fmt.aprintf("OdinTORCH: shapes are not broadcastable at dim -%d (%d vs %d)", i + 1, da, db)
		}
	}
	return out, ""
}

infer_reshape :: proc(total_numel: i64, new_shape: []i64) -> ([]i64, string) {
	if len(new_shape) > 64 {
		return nil, strings.clone("OdinTORCH: tensor rank exceeds limit of 64")
	}
	out := make([]i64, len(new_shape))
	infer_idx := -1
	known_prod: i64 = 1
	for dim, i in new_shape {
		if dim == -1 {
			if infer_idx >= 0 {
				delete(out)
				return nil, strings.clone("OdinTORCH: reshape can infer at most one -1 dimension")
			}
			infer_idx = i
		} else if dim < 0 {
			delete(out)
			return nil, strings.clone("OdinTORCH: reshape shape contains a negative dimension other than -1")
		} else {
			if dim != 0 && known_prod > max(i64) / dim {
				delete(out)
				return nil, strings.clone("OdinTORCH: reshape element count overflows i64")
			}
			known_prod *= dim
			out[i] = dim
		}
	}
	if infer_idx >= 0 {
		if known_prod == 0 || total_numel % known_prod != 0 {
			delete(out)
			return nil, strings.clone("OdinTORCH: cannot infer reshape dimension for numel")
		}
		out[infer_idx] = total_numel / known_prod
	} else if known_prod != total_numel {
		delete(out)
		return nil, fmt.aprintf("OdinTORCH: reshape numel mismatch (%d vs %d)", known_prod, total_numel)
	}
	return out, ""
}

// Operation-specific axis validation (CI05).
// Reductions (sum_dim, mean_dim, argmax) allow dim 0 or -1 on rank-0 scalars.
// Structural ops (transpose, slice, index_select) reject rank-0 scalars.
normalize_axis :: proc(dim, rank: i64, allow_scalar := false) -> (i64, string) {
	if rank == 0 {
		if allow_scalar && (dim == 0 || dim == -1) {
			return 0, ""
		}
		return 0, strings.clone("OdinTORCH: scalar tensor has no dimensions")
	}
	d := dim
	if d < 0 {
		d += rank
	}
	if d < 0 || d >= rank {
		return 0, fmt.aprintf("OdinTORCH: dimension %d out of range for rank %d", dim, rank)
	}
	return d, ""
}

reduction_shape :: proc(shape: []i64, axis: i64, keepdim: bool) -> []i64 {
	rank := len(shape)
	if rank == 0 {
		return make([]i64, 0)
	}
	if keepdim {
		out := make([]i64, rank)
		copy(out, shape)
		out[axis] = 1
		return out
	}
	out := make([]i64, rank - 1)
	j := 0
	for i in 0 ..< rank {
		if i64(i) == axis {
			continue
		}
		out[j] = shape[i]
		j += 1
	}
	return out
}

// Generation-checked storage & tensor registry (CI06) -----------------------

alloc_storage :: proc(
	backend: Backend_Kind,
	dtype: DType,
	device: Device,
	numel: i64,
	raw_bytes: []u8 = nil,
	native_handle: rawptr = nil,
	release_native: proc(h: rawptr) = nil,
) -> Storage_Id {
	if cap(g_registry.storages) == 0 {
		reserve(&g_registry.storages, 65536)
	}
	for &entry, i in g_registry.storages {
		if !entry.alive {
			entry.generation += 1
			if entry.generation == 0 {
				entry.generation = 1
			}
			entry.alive = true
			entry.ref_count = 1
			entry.backend = backend
			entry.dtype = dtype
			entry.device = device
			entry.numel = numel
			entry.raw_bytes = raw_bytes
			entry.native_handle = native_handle
			entry.release_native = release_native
			return Storage_Id{index = u32(i), generation = entry.generation}
		}
	}
	idx := u32(len(g_registry.storages))
	append(&g_registry.storages, Storage_Entry{
		generation     = 1,
		alive          = true,
		ref_count      = 1,
		backend        = backend,
		dtype          = dtype,
		device         = device,
		numel          = numel,
		raw_bytes      = raw_bytes,
		native_handle  = native_handle,
		release_native = release_native,
	})
	return Storage_Id{index = idx, generation = 1}
}

retain_storage :: proc(sid: Storage_Id) -> bool {
	if sid.generation == 0 || int(sid.index) >= len(g_registry.storages) {
		return false
	}
	entry := &g_registry.storages[sid.index]
	if !entry.alive || entry.generation != sid.generation {
		return false
	}
	entry.ref_count += 1
	return true
}

release_storage :: proc(sid: Storage_Id) {
	if sid.generation == 0 || int(sid.index) >= len(g_registry.storages) {
		return
	}
	entry := &g_registry.storages[sid.index]
	if !entry.alive || entry.generation != sid.generation {
		return
	}
	entry.ref_count -= 1
	if entry.ref_count <= 0 {
		if entry.native_handle != nil && entry.release_native != nil {
			entry.release_native(entry.native_handle)
		}
		if entry.raw_bytes != nil {
			delete(entry.raw_bytes)
		}
		entry.native_handle = nil
		entry.release_native = nil
		entry.raw_bytes = nil
		entry.alive = false
		entry.generation += 1
	}
}

get_storage :: proc(sid: Storage_Id) -> (^Storage_Entry, bool) {
	if sid.generation == 0 || int(sid.index) >= len(g_registry.storages) {
		return nil, false
	}
	entry := &g_registry.storages[sid.index]
	if !entry.alive || entry.generation != sid.generation {
		return nil, false
	}
	return entry, true
}

register_tensor :: proc(
	storage: Storage_Id,
	shape: []i64,
	strides: []i64,
	dtype: DType,
	device: Device,
	backend: Backend_Kind,
	requires_grad: bool,
	is_leaf: bool,
	offset: i64 = 0,
) -> Tensor_Id {
	shape_copy := make([]i64, len(shape))
	copy(shape_copy, shape)
	strides_copy := make([]i64, len(strides))
	copy(strides_copy, strides)
	if cap(g_registry.tensors) == 0 {
		reserve(&g_registry.tensors, 65536)
	}
	if cap(g_registry.storages) == 0 {
		reserve(&g_registry.storages, 65536)
	}

	for &entry, i in g_registry.tensors {
		if !entry.alive {
			entry.generation += 1
			if entry.generation == 0 {
				entry.generation = 1
			}
			entry.alive = true
			entry.ref_count = 1
			entry.storage = storage
			entry.offset = offset
			entry.shape = shape_copy
			entry.strides = strides_copy
			entry.dtype = dtype
			entry.device = device
			entry.backend = backend
			entry.requires_grad = requires_grad
			entry.retains_grad = false
			entry.is_leaf = is_leaf
			entry.grad_id = Tensor_Id{}
			entry.grad_node = nil
			return Tensor_Id{index = u32(i), generation = entry.generation}
		}
	}
	idx := u32(len(g_registry.tensors))
	append(&g_registry.tensors, Tensor_Entry{
		generation    = 1,
		alive         = true,
		ref_count     = 1,
		storage       = storage,
		offset        = offset,
		shape         = shape_copy,
		strides       = strides_copy,
		dtype         = dtype,
		device        = device,
		backend       = backend,
		requires_grad = requires_grad,
		retains_grad  = false,
		is_leaf       = is_leaf,
		grad_id       = Tensor_Id{},
		grad_node     = nil,
	})
	return Tensor_Id{index = idx, generation = 1}
}

get_tensor :: proc(id: Tensor_Id) -> (^Tensor_Entry, bool) {
	if id.generation == 0 || int(id.index) >= len(g_registry.tensors) {
		return nil, false
	}
	entry := &g_registry.tensors[id.index]
	if !entry.alive || entry.generation != id.generation {
		return nil, false
	}
	return entry, true
}

retain_tensor :: proc(id: Tensor_Id) -> (Tensor_Id, bool) {
	entry, ok := get_tensor(id)
	if !ok {
		return Tensor_Id{}, false
	}
	entry.ref_count += 1
	return id, true
}

release_tensor :: proc(id: ^Tensor_Id) {
	if id == nil {
		return
	}
	entry, ok := get_tensor(id^)
	id^ = Tensor_Id{}
	if !ok {
		return
	}
	entry.ref_count -= 1
	if entry.ref_count <= 0 {
		if entry.grad_node != nil {
			release_grad_node(&entry.grad_node)
		}
		if entry.grad_id.generation != 0 {
			gid := entry.grad_id
			entry.grad_id = Tensor_Id{}
			release_tensor(&gid)
		}
		release_storage(entry.storage)
		delete(entry.shape)
		delete(entry.strides)
		entry.shape = nil
		entry.strides = nil
		entry.alive = false
		entry.generation += 1
	}
}

is_contiguous_layout :: proc(shape, strides: []i64) -> bool {
	if len(shape) == 0 {
		return true
	}
	expected: i64 = 1
	for i := len(shape) - 1; i >= 0; i -= 1 {
		if shape[i] == 0 {
			return true
		}
		if shape[i] != 1 && strides[i] != expected {
			return false
		}
		expected *= shape[i]
	}
	return true
}

registry_live_counts :: proc() -> (tensors: int, storages: int) {
	for entry in g_registry.tensors {
		if entry.alive {
			tensors += 1
		}
	}
	for entry in g_registry.storages {
		if entry.alive {
			storages += 1
		}
	}
	return tensors, storages
}

registry_shutdown :: proc() {
	delete(g_registry.tensors)
	delete(g_registry.storages)
	g_registry.tensors = nil
	g_registry.storages = nil
}

@(private = "file")
_keep_math_import :: proc() {
	_ = math.abs(-1.0)
}
