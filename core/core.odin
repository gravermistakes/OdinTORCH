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

REGISTRY_DEFAULT_CHUNK_SIZE :: 256
REGISTRY_MAX_CHUNK_SIZE :: 65536

Tensor_Chunk :: struct {
	entries: []Tensor_Entry,
}

Storage_Chunk :: struct {
	entries: []Storage_Entry,
}

Registry :: struct {
	tensor_chunks:       [dynamic]^Tensor_Chunk,
	storage_chunks:      [dynamic]^Storage_Chunk,
	tensor_free:         [dynamic]u32,
	storage_free:        [dynamic]u32,
	tensor_count:        int,
	storage_count:       int,
	tensor_chunk_size:   int,
	storage_chunk_size:  int,
	tensor_generation:   u64,
	storage_generation:  u64,
	configured:          bool,
}

Registry_Memory_Stats :: struct {
	tensor_chunks:       int,
	storage_chunks:      int,
	tensor_capacity:     int,
	storage_capacity:    int,
	tensor_used:         int,
	storage_used:        int,
	tensor_alloc_bytes:  int,
	storage_alloc_bytes: int,
	tensor_live:         int,
	storage_live:        int,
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
//
// Entries live in fixed-size heap-allocated chunks. Growing the registry adds
// chunks and never reallocates existing entry memory, so pointers returned by
// get_tensor/get_storage stay valid until their own slot is released.

@(private = "file")
registry_chunk_size :: proc(registry_size: ^int) -> int {
	if registry_size^ <= 0 {
		registry_size^ = REGISTRY_DEFAULT_CHUNK_SIZE
	}
	return registry_size^
}

// Generations come from a monotonic registry serial that survives shutdown, so
// a handle from an earlier registry epoch can never alias a new entry even if
// slot indices are reused after reinitialization.
@(private = "file")
next_registry_generation :: proc(counter: ^u64) -> u64 {
	counter^ += 1
	if counter^ == 0 {
		counter^ = 1
	}
	return counter^
}

@(private = "file")
tensor_entry_at :: proc(index: u32) -> ^Tensor_Entry {
	chunk_size := registry_chunk_size(&g_registry.tensor_chunk_size)
	chunk := int(index) / chunk_size
	offset := int(index) % chunk_size
	return &g_registry.tensor_chunks[chunk].entries[offset]
}

@(private = "file")
storage_entry_at :: proc(index: u32) -> ^Storage_Entry {
	chunk_size := registry_chunk_size(&g_registry.storage_chunk_size)
	chunk := int(index) / chunk_size
	offset := int(index) % chunk_size
	return &g_registry.storage_chunks[chunk].entries[offset]
}

@(private = "file")
allocate_tensor_slot :: proc() -> u32 {
	chunk_size := registry_chunk_size(&g_registry.tensor_chunk_size)
	if len(g_registry.tensor_free) > 0 {
		return pop(&g_registry.tensor_free)
	}
	idx := u32(g_registry.tensor_count)
	needed_chunks := int(idx) / chunk_size + 1
	for len(g_registry.tensor_chunks) < needed_chunks {
		chunk := new(Tensor_Chunk)
		chunk.entries = make([]Tensor_Entry, chunk_size)
		append(&g_registry.tensor_chunks, chunk)
	}
	g_registry.tensor_count += 1
	return idx
}

@(private = "file")
allocate_storage_slot :: proc() -> u32 {
	chunk_size := registry_chunk_size(&g_registry.storage_chunk_size)
	if len(g_registry.storage_free) > 0 {
		return pop(&g_registry.storage_free)
	}
	idx := u32(g_registry.storage_count)
	needed_chunks := int(idx) / chunk_size + 1
	for len(g_registry.storage_chunks) < needed_chunks {
		chunk := new(Storage_Chunk)
		chunk.entries = make([]Storage_Entry, chunk_size)
		append(&g_registry.storage_chunks, chunk)
	}
	g_registry.storage_count += 1
	return idx
}

registry_configure_initial_capacities :: proc(tensor_capacity, storage_capacity: int) -> bool {
	if tensor_capacity <= 0 || storage_capacity <= 0 {
		return false
	}
	if tensor_capacity > REGISTRY_MAX_CHUNK_SIZE || storage_capacity > REGISTRY_MAX_CHUNK_SIZE {
		return false
	}
	if g_registry.configured || len(g_registry.tensor_chunks) != 0 || len(g_registry.storage_chunks) != 0 ||
	   g_registry.tensor_count != 0 || g_registry.storage_count != 0 {
		return false
	}
	g_registry.tensor_chunk_size = tensor_capacity
	g_registry.storage_chunk_size = storage_capacity
	g_registry.configured = true
	return true
}

alloc_storage :: proc(
	backend: Backend_Kind,
	dtype: DType,
	device: Device,
	numel: i64,
	raw_bytes: []u8 = nil,
	native_handle: rawptr = nil,
	release_native: proc(h: rawptr) = nil,
) -> Storage_Id {
	idx := allocate_storage_slot()
	entry := storage_entry_at(idx)
	entry.generation = next_registry_generation(&g_registry.storage_generation)
	entry.alive = true
	entry.ref_count = 1
	entry.backend = backend
	entry.dtype = dtype
	entry.device = device
	entry.numel = numel
	entry.raw_bytes = raw_bytes
	entry.native_handle = native_handle
	entry.release_native = release_native
	return Storage_Id{index = idx, generation = entry.generation}
}

retain_storage :: proc(sid: Storage_Id) -> bool {
	entry, ok := get_storage(sid)
	if !ok {
		return false
	}
	entry.ref_count += 1
	return true
}

release_storage :: proc(sid: Storage_Id) {
	if sid.generation == 0 || int(sid.index) >= g_registry.storage_count {
		return
	}
	entry := storage_entry_at(sid.index)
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
		entry.generation = next_registry_generation(&g_registry.storage_generation)
		append(&g_registry.storage_free, sid.index)
	}
}

get_storage :: proc(sid: Storage_Id) -> (^Storage_Entry, bool) {
	if sid.generation == 0 || int(sid.index) >= g_registry.storage_count {
		return nil, false
	}
	entry := storage_entry_at(sid.index)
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

	idx := allocate_tensor_slot()
	entry := tensor_entry_at(idx)
	entry.generation = next_registry_generation(&g_registry.tensor_generation)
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
	return Tensor_Id{index = idx, generation = entry.generation}
}

get_tensor :: proc(id: Tensor_Id) -> (^Tensor_Entry, bool) {
	if id.generation == 0 || int(id.index) >= g_registry.tensor_count {
		return nil, false
	}
	entry := tensor_entry_at(id.index)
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
	idx := id^.index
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
		entry.generation = next_registry_generation(&g_registry.tensor_generation)
		append(&g_registry.tensor_free, idx)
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
	for chunk in g_registry.tensor_chunks {
		for entry in chunk.entries {
			if entry.alive {
				tensors += 1
			}
		}
	}
	for chunk in g_registry.storage_chunks {
		for entry in chunk.entries {
			if entry.alive {
				storages += 1
			}
		}
	}
	return tensors, storages
}

registry_memory_stats :: proc() -> Registry_Memory_Stats {
	stats := Registry_Memory_Stats{}
	tensor_chunk_size := registry_chunk_size(&g_registry.tensor_chunk_size)
	storage_chunk_size := registry_chunk_size(&g_registry.storage_chunk_size)
	stats.tensor_chunks = len(g_registry.tensor_chunks)
	stats.storage_chunks = len(g_registry.storage_chunks)
	stats.tensor_capacity = stats.tensor_chunks * tensor_chunk_size
	stats.storage_capacity = stats.storage_chunks * storage_chunk_size
	stats.tensor_used = g_registry.tensor_count
	stats.storage_used = g_registry.storage_count
	stats.tensor_alloc_bytes = stats.tensor_chunks * (size_of(Tensor_Chunk) + size_of(Tensor_Entry) * tensor_chunk_size)
	stats.storage_alloc_bytes = stats.storage_chunks * (size_of(Storage_Chunk) + size_of(Storage_Entry) * storage_chunk_size)
	stats.tensor_live, stats.storage_live = registry_live_counts()
	return stats
}

// Release every remaining live resource before freeing registry chunks. This
// intentionally works even when callers still hold graph references: repeated
// release_tensor calls consume graph-held references and unlink nodes until all
// tensors are gone, then orphan storages are released. Registry generation
// serials survive shutdown so stale handles remain invalid after reinit.
registry_shutdown :: proc() {
	tensor_generation := g_registry.tensor_generation
	storage_generation := g_registry.storage_generation

	for {
		found := false
		tid: Tensor_Id
		chunk_size := registry_chunk_size(&g_registry.tensor_chunk_size)
		find_tensor: for chunk, ci in g_registry.tensor_chunks {
			for &entry, ei in chunk.entries {
				if entry.alive {
					tid = Tensor_Id{index = u32(ci * chunk_size + ei), generation = entry.generation}
					found = true
					break find_tensor
				}
			}
		}
		if !found {
			break
		}
		release_tensor(&tid)
	}

	for {
		found := false
		sid: Storage_Id
		chunk_size := registry_chunk_size(&g_registry.storage_chunk_size)
		find_storage: for chunk, ci in g_registry.storage_chunks {
			for &entry, ei in chunk.entries {
				if entry.alive {
					sid = Storage_Id{index = u32(ci * chunk_size + ei), generation = entry.generation}
					found = true
					break find_storage
				}
			}
		}
		if !found {
			break
		}
		release_storage(sid)
	}

	for chunk in g_registry.tensor_chunks {
		delete(chunk.entries)
		free(chunk)
	}
	for chunk in g_registry.storage_chunks {
		delete(chunk.entries)
		free(chunk)
	}
	delete(g_registry.tensor_chunks)
	delete(g_registry.storage_chunks)
	delete(g_registry.tensor_free)
	delete(g_registry.storage_free)
	g_registry = Registry{
		tensor_generation = tensor_generation,
		storage_generation = storage_generation,
	}
}

@(private = "file")
_keep_math_import :: proc() {
	_ = math.abs(-1.0)
}
