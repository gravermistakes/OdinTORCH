// Native registry pointer-stability and memory diagnostics probe.
// Compiled WITHOUT LibTorch or Futhark.
package main

import "core:fmt"
import "core:mem"
import "core:os"
import "odintorch:core"

check :: proc(cond: bool, msg: string) {
	if !cond {
		fmt.eprintln("REGISTRY_CHECK_FAILED:", msg)
		os.exit(1)
	}
}

obs_i :: proc(name: string, value: i64) {
	fmt.printfln("OBS %s %d", name, value)
}

main :: proc() {
	track: mem.Tracking_Allocator
	mem.tracking_allocator_init(&track, context.allocator, context.allocator)
	defer mem.tracking_allocator_destroy(&track)
	context.allocator = mem.tracking_allocator(&track)
	baseline_bytes := track.current_memory_allocated

	check(core.registry_configure_initial_capacities(3, 2), "configure small initial capacities")
	check(!core.registry_configure_initial_capacities(4, 4), "configuration locked after use begins")

	first, ferr := core.create_zeros(.Native_CPU, []i64{2}, .F64)
	if ferr != "" { check(false, "first tensor created") }
	check(first.generation != 0, "first tensor created")
	first_entry, ok := core.get_tensor(first)
	check(ok, "first tensor entry")
	first_storage, ok_s := core.get_storage(first_entry.storage)
	check(ok_s, "first storage entry")
	first_entry_ptr := first_entry
	first_storage_ptr := first_storage
	first_shape := first_entry.shape[0]
	first_numel := first_storage.numel

	ids := make([dynamic]core.Tensor_Id, 0, 128)
	append(&ids, first)
	for i in 0 ..< 120 {
		tid, terr := core.create_zeros(.Native_CPU, []i64{i64(i % 5) + 1}, .F32)
		if terr != "" { check(false, "tensor created during growth") }
		check(tid.generation != 0, "tensor created during growth")
		append(&ids, tid)
	}

	recheck, ok_re := core.get_tensor(first)
	check(ok_re && recheck == first_entry_ptr, "tensor entry pointer stable across growth")
	check(recheck.shape[0] == first_shape, "tensor entry value survives growth")
	recheck_storage, ok_rs := core.get_storage(recheck.storage)
	check(ok_rs && recheck_storage == first_storage_ptr, "storage entry pointer stable across growth")
	check(recheck_storage.numel == first_numel, "storage entry value survives growth")

	stats := core.registry_memory_stats()
	check(stats.tensor_chunks >= 34, "tensor chunks grew under small capacity")
	check(stats.storage_chunks >= 61, "storage chunks grew under small capacity")
	check(stats.tensor_capacity >= len(ids), "tensor capacity covers live entries")
	check(stats.storage_capacity >= len(ids), "storage capacity covers live entries")
	check(stats.tensor_alloc_bytes > 0 && stats.storage_alloc_bytes > 0, "native memory diagnostics non-zero")
	check(stats.tensor_live == len(ids) && stats.storage_live == len(ids), "live counts match")

	obs_i("ptr_stable", 1)
	obs_i("tensor_chunks", i64(stats.tensor_chunks))
	obs_i("storage_chunks", i64(stats.storage_chunks))
	obs_i("tensor_capacity", i64(stats.tensor_capacity))
	obs_i("storage_capacity", i64(stats.storage_capacity))
	obs_i("tensor_live", i64(stats.tensor_live))
	obs_i("storage_live", i64(stats.storage_live))
	obs_i("tensor_alloc_bytes", i64(stats.tensor_alloc_bytes))
	obs_i("storage_alloc_bytes", i64(stats.storage_alloc_bytes))

	for &tid in ids {
		core.release_tensor(&tid)
	}
	delete(ids)
	live_t, live_s := core.registry_live_counts()
	check(live_t == 0 && live_s == 0, "all entries released")
	core.registry_shutdown()

	after := core.registry_memory_stats()
	check(after.tensor_chunks == 0 && after.storage_chunks == 0, "chunks released on shutdown")
	check(track.current_memory_allocated == baseline_bytes, "all native registry memory returned")
	check(len(track.bad_free_array) == 0, "no bad frees")
	obs_i("chunks_released", 1)
	obs_i("bad_frees", i64(len(track.bad_free_array)))
	obs_i("memory_returned", 1 if track.current_memory_allocated == baseline_bytes else 0)

	fmt.println("REGISTRY_PROBE_OK")
}
