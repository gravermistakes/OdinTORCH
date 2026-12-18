// Odin bindings for the Futhark-generated kernel library in kernels/.
//
// Every supported Futhark kernel execution path runs inside a disposable
// worker process. A native allocation failure, abort, or crash in the worker
// becomes a recoverable Odin error string in the parent (free with delete).
// Normal procedures panic with that contained error; try_* procedures return
// it directly. Tensor adapters use the same Odin-owned autograd nodes as the
// native and LibTorch providers, so Futhark operations differentiate through
// Odin rather than a provider autograd engine.
package futhark

import "core:c"
import "core:c/libc"
import "core:fmt"
import "core:mem"
import "core:os"
import "core:strconv"
import "core:strings"
import "core:sys/posix"
import "core:time"
import "odintorch:core"
import "odintorch:torch"

Futhark_Config_Handle :: struct {}
Futhark_Context_Handle :: struct {}
Futhark_Array_Handle :: struct {}

foreign import kernels "system:odintorch_kernels"

@(default_calling_convention = "c")
foreign kernels {
	futhark_context_config_new :: proc() -> ^Futhark_Config_Handle ---
	futhark_context_config_free :: proc(cfg: ^Futhark_Config_Handle) ---
	futhark_context_new :: proc(cfg: ^Futhark_Config_Handle) -> ^Futhark_Context_Handle ---
	futhark_context_free :: proc(ctx: ^Futhark_Context_Handle) ---
	futhark_context_sync :: proc(ctx: ^Futhark_Context_Handle) -> c.int ---
	futhark_context_get_error :: proc(ctx: ^Futhark_Context_Handle) -> cstring ---

	futhark_new_f32_1d :: proc(ctx: ^Futhark_Context_Handle, data: [^]f32, dim0: i64) -> ^Futhark_Array_Handle ---
	futhark_free_f32_1d :: proc(ctx: ^Futhark_Context_Handle, arr: ^Futhark_Array_Handle) -> c.int ---
	futhark_values_f32_1d :: proc(ctx: ^Futhark_Context_Handle, arr: ^Futhark_Array_Handle, data: [^]f32) -> c.int ---

	futhark_new_f32_2d :: proc(ctx: ^Futhark_Context_Handle, data: [^]f32, dim0: i64, dim1: i64) -> ^Futhark_Array_Handle ---
	futhark_free_f32_2d :: proc(ctx: ^Futhark_Context_Handle, arr: ^Futhark_Array_Handle) -> c.int ---
	futhark_values_f32_2d :: proc(ctx: ^Futhark_Context_Handle, arr: ^Futhark_Array_Handle, data: [^]f32) -> c.int ---

	// Generated entry points for kernels/vector_ops.fut.
	futhark_entry_vector_add :: proc(ctx: ^Futhark_Context_Handle, out: ^^Futhark_Array_Handle, n: i64, xs: ^Futhark_Array_Handle, ys: ^Futhark_Array_Handle) -> c.int ---
	futhark_entry_saxpy :: proc(ctx: ^Futhark_Context_Handle, out: ^^Futhark_Array_Handle, alpha: f32, n: i64, xs: ^Futhark_Array_Handle, ys: ^Futhark_Array_Handle) -> c.int ---
	futhark_entry_row_sum :: proc(ctx: ^Futhark_Context_Handle, out: ^^Futhark_Array_Handle, m: i64, n: i64, xss: ^Futhark_Array_Handle) -> c.int ---
	futhark_entry_matmul_f32 :: proc(ctx: ^Futhark_Context_Handle, out: ^^Futhark_Array_Handle, m: i64, k: i64, n: i64, a: ^Futhark_Array_Handle, b: ^Futhark_Array_Handle) -> c.int ---
}

// Futhark is a computational kernel provider, not a tensor-storage provider.
// Its capabilities describe the kernel contract and containment guarantee.
Futhark_Capabilities :: core.Kernel_Capabilities

capabilities :: proc "contextless" () -> core.Kernel_Capabilities {
	return core.Kernel_Capabilities{
		name = "Futhark 0.30.1 isolated F32 kernels",
		provider_id = "futhark",
		supports_f32 = true,
		supports_f64 = false,
		supports_i64 = false,
		supports_i32 = false,
		supports_elementwise = true,
		supports_scalar = true,
		supports_matmul = true,
		supports_reductions = true,
		supports_grad = true,
		failure_isolation = true,
		supports_vector_add = true,
		supports_saxpy = true,
		supports_row_sum = true,
	}
}

futhark_kernel_ops :: proc "contextless" () -> core.Kernel_Provider_Ops {
	return core.Kernel_Provider_Ops{
		provider_id = "futhark",
		capabilities = capabilities,
		execute = futhark_execute_kernel,
	}
}

@(init)
init_futhark_kernel_provider :: proc "contextless" () {
	_ = core.register_kernel_provider(futhark_kernel_ops())
}

// Context owns a Futhark runtime context and its config. Zero value is
// invalid. Futhark 0.30.1 keeps a pointer to the config for the lifetime of
// the context (its config_free asserts !cfg->in_use), so both are owned here.
// Isolated kernels create and destroy their own worker-local context.
Context :: struct {
	handle: ^Futhark_Context_Handle,
	config: ^Futhark_Config_Handle,
}

create_context :: proc() -> Context {
	config := futhark_context_config_new()
	if config == nil {
		panic("Futhark: failed to allocate a context config")
	}
	context_handle := futhark_context_new(config)
	if context_handle == nil {
		futhark_context_config_free(config)
		panic("Futhark: failed to create a context")
	}
	return Context{handle = context_handle, config = config}
}

destroy_context :: proc(ctx: ^Context) {
	if ctx == nil || ctx.handle == nil {
		return
	}
	futhark_context_free(ctx.handle)
	ctx.handle = nil
	if ctx.config != nil {
		futhark_context_config_free(ctx.config)
		ctx.config = nil
	}
}

@(private = "file")
report_error :: proc(ctx: ^Futhark_Context_Handle, status: c.int) -> ! {
	if ctx != nil {
		if raw_message := futhark_context_get_error(ctx); raw_message != nil {
			message := fmt.aprintf("Futhark: %s (status %d)", string(raw_message), int(status))
			libc.free(rawptr(raw_message))
			panic(message)
		}
	}
	panic(fmt.aprintf("Futhark: kernel failed with status %d and no error message", int(status)))
}

@(private = "file")
check_status :: proc(ctx: ^Futhark_Context_Handle, status: c.int) {
	if status != 0 {
		report_error(ctx, status)
	}
}

@(private = "file")
new_f32_array :: proc(ctx: ^Futhark_Context_Handle, data: []f32) -> ^Futhark_Array_Handle {
	handle := futhark_new_f32_1d(ctx, raw_data(data), i64(len(data)))
	if handle == nil {
		report_error(ctx, -1)
	}
	return handle
}

@(private = "file")
new_f32_2d_array :: proc(ctx: ^Futhark_Context_Handle, data: []f32, rows, cols: i64) -> ^Futhark_Array_Handle {
	handle := futhark_new_f32_2d(ctx, raw_data(data), rows, cols)
	if handle == nil {
		report_error(ctx, -1)
	}
	return handle
}

@(private = "file")
matrix_count :: proc(rows, cols: i64) -> int {
	if rows < 0 || cols < 0 {
		panic("Futhark: matrix dimensions must be non-negative")
	}
	if cols != 0 && rows > i64(max(int) / size_of(f32)) / cols {
		panic("Futhark: matrix byte size overflows int")
	}
	return int(rows * cols)
}

@(private = "file")
make_result :: proc(count: int) -> []f32 {
	result, err := make([]f32, count, context.allocator)
	if err != nil || len(result) != count {
		panic("Futhark: failed to allocate the result slice")
	}
	return result
}

// Kernel jobs -----------------------------------------------------------------

@(private = "file")
Kernel_Kind :: enum {
	Vector_Add,
	Saxpy,
	Row_Sum,
	Matmul,
}

@(private = "file")
Kernel_Job :: struct {
	kind:  Kernel_Kind,
	a:     []f32,
	b:     []f32,
	alpha: f32,
	m:     i64,
	k:     i64,
	n:     i64,
}

@(private = "file")
run_kernel :: proc(ctx: ^Futhark_Context_Handle, job: Kernel_Job) -> []f32 {
	switch job.kind {
	case .Vector_Add:
		n := len(job.a)
		result := make_result(n)
		if n == 0 {
			return result
		}
		xs := new_f32_array(ctx, job.a)
		defer _ = futhark_free_f32_1d(ctx, xs)
		ys := new_f32_array(ctx, job.b)
		defer _ = futhark_free_f32_1d(ctx, ys)
		out: ^Futhark_Array_Handle = nil
		check_status(ctx, futhark_entry_vector_add(ctx, &out, i64(n), xs, ys))
		if out == nil {
			report_error(ctx, -1)
		}
		defer _ = futhark_free_f32_1d(ctx, out)
		check_status(ctx, futhark_context_sync(ctx))
		check_status(ctx, futhark_values_f32_1d(ctx, out, raw_data(result)))
		return result
	case .Saxpy:
		n := len(job.a)
		result := make_result(n)
		if n == 0 {
			return result
		}
		xs := new_f32_array(ctx, job.a)
		defer _ = futhark_free_f32_1d(ctx, xs)
		ys := new_f32_array(ctx, job.b)
		defer _ = futhark_free_f32_1d(ctx, ys)
		out: ^Futhark_Array_Handle = nil
		check_status(ctx, futhark_entry_saxpy(ctx, &out, job.alpha, i64(n), xs, ys))
		if out == nil {
			report_error(ctx, -1)
		}
		defer _ = futhark_free_f32_1d(ctx, out)
		check_status(ctx, futhark_context_sync(ctx))
		check_status(ctx, futhark_values_f32_1d(ctx, out, raw_data(result)))
		return result
	case .Row_Sum:
		m := job.m
		n := job.n
		result := make_result(matrix_count(m, 1))
		if m == 0 || n == 0 {
			return result
		}
		xss := new_f32_2d_array(ctx, job.a, m, n)
		defer _ = futhark_free_f32_2d(ctx, xss)
		out: ^Futhark_Array_Handle = nil
		check_status(ctx, futhark_entry_row_sum(ctx, &out, m, n, xss))
		if out == nil {
			report_error(ctx, -1)
		}
		defer _ = futhark_free_f32_1d(ctx, out)
		check_status(ctx, futhark_context_sync(ctx))
		check_status(ctx, futhark_values_f32_1d(ctx, out, raw_data(result)))
		return result
	case .Matmul:
		m := job.m
		k := job.k
		n := job.n
		result := make_result(matrix_count(m, n))
		if m == 0 || k == 0 || n == 0 {
			return result
		}
		fa := new_f32_2d_array(ctx, job.a, m, k)
		defer _ = futhark_free_f32_2d(ctx, fa)
		fb := new_f32_2d_array(ctx, job.b, k, n)
		defer _ = futhark_free_f32_2d(ctx, fb)
		out: ^Futhark_Array_Handle = nil
		check_status(ctx, futhark_entry_matmul_f32(ctx, &out, m, k, n, fa, fb))
		if out == nil {
			report_error(ctx, -1)
		}
		defer _ = futhark_free_f32_2d(ctx, out)
		check_status(ctx, futhark_context_sync(ctx))
		check_status(ctx, futhark_values_f32_2d(ctx, out, raw_data(result)))
		return result
	}
	return nil
}

@(private = "file")
job_expected_len :: proc(job: Kernel_Job) -> int {
	switch job.kind {
	case .Vector_Add, .Saxpy:
		return len(job.a)
	case .Row_Sum:
		return matrix_count(job.m, 1)
	case .Matmul:
		return matrix_count(job.m, job.n)
	}
	return 0
}

@(private = "file")
validate_job :: proc(job: Kernel_Job) -> string {
	switch job.kind {
	case .Vector_Add:
		if len(job.a) != len(job.b) {
			return strings.clone("Futhark vector_add: input lengths differ")
		}
	case .Saxpy:
		if len(job.a) != len(job.b) {
			return strings.clone("Futhark saxpy: input lengths differ")
		}
	case .Row_Sum:
		if job.m < 0 || job.n < 0 {
			return strings.clone("Futhark row_sum_2d: dimensions must be non-negative")
		}
		expected: i64 = 0
		if job.m != 0 && job.n > i64(max(int) / size_of(f32)) / job.m {
			return strings.clone("Futhark row_sum_2d: matrix byte size overflows int")
		}
		expected = job.m * job.n
		if i64(len(job.a)) != expected {
			return strings.clone("Futhark row_sum_2d: data length does not match m * n")
		}
	case .Matmul:
		if job.m < 0 || job.k < 0 || job.n < 0 {
			return strings.clone("Futhark matmul_2d: dimensions must be non-negative")
		}
		a_count: i64 = 0
		b_count: i64 = 0
		out_count: i64 = 0
		if job.m != 0 && job.k > i64(max(int) / size_of(f32)) / job.m {
			return strings.clone("Futhark matmul_2d: input byte size overflows int")
		}
		if job.k != 0 && job.n > i64(max(int) / size_of(f32)) / job.k {
			return strings.clone("Futhark matmul_2d: input byte size overflows int")
		}
		if job.m != 0 && job.n > i64(max(int) / size_of(f32)) / job.m {
			return strings.clone("Futhark matmul_2d: output byte size overflows int")
		}
		a_count = job.m * job.k
		b_count = job.k * job.n
		out_count = job.m * job.n
		_ = out_count
		if i64(len(job.a)) != a_count || i64(len(job.b)) != b_count {
			return strings.clone("Futhark matmul_2d: input lengths do not match dimensions")
		}
	}
	return ""
}

// Process containment ---------------------------------------------------------
//
// Kernels run in an independently spawned worker executable. The parent talks
// to it over bounded, non-blocking pipes with a monotonic deadline, checks all
// waitpid results, kills and reaps the worker on timeout or failure, and closes
// every pipe endpoint deterministically. No fork() occurs in a multithreaded
// parent process.

WORKER_PROTOCOL_MAGIC :: u32(0x4f544657) // "OTFW"
WORKER_PROTOCOL_VERSION :: u32(1)
REQUEST_HEADER_SIZE :: 64
RESPONSE_HEADER_SIZE :: 32
MAX_WORKER_MESSAGE :: 4096
DEFAULT_WORKER_TIMEOUT_MS :: 10000
MAX_WORKER_TIMEOUT_MS :: 600000

@(private = "file")
Foreign_Spawn_File_Actions :: struct #align(8) {
	_opaque: [256]u8,
}

foreign import spawn_libc "system:c"

@(default_calling_convention = "c")
foreign spawn_libc {
	posix_spawn_file_actions_init :: proc(actions: ^Foreign_Spawn_File_Actions) -> c.int ---
	posix_spawn_file_actions_destroy :: proc(actions: ^Foreign_Spawn_File_Actions) -> c.int ---
	posix_spawn_file_actions_adddup2 :: proc(actions: ^Foreign_Spawn_File_Actions, fd: c.int, newfd: c.int) -> c.int ---
	posix_spawn_file_actions_addclose :: proc(actions: ^Foreign_Spawn_File_Actions, fd: c.int) -> c.int ---
}

@(private = "file")
put_u32_le :: proc(buf: []u8, off: int, v: u32) {
	buf[off] = u8(v)
	buf[off + 1] = u8(v >> 8)
	buf[off + 2] = u8(v >> 16)
	buf[off + 3] = u8(v >> 24)
}

@(private = "file")
put_i64_le :: proc(buf: []u8, off: int, v: i64) {
	u := u64(v)
	for i in 0 ..< 8 {
		buf[off + i] = u8(u >> uint(8 * i))
	}
}

@(private = "file")
put_f32_le :: proc(buf: []u8, off: int, v: f32) {
	put_u32_le(buf, off, transmute(u32)v)
}

@(private = "file")
get_u32_le :: proc(buf: []u8, off: int) -> u32 {
	return u32(buf[off]) | (u32(buf[off + 1]) << 8) | (u32(buf[off + 2]) << 16) | (u32(buf[off + 3]) << 24)
}

@(private = "file")
get_i64_le :: proc(buf: []u8, off: int) -> i64 {
	u: u64 = 0
	for i in 0 ..< 8 {
		u |= u64(buf[off + i]) << uint(8 * i)
	}
	return i64(u)
}

@(private = "file")
get_f32_le :: proc(buf: []u8, off: int) -> f32 {
	return transmute(f32)get_u32_le(buf, off)
}

@(private = "file")
kernel_kind_id :: proc(kind: Kernel_Kind) -> u32 {
	switch kind {
	case .Vector_Add: return 1
	case .Saxpy:      return 2
	case .Row_Sum:    return 3
	case .Matmul:     return 4
	}
	return 0
}

@(private = "file")
kernel_kind_from_id :: proc(id: u32) -> (Kernel_Kind, bool) {
	switch id {
	case 1: return .Vector_Add, true
	case 2: return .Saxpy, true
	case 3: return .Row_Sum, true
	case 4: return .Matmul, true
	}
	return .Vector_Add, false
}

@(private = "file")
job_dims :: proc(job: Kernel_Job) -> (dim_a, dim_b, dim_c: i64) {
	switch job.kind {
	case .Vector_Add, .Saxpy:
		return i64(len(job.a)), 0, 0
	case .Row_Sum:
		return job.m, job.n, 0
	case .Matmul:
		return job.m, job.k, job.n
	}
	return 0, 0, 0
}

@(private = "file")
worker_job_counts :: proc(kind: Kernel_Kind, dim_a, dim_b, dim_c: i64) -> (in_count, out_count: i64, ok: bool) {
	max_elems := i64(max(int) / size_of(f32))
	if dim_a < 0 || dim_b < 0 || dim_c < 0 {
		return 0, 0, false
	}
	switch kind {
	case .Vector_Add, .Saxpy:
		if dim_a > max_elems / 2 {
			return 0, 0, false
		}
		return dim_a * 2, dim_a, true
	case .Row_Sum:
		if dim_a != 0 && dim_b > max_elems / dim_a {
			return 0, 0, false
		}
		return dim_a * dim_b, dim_a, true
	case .Matmul:
		if dim_a != 0 && dim_b > max_elems / dim_a {
			return 0, 0, false
		}
		if dim_b != 0 && dim_c > max_elems / dim_b {
			return 0, 0, false
		}
		if dim_a != 0 && dim_c > max_elems / dim_a {
			return 0, 0, false
		}
		return dim_a * dim_b + dim_b * dim_c, dim_a * dim_c, true
	}
	return 0, 0, false
}

@(private = "file")
worker_timeout_ms :: proc() -> (int, string) {
	buf: [64]u8
	value, err := os.lookup_env(buf[:], "OT_FUTHARK_TIMEOUT_MS")
	if len(value) == 0 {
		return DEFAULT_WORKER_TIMEOUT_MS, ""
	}
	if err != nil {
		return 0, strings.clone("Futhark: invalid OT_FUTHARK_TIMEOUT_MS (expected 1..600000)")
	}
	parsed, ok := strconv.parse_i64_of_base(value, 10)
	if !ok || parsed <= 0 || parsed > MAX_WORKER_TIMEOUT_MS {
		return 0, strings.clone("Futhark: invalid OT_FUTHARK_TIMEOUT_MS (expected 1..600000)")
	}
	return int(parsed), ""
}

@(private = "file")
discover_worker :: proc() -> (string, string) {
	buf: [1024]u8
	if value, err := os.lookup_env(buf[:], "ODINTORCH_FUTHARK_WORKER"); err == nil && len(value) > 0 {
		return strings.clone(value), ""
	}
	dir, derr := os.get_executable_directory(context.allocator)
	if derr == nil {
		joined, jerr := os.join_path({dir, "odintorch_futhark_worker"}, context.allocator)
		delete(dir)
		if jerr == nil {
			if os.is_file(joined) {
				return joined, ""
			}
			delete(joined)
		}
	} else {
		delete(dir)
	}
	fallback := "build/bin/odintorch_futhark_worker"
	if os.is_file(fallback) {
		return strings.clone(fallback), ""
	}
	return "", strings.clone("Futhark: containment worker executable not found (set ODINTORCH_FUTHARK_WORKER)")
}

@(private = "file")
close_if_open :: proc(fd: ^posix.FD) {
	if fd^ >= 0 {
		_ = posix.close(fd^)
		fd^ = posix.FD(-1)
	}
}

@(private = "file")
ensure_sigpipe_ignored :: proc() {
	// A worker may close its request pipe while the parent is transmitting.
	// Ignore SIGPIPE before any write so the parent receives EPIPE instead of
	// being terminated. Request paths also poll before writing.
	_ = posix.signal(.SIGPIPE, auto_cast posix.SIG_IGN)
}

@(private = "file")
set_cloexec :: proc(fd: posix.FD) -> string {
	flags := posix.fcntl(fd, .GETFD)
	if flags < 0 {
		return fmt.aprintf("Futhark: isolated worker fcntl(GETFD) failed (errno %d)", int(posix.get_errno()))
	}
	if posix.fcntl(fd, .SETFD, flags | i32(posix.FD_CLOEXEC)) < 0 {
		return fmt.aprintf("Futhark: isolated worker fcntl(SETFD) failed (errno %d)", int(posix.get_errno()))
	}
	return ""
}

@(private = "file")
free_cstring :: proc(c: cstring) {
	if c != nil {
		free(rawptr(c))
	}
}

@(private = "file")
spawn_worker :: proc(path: string, req_fds, resp_fds: [2]posix.FD, out_pid: ^posix.pid_t) -> string {
	path_c, path_err := strings.clone_to_cstring(path, context.allocator)
	if path_err != nil {
		return strings.clone("Futhark: failed to allocate worker path")
	}
	defer free_cstring(path_c)
	worker_flag, flag_err := strings.clone_to_cstring("OT_FUTHARK_WORKER_PROCESS=1", context.allocator)
	if flag_err != nil {
		return strings.clone("Futhark: failed to allocate worker environment")
	}
	defer free_cstring(worker_flag)

	argv := [2]cstring{path_c, nil}
	env_count := 0
	for posix.environ[env_count] != nil {
		env_count += 1
	}
	env_entries := make([]cstring, env_count + 2)
	defer delete(env_entries)
	out_i := 0
	for i in 0 ..< env_count {
		entry := posix.environ[i]
		s := string(entry)
		if strings.has_prefix(s, "OT_FUTHARK_WORKER_PROCESS=") {
			continue
		}
		env_entries[out_i] = entry
		out_i += 1
	}
	env_entries[out_i] = worker_flag
	out_i += 1
	env_entries[out_i] = nil

	actions: Foreign_Spawn_File_Actions
	if rc := posix_spawn_file_actions_init(&actions); rc != 0 {
		return fmt.aprintf("Futhark: failed to initialize spawn actions (status %d)", int(rc))
	}
	defer _ = posix_spawn_file_actions_destroy(&actions)
	if rc := posix_spawn_file_actions_adddup2(&actions, c.int(req_fds[0]), 0); rc != 0 {
		return fmt.aprintf("Futhark: failed to add spawn stdin action (status %d)", int(rc))
	}
	if rc := posix_spawn_file_actions_adddup2(&actions, c.int(resp_fds[1]), 1); rc != 0 {
		return fmt.aprintf("Futhark: failed to add spawn stdout action (status %d)", int(rc))
	}
	for fd in ([4]posix.FD{req_fds[0], req_fds[1], resp_fds[0], resp_fds[1]}) {
		if rc := posix_spawn_file_actions_addclose(&actions, c.int(fd)); rc != 0 {
			return fmt.aprintf("Futhark: failed to add spawn close action (status %d)", int(rc))
		}
	}
	pid: posix.pid_t = 0
	errno := posix.posix_spawn(&pid, path_c, rawptr(&actions), nil, cast([^]cstring)&argv[0], cast([^]cstring)raw_data(env_entries))
	if errno != .NONE {
		return fmt.aprintf("Futhark: failed to spawn isolated worker (errno %d)", int(errno))
	}
	out_pid^ = pid
	return ""
}

@(private = "file")
set_nonblocking :: proc(fd: posix.FD) -> string {
	flags := posix.fcntl(fd, .GETFL)
	if flags < 0 {
		return fmt.aprintf("Futhark: isolated worker fcntl(GETFL) failed (errno %d)", int(posix.get_errno()))
	}
	if posix.fcntl(fd, .SETFL, flags | i32(posix.O_NONBLOCK)) < 0 {
		return fmt.aprintf("Futhark: isolated worker fcntl(SETFL) failed (errno %d)", int(posix.get_errno()))
	}
	return ""
}

@(private = "file")
reap_worker :: proc(pid: posix.pid_t) -> (status: c.int, err: string) {
	for {
		w := posix.waitpid(pid, &status, {})
		if w == pid {
			return status, ""
		}
		if w < 0 {
			e := posix.get_errno()
			if e == .EINTR {
				continue
			}
			return 0, fmt.aprintf("Futhark: waitpid failed for isolated worker %d (errno %d)", int(pid), int(e))
		}
		return 0, fmt.aprintf("Futhark: waitpid returned unexpected state for isolated worker %d", int(pid))
	}
}

@(private = "file")
wait_worker_bounded :: proc(pid: posix.pid_t, start: time.Tick, deadline: time.Duration, timeout_ms: int) -> (status: c.int, timed_out: bool, err: string) {
	for {
		status = 0
		w := posix.waitpid(pid, &status, {.NOHANG})
		if w == pid {
			return status, false, ""
		}
		if w < 0 {
			e := posix.get_errno()
			if e == .EINTR {
				continue
			}
			return 0, false, fmt.aprintf("Futhark: waitpid failed for isolated worker %d (errno %d)", int(pid), int(e))
		}
		if time.tick_since(start) >= deadline {
			kill_result := posix.kill(pid, .SIGKILL)
			if kill_result != .OK {
				e := posix.get_errno()
				if e != .ESRCH {
					return 0, true, fmt.aprintf("Futhark: failed to terminate isolated worker %d (errno %d)", int(pid), int(e))
				}
			}
			_, rerr := reap_worker(pid)
			return 0, true, rerr
		}
		time.sleep(1 * time.Millisecond)
	}
}

@(private = "file")
poll_timeout_ms :: proc(start: time.Tick, deadline: time.Duration) -> (ms: c.int, expired: bool) {
	remaining := deadline - time.tick_since(start)
	if remaining <= 0 {
		return 0, true
	}
	ms64 := (i64(remaining) + 999999) / 1000000
	if ms64 < 1 {
		ms64 = 1
	}
	if ms64 > 60000 {
		ms64 = 60000
	}
	return c.int(ms64), false
}

@(private = "file")
wait_fd_poll :: proc(fd: posix.FD, event: posix.Poll_Event, start: time.Tick, deadline: time.Duration) -> (ready: bool, timed_out: bool, err: string) {
	for {
		ms, expired := poll_timeout_ms(start, deadline)
		if expired {
			return false, true, ""
		}
		pfds: [1]posix.pollfd
		pfds[0].fd = fd
		pfds[0].events = event
		pfds[0].revents = {}
					r := posix.poll(cast([^]posix.pollfd)&pfds[0], 1, ms)

		if r > 0 {
			if .NVAL in pfds[0].revents {
				return false, false, strings.clone("Futhark: isolated worker pipe descriptor is invalid")
			}
			if .ERR in pfds[0].revents {
				return false, false, fmt.aprintf("Futhark: isolated worker pipe error (errno %d)", int(posix.get_errno()))
			}
			if (event & pfds[0].revents) != {} {
				return true, false, ""
			}
			if .HUP in pfds[0].revents {
				return true, false, ""
			}
			continue
		}
		if r < 0 {
			if posix.get_errno() == .EINTR {
				continue
			}
			return false, false, fmt.aprintf("Futhark: isolated worker poll failed (errno %d)", int(posix.get_errno()))
		}
		if time.tick_since(start) >= deadline {
			return false, true, ""
		}
	}
}

@(private = "file")
write_bounded :: proc(fd: posix.FD, buf: rawptr, nbytes: int, start: time.Tick, deadline: time.Duration) -> (timed_out: bool, err: string) {
	p := cast([^]u8)buf
	written := 0
	for written < nbytes {
		ready, to, perr := wait_fd_poll(fd, {.OUT}, start, deadline)
		if perr != "" {
			return false, perr
		}
		if to {
			return true, ""
		}
		_ = ready
		n := posix.write(fd, &p[written], uint(nbytes - written))
		if n > 0 {
			written += int(n)
			continue
		}
		if n < 0 {
			e := posix.get_errno()
			if e == .EAGAIN || e == .EWOULDBLOCK || e == .EINTR {
				continue
			}
			return false, fmt.aprintf("Futhark: isolated worker write failed (errno %d)", int(e))
		}
		return false, strings.clone("Futhark: isolated worker request pipe closed")
	}
	return false, ""
}

@(private = "file")
read_exact_bounded :: proc(fd: posix.FD, buf: rawptr, nbytes: int, start: time.Tick, deadline: time.Duration) -> (total: int, timed_out: bool, err: string) {
	p := cast([^]u8)buf
	for total < nbytes {
		_, to, perr := wait_fd_poll(fd, {.IN}, start, deadline)
		if perr != "" {
			return total, false, perr
		}
		if to {
			return total, true, ""
		}
		n := posix.read(fd, &p[total], uint(nbytes - total))
		if n > 0 {
			total += int(n)
			continue
		}
		if n == 0 {
			return total, false, ""
		}
		e := posix.get_errno()
		if e == .EAGAIN || e == .EWOULDBLOCK || e == .EINTR {
			continue
		}
		return total, false, fmt.aprintf("Futhark: isolated worker read failed (errno %d)", int(e))
	}
	return total, false, ""
}

@(private = "file")
cleanup_worker_after_error :: proc(pid: posix.pid_t, req_w, resp_r: ^posix.FD, start: time.Tick, deadline: time.Duration, timeout_ms: int, base_err: string) -> string {
	close_if_open(req_w)
	close_if_open(resp_r)
	status, to, werr := wait_worker_bounded(pid, start, deadline, timeout_ms)
	if to {
		if werr != "" {
			return werr
		}
		return fmt.aprintf("Futhark: isolated worker timed out after %d ms", timeout_ms)
	}
	if werr != "" {
		return werr
	}
	if posix.WIFSIGNALED(status) {
		return fmt.aprintf("Futhark: isolated worker aborted with signal %d", posix.WTERMSIG(status))
	}
	if posix.WIFEXITED(status) && posix.WEXITSTATUS(status) != 0 {
		return fmt.aprintf("Futhark: isolated worker failed (exit %d)", posix.WEXITSTATUS(status))
	}
	if base_err != "" {
		return base_err
	}
	return strings.clone("Futhark: isolated worker failed")
}

// isolated_execute runs one kernel job in an independently spawned worker.
// Any timeout, abort, signal, allocation failure, or protocol violation becomes
// an owned error string beginning "Futhark: isolated worker".
@(private = "file")
isolated_execute :: proc(job: Kernel_Job) -> ([]f32, string) {
	if verr := validate_job(job); verr != "" {
		return nil, verr
	}
	ensure_sigpipe_ignored()
	expected_len := job_expected_len(job)
	if expected_len == 0 {
		return make([]f32, 0), ""
	}
	timeout_ms, terr := worker_timeout_ms()
	if terr != "" {
		return nil, terr
	}
	worker_path, werr := discover_worker()
	if werr != "" {
		return nil, werr
	}
	defer delete(worker_path)

	req_fds: [2]posix.FD
	if posix.pipe(&req_fds) != .OK {
		return nil, strings.clone("Futhark: failed to create worker request pipe")
	}
	for fd in req_fds {
		if cerr := set_cloexec(fd); cerr != "" {
			_ = posix.close(req_fds[0])
			_ = posix.close(req_fds[1])
			return nil, cerr
		}
	}
	resp_fds: [2]posix.FD
	if posix.pipe(&resp_fds) != .OK {
		_ = posix.close(req_fds[0])
		_ = posix.close(req_fds[1])
		return nil, strings.clone("Futhark: failed to create worker response pipe")
	}
	for fd in resp_fds {
		if cerr := set_cloexec(fd); cerr != "" {
			_ = posix.close(req_fds[0])
			_ = posix.close(req_fds[1])
			_ = posix.close(resp_fds[0])
			_ = posix.close(resp_fds[1])
			return nil, cerr
		}
	}
	pid: posix.pid_t = 0
	if serr := spawn_worker(worker_path, req_fds, resp_fds, &pid); serr != "" {
		_ = posix.close(req_fds[0])
		_ = posix.close(req_fds[1])
		_ = posix.close(resp_fds[0])
		_ = posix.close(resp_fds[1])
		return nil, serr
	}
	_ = posix.close(req_fds[0])
	_ = posix.close(resp_fds[1])
	req_w := req_fds[1]
	resp_r := resp_fds[0]
	start := time.tick_now()
	deadline := time.Duration(timeout_ms) * time.Millisecond

	if nerr := set_nonblocking(req_w); nerr != "" {
		return nil, cleanup_worker_after_error(pid, &req_w, &resp_r, start, deadline, timeout_ms, nerr)
	}
	if nerr := set_nonblocking(resp_r); nerr != "" {
		return nil, cleanup_worker_after_error(pid, &req_w, &resp_r, start, deadline, timeout_ms, nerr)
	}

	dim_a, dim_b, dim_c := job_dims(job)
	in_count, out_count, counts_ok := worker_job_counts(job.kind, dim_a, dim_b, dim_c)
	if !counts_ok || out_count != i64(expected_len) {
		return nil, cleanup_worker_after_error(pid, &req_w, &resp_r, start, deadline, timeout_ms, strings.clone("Futhark: isolated worker job counts are invalid"))
	}
	header: [REQUEST_HEADER_SIZE]u8
	put_u32_le(header[:], 0, WORKER_PROTOCOL_MAGIC)
	put_u32_le(header[:], 4, WORKER_PROTOCOL_VERSION)
	put_u32_le(header[:], 8, kernel_kind_id(job.kind))
	put_u32_le(header[:], 12, 0)
	put_i64_le(header[:], 16, dim_a)
	put_i64_le(header[:], 24, dim_b)
	put_i64_le(header[:], 32, dim_c)
	put_f32_le(header[:], 40, job.alpha)
	put_u32_le(header[:], 44, 0)
	put_i64_le(header[:], 48, in_count)
	put_i64_le(header[:], 56, out_count)

	if to, ierr := write_bounded(req_w, &header[0], REQUEST_HEADER_SIZE, start, deadline); to || ierr != "" {
		return nil, cleanup_worker_after_error(pid, &req_w, &resp_r, start, deadline, timeout_ms, ierr)
	}
	if len(job.a) > 0 {
		if to, ierr := write_bounded(req_w, raw_data(job.a), len(job.a) * size_of(f32), start, deadline); to || ierr != "" {
			return nil, cleanup_worker_after_error(pid, &req_w, &resp_r, start, deadline, timeout_ms, ierr)
		}
	}
	if job.kind != .Row_Sum && len(job.b) > 0 {
		if to, ierr := write_bounded(req_w, raw_data(job.b), len(job.b) * size_of(f32), start, deadline); to || ierr != "" {
			return nil, cleanup_worker_after_error(pid, &req_w, &resp_r, start, deadline, timeout_ms, ierr)
		}
	}
	close_if_open(&req_w)

	resp_header: [RESPONSE_HEADER_SIZE]u8
	nh, to, rerr := read_exact_bounded(resp_r, &resp_header[0], RESPONSE_HEADER_SIZE, start, deadline)
	if to || rerr != "" || nh != RESPONSE_HEADER_SIZE {
		base := rerr
		if base == "" {
			base = strings.clone("Futhark: isolated worker closed response pipe before header")
		}
		return nil, cleanup_worker_after_error(pid, &req_w, &resp_r, start, deadline, timeout_ms, base)
	}
	magic := get_u32_le(resp_header[:], 0)
	version := get_u32_le(resp_header[:], 4)
	status := get_u32_le(resp_header[:], 8)
	msg_len := get_u32_le(resp_header[:], 12)
	result_bytes := get_i64_le(resp_header[:], 16)
	if magic != WORKER_PROTOCOL_MAGIC || version != WORKER_PROTOCOL_VERSION {
		return nil, cleanup_worker_after_error(pid, &req_w, &resp_r, start, deadline, timeout_ms, strings.clone("Futhark: isolated worker sent an invalid response header"))
	}
	if status != 0 {
		if msg_len > MAX_WORKER_MESSAGE || result_bytes != 0 {
			return nil, cleanup_worker_after_error(pid, &req_w, &resp_r, start, deadline, timeout_ms, strings.clone("Futhark: isolated worker sent an invalid error response"))
		}
		msg := ""
		if msg_len > 0 {
			msg_buf := make([]u8, int(msg_len))
			nm, mto, merr := read_exact_bounded(resp_r, raw_data(msg_buf), int(msg_len), start, deadline)
			if mto || merr != "" || nm != int(msg_len) {
				delete(msg_buf)
				base := merr
				if base == "" {
					base = strings.clone("Futhark: isolated worker error message was truncated")
				}
				return nil, cleanup_worker_after_error(pid, &req_w, &resp_r, start, deadline, timeout_ms, base)
			}
			msg = strings.clone(string(msg_buf[:]))
			delete(msg_buf)
		}
		_, wto, werr := wait_worker_bounded(pid, start, deadline, timeout_ms)
		close_if_open(&req_w)
		close_if_open(&resp_r)
		if wto {
			delete(msg)
			if werr != "" { return nil, werr }
			return nil, fmt.aprintf("Futhark: isolated worker timed out after %d ms", timeout_ms)
		}
		if werr != "" { delete(msg); return nil, werr }
		if msg != "" {
			result := fmt.aprintf("Futhark: isolated worker: %s", msg)
			delete(msg)
			return nil, result
		}
		return nil, strings.clone("Futhark: isolated worker reported an unspecified error")
	}
	expected_bytes := i64(expected_len) * size_of(f32)
	if result_bytes != expected_bytes {
		return nil, cleanup_worker_after_error(pid, &req_w, &resp_r, start, deadline, timeout_ms, strings.clone("Futhark: isolated worker returned an unexpected byte count"))
	}
	out := make([]f32, expected_len)
	nr, rto, ierr := read_exact_bounded(resp_r, raw_data(out), int(expected_bytes), start, deadline)
	if rto || ierr != "" || i64(nr) != expected_bytes {
		delete(out)
		base := ierr
		if base == "" {
			base = strings.clone("Futhark: isolated worker response was truncated")
		}
		return nil, cleanup_worker_after_error(pid, &req_w, &resp_r, start, deadline, timeout_ms, base)
	}
	close_if_open(&req_w)
	close_if_open(&resp_r)
	wait_status, wait_to, wait_err := wait_worker_bounded(pid, start, deadline, timeout_ms)
	if wait_to || wait_err != "" || !posix.WIFEXITED(wait_status) || posix.WEXITSTATUS(wait_status) != 0 {
		delete(out)
		if wait_to {
			if wait_err != "" { return nil, wait_err }
			return nil, fmt.aprintf("Futhark: isolated worker timed out after %d ms", timeout_ms)
		}
		if wait_err != "" { return nil, wait_err }
		if posix.WIFSIGNALED(wait_status) {
			return nil, fmt.aprintf("Futhark: isolated worker aborted with signal %d", posix.WTERMSIG(wait_status))
		}
		return nil, fmt.aprintf("Futhark: isolated worker failed (exit %d)", posix.WEXITSTATUS(wait_status))
	}
	return out, ""
}

// Worker executable entrypoint -------------------------------------------------

@(private = "file")
blocking_read_exact :: proc(fd: posix.FD, buf: rawptr, nbytes: int) -> bool {
	p := cast([^]u8)buf
	total := 0
	for total < nbytes {
		n := posix.read(fd, &p[total], uint(nbytes - total))
		if n < 0 {
			if posix.get_errno() == .EINTR {
				continue
			}
			return false
		}
		if n == 0 {
			return false
		}
		total += int(n)
	}
	return true
}

@(private = "file")
blocking_write_all :: proc(fd: posix.FD, buf: rawptr, nbytes: int) -> bool {
	p := cast([^]u8)buf
	total := 0
	for total < nbytes {
		n := posix.write(fd, &p[total], uint(nbytes - total))
		if n < 0 {
			if posix.get_errno() == .EINTR {
				continue
			}
			return false
		}
		if n == 0 {
			return false
		}
		total += int(n)
	}
	return true
}

worker_main :: proc() {
	hdr: [REQUEST_HEADER_SIZE]u8
	if !blocking_read_exact(posix.FD(0), &hdr[0], REQUEST_HEADER_SIZE) {
		os.exit(3)
	}
	magic := get_u32_le(hdr[:], 0)
	version := get_u32_le(hdr[:], 4)
	kind_id := get_u32_le(hdr[:], 8)
	dim_a := get_i64_le(hdr[:], 16)
	dim_b := get_i64_le(hdr[:], 24)
	dim_c := get_i64_le(hdr[:], 32)
	alpha := get_f32_le(hdr[:], 40)
	in_count := get_i64_le(hdr[:], 48)
	out_count := get_i64_le(hdr[:], 56)
	kind, kind_ok := kernel_kind_from_id(kind_id)
	if magic != WORKER_PROTOCOL_MAGIC || version != WORKER_PROTOCOL_VERSION || !kind_ok {
		os.exit(3)
	}
	expected_in, expected_out, counts_ok := worker_job_counts(kind, dim_a, dim_b, dim_c)
	if !counts_ok || expected_in != in_count || expected_out != out_count || out_count > i64(max(int) / size_of(f32)) {
		os.exit(3)
	}

	job := Kernel_Job{kind = kind, alpha = alpha}
	switch kind {
	case .Vector_Add, .Saxpy:
		n := int(dim_a)
		job.a = make([]f32, n)
		job.b = make([]f32, n)
		if n > 0 {
			if !blocking_read_exact(posix.FD(0), raw_data(job.a), n * size_of(f32)) {
				os.exit(3)
			}
			if !blocking_read_exact(posix.FD(0), raw_data(job.b), n * size_of(f32)) {
				os.exit(3)
			}
		}
	case .Row_Sum:
		job.m = dim_a
		job.n = dim_b
		n := int(dim_a * dim_b)
		job.a = make([]f32, n)
		if n > 0 && !blocking_read_exact(posix.FD(0), raw_data(job.a), n * size_of(f32)) {
			os.exit(3)
		}
	case .Matmul:
		job.m = dim_a
		job.k = dim_b
		job.n = dim_c
		a_n := int(dim_a * dim_b)
		b_n := int(dim_b * dim_c)
		job.a = make([]f32, a_n)
		job.b = make([]f32, b_n)
		if a_n > 0 && !blocking_read_exact(posix.FD(0), raw_data(job.a), a_n * size_of(f32)) {
			os.exit(3)
		}
		if b_n > 0 && !blocking_read_exact(posix.FD(0), raw_data(job.b), b_n * size_of(f32)) {
			os.exit(3)
		}
	}
	if verr := validate_job(job); verr != "" {
		delete(verr)
		os.exit(3)
	}
	ctx := create_context()
	res := run_kernel(ctx.handle, job)
	destroy_context(&ctx)
	if i64(len(res)) != expected_out {
		os.exit(4)
	}
	resp: [RESPONSE_HEADER_SIZE]u8
	put_u32_le(resp[:], 0, WORKER_PROTOCOL_MAGIC)
	put_u32_le(resp[:], 4, WORKER_PROTOCOL_VERSION)
	put_u32_le(resp[:], 8, 0)
	put_u32_le(resp[:], 12, 0)
	put_i64_le(resp[:], 16, i64(len(res)) * size_of(f32))
	put_i64_le(resp[:], 24, 0)
	ok := blocking_write_all(posix.FD(1), &resp[0], RESPONSE_HEADER_SIZE)
	if ok && len(res) > 0 {
		ok = blocking_write_all(posix.FD(1), raw_data(res), len(res) * size_of(f32))
	}
	delete(res)
	delete(job.a)
	delete(job.b)
	if !ok {
		os.exit(5)
	}
}

// Kernel provider execution contract ------------------------------------------

@(private = "file")
bytes_to_f32_copy :: proc(src: []u8) -> []f32 {
	if len(src) == 0 {
		return make([]f32, 0)
	}
	out := make([]f32, len(src) / size_of(f32))
	mem.copy(raw_data(out), raw_data(src), len(src))
	return out
}

@(private = "file")
futhark_execute_kernel :: proc(req: ^core.Kernel_Request) -> (core.Kernel_Result, string) {
	if req.dtype != .F32 {
		return {}, strings.clone("Futhark kernel provider: only F32 kernels are supported")
	}
	job := Kernel_Job{alpha = req.alpha}
	switch req.op {
	case .Vector_Add:
		job.kind = .Vector_Add
		job.a = bytes_to_f32_copy(req.inputs[0])
		job.b = bytes_to_f32_copy(req.inputs[1])
	case .Saxpy:
		job.kind = .Saxpy
		job.a = bytes_to_f32_copy(req.inputs[0])
		job.b = bytes_to_f32_copy(req.inputs[1])
	case .Row_Sum:
		job.kind = .Row_Sum
		job.a = bytes_to_f32_copy(req.inputs[0])
		job.m = req.m
		job.n = req.n
	case .Matmul:
		job.kind = .Matmul
		job.a = bytes_to_f32_copy(req.inputs[0])
		job.b = bytes_to_f32_copy(req.inputs[1])
		job.m = req.m
		job.k = req.k
		job.n = req.n
	}
	defer {
		if job.a != nil { delete(job.a) }
		if job.b != nil { delete(job.b) }
	}
	if verr := validate_job(job); verr != "" {
		return {}, verr
	}
	values, err := isolated_execute(job)
	if err != "" {
		return {}, err
	}
	defer delete(values)
	if len(req.out_shape) > 64 {
		return {}, strings.clone("Futhark kernel provider: output rank exceeds 64")
	}
	out_bytes := make([]u8, len(values) * size_of(f32))
	if len(values) > 0 {
		mem.copy(raw_data(out_bytes), raw_data(values), len(values) * size_of(f32))
	}
	out := core.Kernel_Result{
		provider_id = "futhark",
		op = req.op,
		dtype = req.dtype,
		device = req.device,
		rank = len(req.out_shape),
		numel = i64(len(values)),
		data = out_bytes,
	}
	for i in 0 ..< out.rank {
		out.shape[i] = req.out_shape[i]
	}
	return out, ""
}

@(private = "file")
kernel_dispatch_f32 :: proc(provider_id: string, req: ^core.Kernel_Request) -> ([]f32, string) {
	res, err := core.kernel_dispatch(provider_id, req)
	if err != "" {
		return nil, err
	}
	defer core.kernel_result_destroy(&res)
	n := int(res.numel)
	out := make([]f32, n)
	if n > 0 {
		mem.copy(raw_data(out), raw_data(res.data), n * size_of(f32))
	}
	return out, ""
}

// Slice kernels ---------------------------------------------------------------

try_vector_add :: proc(ctx: ^Context, a, b: []f32) -> ([]f32, string) {
	_ = ctx
	shape := [1]i64{i64(len(a))}
	req := core.Kernel_Request{
		op = .Vector_Add, dtype = .F32, device = {},
		inputs = [2][]u8{mem.slice_to_bytes(a), mem.slice_to_bytes(b)},
		input_count = 2, out_shape = shape[:],
	}
	return kernel_dispatch_f32("futhark", &req)
}

try_vector_add_isolated :: proc(a, b: []f32) -> ([]f32, string) {
	return try_vector_add(nil, a, b)
}

vector_add :: proc(ctx: ^Context, a, b: []f32) -> []f32 {
	res, err := try_vector_add(ctx, a, b)
	if err != "" {
		panic(err)
	}
	return res
}

try_saxpy :: proc(ctx: ^Context, alpha: f32, x, y: []f32) -> ([]f32, string) {
	_ = ctx
	shape := [1]i64{i64(len(x))}
	req := core.Kernel_Request{
		op = .Saxpy, dtype = .F32, device = {},
		inputs = [2][]u8{mem.slice_to_bytes(x), mem.slice_to_bytes(y)},
		input_count = 2, out_shape = shape[:], alpha = alpha,
	}
	return kernel_dispatch_f32("futhark", &req)
}

saxpy :: proc(ctx: ^Context, alpha: f32, x, y: []f32) -> []f32 {
	res, err := try_saxpy(ctx, alpha, x, y)
	if err != "" {
		panic(err)
	}
	return res
}

try_row_sum_2d :: proc(ctx: ^Context, data: []f32, m, n: i64) -> ([]f32, string) {
	_ = ctx
	shape := [1]i64{m}
	req := core.Kernel_Request{
		op = .Row_Sum, dtype = .F32, device = {},
		inputs = [2][]u8{mem.slice_to_bytes(data), nil},
		input_count = 1, out_shape = shape[:], m = m, n = n,
	}
	return kernel_dispatch_f32("futhark", &req)
}

row_sum_2d :: proc(ctx: ^Context, data: []f32, m, n: i64) -> []f32 {
	res, err := try_row_sum_2d(ctx, data, m, n)
	if err != "" {
		panic(err)
	}
	return res
}

try_matmul_2d :: proc(ctx: ^Context, a, b: []f32, m, k, n: i64) -> ([]f32, string) {
	_ = ctx
	shape := [2]i64{m, n}
	req := core.Kernel_Request{
		op = .Matmul, dtype = .F32, device = {},
		inputs = [2][]u8{mem.slice_to_bytes(a), mem.slice_to_bytes(b)},
		input_count = 2, out_shape = shape[:], m = m, k = k, n = n,
	}
	return kernel_dispatch_f32("futhark", &req)
}

matmul_2d :: proc(ctx: ^Context, a, b: []f32, m, k, n: i64) -> []f32 {
	res, err := try_matmul_2d(ctx, a, b, m, k, n)
	if err != "" {
		panic(err)
	}
	return res
}

// Tensor adapters -------------------------------------------------------------

@(private = "file")
validate_tensor_pair :: proc(a, b: torch.Tensor, kernel_name: string) -> string {
	if torch.dtype(a) != .F32 || torch.dtype(b) != .F32 {
		return fmt.aprintf("Futhark %s: tensor inputs must have dtype F32", kernel_name)
	}
	if torch.rank(a) != 1 || torch.rank(b) != 1 {
		return fmt.aprintf("Futhark %s: tensor inputs must be 1-D", kernel_name)
	}
	if torch.numel(a) != torch.numel(b) {
		return fmt.aprintf("Futhark %s: tensor input lengths differ", kernel_name)
	}
	if torch.provider_of(a) != torch.provider_of(b) || torch.device(a) != torch.device(b) {
		return fmt.aprintf("Futhark %s: tensor inputs must share provider and device", kernel_name)
	}
	return ""
}

try_vector_add_tensor :: proc(ctx: ^Context, a, b: torch.Tensor) -> (torch.Tensor, string) {
	_ = ctx
	if verr := validate_tensor_pair(a, b, "vector_add"); verr != "" {
		return torch.Tensor{}, verr
	}
	tid, err := core.op_kernel_vector_add("futhark", a.id, b.id)
	if err != "" {
		return torch.Tensor{}, err
	}
	return torch.from_native_id(tid), ""
}

vector_add_tensor :: proc(ctx: ^Context, a, b: torch.Tensor) -> torch.Tensor {
	res, err := try_vector_add_tensor(ctx, a, b)
	if err != "" {
		panic(err)
	}
	return res
}

try_saxpy_tensor :: proc(ctx: ^Context, alpha: f32, x, y: torch.Tensor) -> (torch.Tensor, string) {
	_ = ctx
	if verr := validate_tensor_pair(x, y, "saxpy"); verr != "" {
		return torch.Tensor{}, verr
	}
	tid, err := core.op_kernel_saxpy("futhark", alpha, x.id, y.id)
	if err != "" {
		return torch.Tensor{}, err
	}
	return torch.from_native_id(tid), ""
}

saxpy_tensor :: proc(ctx: ^Context, alpha: f32, x, y: torch.Tensor) -> torch.Tensor {
	res, err := try_saxpy_tensor(ctx, alpha, x, y)
	if err != "" {
		panic(err)
	}
	return res
}

try_row_sum_tensor :: proc(ctx: ^Context, t: torch.Tensor) -> (torch.Tensor, string) {
	_ = ctx
	if torch.dtype(t) != .F32 || torch.rank(t) != 2 {
		return torch.Tensor{}, strings.clone("Futhark row_sum_tensor: input must be a 2-D F32 tensor")
	}
	tid, err := core.op_kernel_row_sum("futhark", t.id)
	if err != "" {
		return torch.Tensor{}, err
	}
	return torch.from_native_id(tid), ""
}

row_sum_tensor :: proc(ctx: ^Context, t: torch.Tensor) -> torch.Tensor {
	res, err := try_row_sum_tensor(ctx, t)
	if err != "" {
		panic(err)
	}
	return res
}

try_matmul_tensor :: proc(ctx: ^Context, a, b: torch.Tensor) -> (torch.Tensor, string) {
	_ = ctx
	if torch.dtype(a) != .F32 || torch.dtype(b) != .F32 {
		return torch.Tensor{}, strings.clone("Futhark matmul_tensor: inputs must have dtype F32")
	}
	if torch.rank(a) != 2 || torch.rank(b) != 2 {
		return torch.Tensor{}, strings.clone("Futhark matmul_tensor: inputs must be 2-D")
	}
	if torch.provider_of(a) != torch.provider_of(b) || torch.device(a) != torch.device(b) {
		return torch.Tensor{}, strings.clone("Futhark matmul_tensor: inputs must share provider and device")
	}
	a_dims := torch.shape(a)
	defer delete(a_dims)
	b_dims := torch.shape(b)
	defer delete(b_dims)
	if a_dims[1] != b_dims[0] {
		return torch.Tensor{}, strings.clone("Futhark matmul_tensor: inner dimensions must match")
	}
	tid, err := core.op_kernel_matmul("futhark", a.id, b.id)
	if err != "" {
		return torch.Tensor{}, err
	}
	return torch.from_native_id(tid), ""
}

matmul_tensor :: proc(ctx: ^Context, a, b: torch.Tensor) -> torch.Tensor {
	res, err := try_matmul_tensor(ctx, a, b)
	if err != "" {
		panic(err)
	}
	return res
}
