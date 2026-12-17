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
import "core:strings"
import "core:sys/posix"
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

// Futhark_Capabilities describes the supported kernel contract and its
// containment guarantee.
Futhark_Capabilities :: struct {
	name:                string,
	supports_f32:        bool,
	supports_f64:        bool,
	supports_i64:        bool,
	supports_i32:        bool,
	supports_grad:       bool,
	failure_isolation:   bool,
	supports_vector_add: bool,
	supports_saxpy:      bool,
	supports_row_sum:    bool,
	supports_matmul:     bool,
}

capabilities :: proc() -> Futhark_Capabilities {
	return Futhark_Capabilities{
		name = "Futhark 0.30.1 isolated F32 kernels",
		supports_f32 = true,
		supports_f64 = false,
		supports_i64 = false,
		supports_i32 = false,
		supports_grad = true,
		failure_isolation = true,
		supports_vector_add = true,
		supports_saxpy = true,
		supports_row_sum = true,
		supports_matmul = true,
	}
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

@(private = "file")
write_all_fd :: proc(fd: posix.FD, buf: rawptr, nbytes: int) -> bool {
	p := cast([^]u8)buf
	written := 0
	for written < nbytes {
		n := posix.write(fd, &p[written], uint(nbytes - written))
		if n <= 0 {
			return false
		}
		written += int(n)
	}
	return true
}

@(private = "file")
read_all_fd :: proc(fd: posix.FD, buf: rawptr, nbytes: int) -> int {
	p := cast([^]u8)buf
	total := 0
	for total < nbytes {
		n := posix.read(fd, &p[total], uint(nbytes - total))
		if n <= 0 {
			break
		}
		total += int(n)
	}
	return total
}

// isolated_execute runs one kernel job in a disposable child process. The
// worker creates its own context, computes the result, and writes the bytes
// through a pipe. Any abort, signal, allocation failure, or short write is
// converted into an owned error string beginning "Futhark: isolated worker".
@(private = "file")
isolated_execute :: proc(job: Kernel_Job) -> ([]f32, string) {
	if verr := validate_job(job); verr != "" {
		return nil, verr
	}
	expected_len := job_expected_len(job)
	if expected_len == 0 {
		return make([]f32, 0), ""
	}
	fds: [2]posix.FD
	if posix.pipe(&fds) != .OK {
		return nil, strings.clone("Futhark: failed to create containment pipe")
	}
	pid := posix.fork()
	if pid < 0 {
		posix.close(fds[0])
		posix.close(fds[1])
		return nil, strings.clone("Futhark: failed to fork containment worker")
	}
	if pid == 0 {
		posix.close(fds[0])
		ctx := create_context()
		res := run_kernel(ctx.handle, job)
		ok := len(res) == expected_len && write_all_fd(fds[1], raw_data(res), expected_len * size_of(f32))
		delete(res)
		destroy_context(&ctx)
		posix.close(fds[1])
		posix._exit(0 if ok else 1)
	}
	posix.close(fds[1])
	out := make([]f32, expected_len)
	got_bytes := read_all_fd(fds[0], raw_data(out), expected_len * size_of(f32))
	posix.close(fds[0])
	status: c.int = 0
	_ = posix.waitpid(pid, &status, {})
	if !posix.WIFEXITED(status) || posix.WEXITSTATUS(status) != 0 || got_bytes != expected_len * size_of(f32) {
		delete(out)
		if posix.WIFSIGNALED(status) {
			return nil, fmt.aprintf("Futhark: isolated worker aborted with signal %d", posix.WTERMSIG(status))
		}
		return nil, fmt.aprintf("Futhark: isolated worker failed (exit %d)", posix.WEXITSTATUS(status))
	}
	return out, ""
}

// Slice kernels ---------------------------------------------------------------

try_vector_add :: proc(ctx: ^Context, a, b: []f32) -> ([]f32, string) {
	_ = ctx
	return isolated_execute(Kernel_Job{kind = .Vector_Add, a = a, b = b})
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
	return isolated_execute(Kernel_Job{kind = .Saxpy, alpha = alpha, a = x, b = y})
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
	return isolated_execute(Kernel_Job{kind = .Row_Sum, a = data, m = m, n = n})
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
	return isolated_execute(Kernel_Job{kind = .Matmul, a = a, b = b, m = m, k = k, n = n})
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
	if verr := validate_tensor_pair(a, b, "vector_add"); verr != "" {
		return torch.Tensor{}, verr
	}
	a_data := torch.to_f32_slice(a)
	defer delete(a_data)
	b_data := torch.to_f32_slice(b)
	defer delete(b_data)
	result_data, kerr := try_vector_add(ctx, a_data, b_data)
	if kerr != "" {
		return torch.Tensor{}, kerr
	}
	defer delete(result_data)
	result_shape := []i64{i64(len(result_data))}
	tid, err := core.op_futhark_add_result(a.id, b.id, result_data, result_shape)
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
	if verr := validate_tensor_pair(x, y, "saxpy"); verr != "" {
		return torch.Tensor{}, verr
	}
	x_data := torch.to_f32_slice(x)
	defer delete(x_data)
	y_data := torch.to_f32_slice(y)
	defer delete(y_data)
	result_data, kerr := try_saxpy(ctx, alpha, x_data, y_data)
	if kerr != "" {
		return torch.Tensor{}, kerr
	}
	defer delete(result_data)
	result_shape := []i64{i64(len(result_data))}
	tid, err := core.op_futhark_saxpy_result(alpha, x.id, y.id, result_data, result_shape)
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
	if torch.dtype(t) != .F32 || torch.rank(t) != 2 {
		return torch.Tensor{}, strings.clone("Futhark row_sum_tensor: input must be a 2-D F32 tensor")
	}
	dims := torch.shape(t)
	defer delete(dims)
	data := torch.to_f32_slice(t)
	defer delete(data)
	result_data, kerr := try_row_sum_2d(ctx, data, dims[0], dims[1])
	if kerr != "" {
		return torch.Tensor{}, kerr
	}
	defer delete(result_data)
	result_shape := []i64{dims[0]}
	tid, err := core.op_futhark_row_sum_result(t.id, result_data, result_shape)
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
	a_data := torch.to_f32_slice(a)
	defer delete(a_data)
	b_data := torch.to_f32_slice(b)
	defer delete(b_data)
	result_data, kerr := try_matmul_2d(ctx, a_data, b_data, a_dims[0], a_dims[1], b_dims[1])
	if kerr != "" {
		return torch.Tensor{}, kerr
	}
	defer delete(result_data)
	result_shape := []i64{a_dims[0], b_dims[1]}
	tid, err := core.op_futhark_matmul_result(a.id, b.id, result_data, result_shape)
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
