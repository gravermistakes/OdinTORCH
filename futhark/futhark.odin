// Odin bindings for the Futhark-generated kernel library in kernels/.
//
// The kernels are compiled with the Futhark c or multicore backend into a shared library.
// Data crosses the boundary by explicit copies: Odin/Futhark arrays and
// LibTorch tensors do not share memory here. Results are not differentiable
// through LibTorch autograd unless a gradient kernel is added and wired in.
package futhark

import "core:c"
import "core:c/libc"
import "core:fmt"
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

// Context owns a Futhark runtime context and its config. Zero value is
// invalid. Futhark 0.30.1 keeps a pointer to the config for the lifetime of
// the context (its config_free asserts !cfg->in_use), so both are owned here.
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
context_of :: proc(ctx: ^Context) -> ^Futhark_Context_Handle {
	if ctx == nil || ctx.handle == nil {
		panic("Futhark: use of an uninitialized or destroyed Context")
	}
	return ctx.handle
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
matrix_count :: proc(rows, cols: i64) -> int {
	if rows < 0 || cols < 0 {
		panic("Futhark: matrix dimensions must be non-negative")
	}
	// Check the byte size before multiplying, including for a zero inner
	// dimension with a potentially large non-empty matmul result.
	if cols != 0 && rows > i64(max(int) / size_of(f32)) / cols {
		panic("Futhark: matrix byte size overflows int")
	}
	return int(rows * cols)
}

// Slice callers own the result. Tensor adapters delete it after copying.
// Keep zero initialization for row sums and products over empty dimensions.
@(private = "file")
make_result :: proc(count: int) -> []f32 {
	result, err := make([]f32, count, context.allocator)
	if err != nil || len(result) != count {
		panic("Futhark: failed to allocate the result slice")
	}
	return result
}

@(private = "file")
run_vector_add :: proc(ctx: ^Futhark_Context_Handle, a, b: []f32) -> []f32 {
	n := len(a)
	result := make_result(n)
	if n == 0 {
		return result
	}

	xs := new_f32_array(ctx, a)
	defer _ = futhark_free_f32_1d(ctx, xs)
	ys := new_f32_array(ctx, b)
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
}

// vector_add adds two 1-D F32 arrays in a Futhark-generated kernel and returns
// a new Odin slice owned by the caller (delete it when done).
vector_add :: proc(ctx: ^Context, a, b: []f32) -> []f32 {
	if len(a) != len(b) {
		panic("Futhark vector_add: input lengths differ")
	}
	return run_vector_add(context_of(ctx), a, b)
}

// saxpy computes alpha * x + y elementwise for two 1-D F32 arrays.
saxpy :: proc(ctx: ^Context, alpha: f32, x, y: []f32) -> []f32 {
	if len(x) != len(y) {
		panic("Futhark saxpy: input lengths differ")
	}
	n := len(x)
	result := make_result(n)
	if n == 0 {
		return result
	}
	ctx_handle := context_of(ctx)

	xs := new_f32_array(ctx_handle, x)
	defer _ = futhark_free_f32_1d(ctx_handle, xs)
	ys := new_f32_array(ctx_handle, y)
	defer _ = futhark_free_f32_1d(ctx_handle, ys)

	out: ^Futhark_Array_Handle = nil
	check_status(ctx_handle, futhark_entry_saxpy(ctx_handle, &out, alpha, i64(n), xs, ys))
	if out == nil {
		report_error(ctx_handle, -1)
	}
	defer _ = futhark_free_f32_1d(ctx_handle, out)

	check_status(ctx_handle, futhark_context_sync(ctx_handle))
	check_status(ctx_handle, futhark_values_f32_1d(ctx_handle, out, raw_data(result)))
	return result
}

@(private = "file")
validate_tensor_inputs :: proc(a, b: torch.Tensor, kernel_name: string) {
	if torch.dtype(a) != .F32 || torch.dtype(b) != .F32 {
		panic(fmt.aprintf("Futhark %s: tensor inputs must have dtype F32", kernel_name))
	}
	if torch.rank(a) != 1 || torch.rank(b) != 1 {
		panic(fmt.aprintf("Futhark %s: tensor inputs must be 1-D", kernel_name))
	}
	if torch.numel(a) != torch.numel(b) {
		panic(fmt.aprintf("Futhark %s: tensor input lengths differ", kernel_name))
	}
}

// vector_add_tensor adapts two F32 tensors (rank 1) to vector_add. It copies
// tensor data to Odin, calls the kernel, then copies the result into a new
// tensor. This is not zero-copy.
vector_add_tensor :: proc(ctx: ^Context, a, b: torch.Tensor) -> torch.Tensor {
	validate_tensor_inputs(a, b, "vector_add")
	a_data := torch.to_f32_slice(a)
	defer delete(a_data)
	b_data := torch.to_f32_slice(b)
	defer delete(b_data)

	result_data := vector_add(ctx, a_data, b_data)
	defer delete(result_data)

	result_shape := []i64{i64(len(result_data))}
	return torch.from_slice_f32(result_data, result_shape)
}

// saxpy_tensor is the tensor adapter for the saxpy kernel.
saxpy_tensor :: proc(ctx: ^Context, alpha: f32, x, y: torch.Tensor) -> torch.Tensor {
	validate_tensor_inputs(x, y, "saxpy")
	x_data := torch.to_f32_slice(x)
	defer delete(x_data)
	y_data := torch.to_f32_slice(y)
	defer delete(y_data)

	result_data := saxpy(ctx, alpha, x_data, y_data)
	defer delete(result_data)

	result_shape := []i64{i64(len(result_data))}
	return torch.from_slice_f32(result_data, result_shape)
}

@(private = "file")
new_f32_2d_array :: proc(ctx: ^Futhark_Context_Handle, data: []f32, rows, cols: i64) -> ^Futhark_Array_Handle {
	handle := futhark_new_f32_2d(ctx, raw_data(data), rows, cols)
	if handle == nil {
		report_error(ctx, -1)
	}
	return handle
}

// row_sum_2d sums each row of a row-major (m x n) F32 slice.
row_sum_2d :: proc(ctx: ^Context, data: []f32, m, n: i64) -> []f32 {
	if len(data) != matrix_count(m, n) {
		panic("Futhark row_sum_2d: data length does not match m * n")
	}
	result := make_result(matrix_count(m, 1))
	if m == 0 || n == 0 {
		return result
	}
	ctx_handle := context_of(ctx)
	xss := new_f32_2d_array(ctx_handle, data, m, n)
	defer _ = futhark_free_f32_2d(ctx_handle, xss)

	out: ^Futhark_Array_Handle = nil
	check_status(ctx_handle, futhark_entry_row_sum(ctx_handle, &out, m, n, xss))
	if out == nil {
		report_error(ctx_handle, -1)
	}
	defer _ = futhark_free_f32_1d(ctx_handle, out)

	check_status(ctx_handle, futhark_context_sync(ctx_handle))
	check_status(ctx_handle, futhark_values_f32_1d(ctx_handle, out, raw_data(result)))
	return result
}

// matmul_2d multiplies row-major (m x k) and (k x n) F32 slices.
matmul_2d :: proc(ctx: ^Context, a, b: []f32, m, k, n: i64) -> []f32 {
	if len(a) != matrix_count(m, k) || len(b) != matrix_count(k, n) {
		panic("Futhark matmul_2d: input lengths do not match dimensions")
	}
	result := make_result(matrix_count(m, n))
	if m == 0 || k == 0 || n == 0 {
		return result
	}
	ctx_handle := context_of(ctx)
	fa := new_f32_2d_array(ctx_handle, a, m, k)
	defer _ = futhark_free_f32_2d(ctx_handle, fa)
	fb := new_f32_2d_array(ctx_handle, b, k, n)
	defer _ = futhark_free_f32_2d(ctx_handle, fb)

	out: ^Futhark_Array_Handle = nil
	check_status(ctx_handle, futhark_entry_matmul_f32(ctx_handle, &out, m, k, n, fa, fb))
	if out == nil {
		report_error(ctx_handle, -1)
	}
	defer _ = futhark_free_f32_2d(ctx_handle, out)

	check_status(ctx_handle, futhark_context_sync(ctx_handle))
	check_status(ctx_handle, futhark_values_f32_2d(ctx_handle, out, raw_data(result)))
	return result
}

// row_sum_tensor sums each row of a 2-D F32 tensor via Futhark (explicit copy).
row_sum_tensor :: proc(ctx: ^Context, t: torch.Tensor) -> torch.Tensor {
	if torch.dtype(t) != .F32 || torch.rank(t) != 2 {
		panic("Futhark row_sum_tensor: input must be a 2-D F32 tensor")
	}
	dims := torch.shape(t)
	defer delete(dims)
	data := torch.to_f32_slice(t)
	defer delete(data)

	result_data := row_sum_2d(ctx, data, dims[0], dims[1])
	defer delete(result_data)

	result_shape := []i64{dims[0]}
	return torch.from_slice_f32(result_data, result_shape)
}

// matmul_tensor multiplies two 2-D F32 tensors via Futhark (explicit copy).
matmul_tensor :: proc(ctx: ^Context, a, b: torch.Tensor) -> torch.Tensor {
	if torch.dtype(a) != .F32 || torch.dtype(b) != .F32 {
		panic("Futhark matmul_tensor: inputs must have dtype F32")
	}
	if torch.rank(a) != 2 || torch.rank(b) != 2 {
		panic("Futhark matmul_tensor: inputs must be 2-D")
	}
	a_dims := torch.shape(a)
	defer delete(a_dims)
	b_dims := torch.shape(b)
	defer delete(b_dims)
	if a_dims[1] != b_dims[0] {
		panic("Futhark matmul_tensor: inner dimensions must match")
	}
	a_data := torch.to_f32_slice(a)
	defer delete(a_data)
	b_data := torch.to_f32_slice(b)
	defer delete(b_data)

	result_data := matmul_2d(ctx, a_data, b_data, a_dims[0], a_dims[1], b_dims[1])
	defer delete(result_data)

	result_shape := []i64{a_dims[0], b_dims[1]}
	return torch.from_slice_f32(result_data, result_shape)
}
