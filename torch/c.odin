package torch

import "core:c"

// Opaque C handle. Its layout is defined by the C++ bridge, never by Odin.
OT_Tensor :: struct {}

OT_Tensor_Metadata :: struct {
	rank:          i64,
	shape:         [64]i64,
	strides:       [64]i64,
	storage_offset: i64,
	numel:         i64,
	dtype:         i64,
	device_kind:   i64,
	device_index:  i64,
}

foreign import odintorch "system:odintorch"

@(default_calling_convention = "c")
foreign odintorch {
	ot_abi_version :: proc() -> u32 ---
	ot_libtorch_version :: proc() -> cstring ---
	ot_last_error :: proc() -> cstring ---
	ot_clear_error :: proc() ---

	ot_device_available :: proc(kind: i32) -> bool ---
	ot_device_count :: proc(kind: i32) -> i32 ---

	ot_tensor_zeros :: proc(shape: [^]i64, rank: c.size_t, dtype: i32, device_kind: i32, device_index: i32, requires_grad: bool) -> ^OT_Tensor ---
	ot_tensor_ones :: proc(shape: [^]i64, rank: c.size_t, dtype: i32, device_kind: i32, device_index: i32, requires_grad: bool) -> ^OT_Tensor ---
	ot_tensor_full :: proc(shape: [^]i64, rank: c.size_t, value: f64, dtype: i32, device_kind: i32, device_index: i32, requires_grad: bool) -> ^OT_Tensor ---
	ot_tensor_eye :: proc(n: i64, dtype: i32, device_kind: i32, device_index: i32) -> ^OT_Tensor ---
	ot_tensor_arange :: proc(start: f64, end: f64, step: f64, dtype: i32, device_kind: i32, device_index: i32) -> ^OT_Tensor ---
	ot_tensor_from_f32 :: proc(data: [^]f32, shape: [^]i64, rank: c.size_t, dtype: i32, device_kind: i32, device_index: i32, requires_grad: bool) -> ^OT_Tensor ---
	ot_tensor_from_f64 :: proc(data: [^]f64, shape: [^]i64, rank: c.size_t, dtype: i32, device_kind: i32, device_index: i32, requires_grad: bool) -> ^OT_Tensor ---
	ot_tensor_from_i64 :: proc(data: [^]i64, shape: [^]i64, rank: c.size_t, dtype: i32, device_kind: i32, device_index: i32, requires_grad: bool) -> ^OT_Tensor ---
	ot_tensor_from_i32 :: proc(data: [^]i32, shape: [^]i64, rank: c.size_t, dtype: i32, device_kind: i32, device_index: i32, requires_grad: bool) -> ^OT_Tensor ---

	ot_tensor_rank :: proc(t: ^OT_Tensor) -> i32 ---
	ot_tensor_numel :: proc(t: ^OT_Tensor) -> i64 ---
	ot_tensor_dim :: proc(t: ^OT_Tensor, dim: c.size_t) -> i64 ---
	ot_tensor_dtype :: proc(t: ^OT_Tensor) -> i32 ---
	ot_tensor_device_kind :: proc(t: ^OT_Tensor) -> i32 ---
	ot_tensor_device_index :: proc(t: ^OT_Tensor) -> i32 ---
	ot_tensor_requires_grad :: proc(t: ^OT_Tensor) -> i32 ---
	ot_tensor_is_leaf :: proc(t: ^OT_Tensor) -> i32 ---
	ot_tensor_is_contiguous :: proc(t: ^OT_Tensor) -> i32 ---
	ot_tensor_inspect_metadata :: proc(t: ^OT_Tensor, out: ^OT_Tensor_Metadata) -> bool ---

	ot_tensor_item_f64 :: proc(t: ^OT_Tensor, out: ^f64) -> bool ---
	ot_tensor_item_i64 :: proc(t: ^OT_Tensor, out: ^i64) -> bool ---
	ot_tensor_copy_data :: proc(t: ^OT_Tensor, out: rawptr, out_bytes: c.size_t) -> bool ---
	ot_tensor_zero_data :: proc(t: ^OT_Tensor) -> bool ---
	ot_tensor_free :: proc(t: ^OT_Tensor) ---

	ot_tensor_clone :: proc(t: ^OT_Tensor) -> ^OT_Tensor ---
	ot_tensor_detach :: proc(t: ^OT_Tensor) -> ^OT_Tensor ---
	ot_tensor_reshape :: proc(t: ^OT_Tensor, shape: [^]i64, rank: c.size_t) -> ^OT_Tensor ---
	ot_tensor_transpose :: proc(t: ^OT_Tensor, dim0: i64, dim1: i64) -> ^OT_Tensor ---
	ot_tensor_contiguous :: proc(t: ^OT_Tensor) -> ^OT_Tensor ---
	ot_tensor_to_dtype :: proc(t: ^OT_Tensor, dtype: i32) -> ^OT_Tensor ---
	ot_tensor_to_device :: proc(t: ^OT_Tensor, device_kind: i32, device_index: i32) -> ^OT_Tensor ---
	ot_tensor_slice :: proc(t: ^OT_Tensor, dim: i64, start: i64, end: i64, step: i64) -> ^OT_Tensor ---
	ot_tensor_index_select :: proc(t: ^OT_Tensor, dim: i64, index: ^OT_Tensor) -> ^OT_Tensor ---

	ot_tensor_add :: proc(a: ^OT_Tensor, b: ^OT_Tensor) -> ^OT_Tensor ---
	ot_tensor_sub :: proc(a: ^OT_Tensor, b: ^OT_Tensor) -> ^OT_Tensor ---
	ot_tensor_mul :: proc(a: ^OT_Tensor, b: ^OT_Tensor) -> ^OT_Tensor ---
	ot_tensor_div :: proc(a: ^OT_Tensor, b: ^OT_Tensor) -> ^OT_Tensor ---
	ot_tensor_matmul :: proc(a: ^OT_Tensor, b: ^OT_Tensor) -> ^OT_Tensor ---
	ot_tensor_add_scalar :: proc(a: ^OT_Tensor, value: f64) -> ^OT_Tensor ---
	ot_tensor_sub_scalar :: proc(a: ^OT_Tensor, value: f64) -> ^OT_Tensor ---
	ot_tensor_mul_scalar :: proc(a: ^OT_Tensor, value: f64) -> ^OT_Tensor ---
	ot_tensor_div_scalar :: proc(a: ^OT_Tensor, value: f64) -> ^OT_Tensor ---
	ot_tensor_pow_scalar :: proc(a: ^OT_Tensor, exponent: f64) -> ^OT_Tensor ---
	ot_tensor_add_scalar_i64 :: proc(a: ^OT_Tensor, value: i64) -> ^OT_Tensor ---
	ot_tensor_sub_scalar_i64 :: proc(a: ^OT_Tensor, value: i64) -> ^OT_Tensor ---
	ot_tensor_mul_scalar_i64 :: proc(a: ^OT_Tensor, value: i64) -> ^OT_Tensor ---
	ot_tensor_neg :: proc(a: ^OT_Tensor) -> ^OT_Tensor ---
	ot_tensor_abs :: proc(a: ^OT_Tensor) -> ^OT_Tensor ---
	ot_tensor_exp :: proc(a: ^OT_Tensor) -> ^OT_Tensor ---
	ot_tensor_log :: proc(a: ^OT_Tensor) -> ^OT_Tensor ---
	ot_tensor_sqrt :: proc(a: ^OT_Tensor) -> ^OT_Tensor ---
	ot_tensor_sin :: proc(a: ^OT_Tensor) -> ^OT_Tensor ---
	ot_tensor_cos :: proc(a: ^OT_Tensor) -> ^OT_Tensor ---
	ot_tensor_sum_all :: proc(a: ^OT_Tensor) -> ^OT_Tensor ---
	ot_tensor_sum_dim :: proc(a: ^OT_Tensor, dim: i64, keepdim: bool) -> ^OT_Tensor ---
	ot_tensor_mean_all :: proc(a: ^OT_Tensor) -> ^OT_Tensor ---
	ot_tensor_mean_dim :: proc(a: ^OT_Tensor, dim: i64, keepdim: bool) -> ^OT_Tensor ---
	ot_tensor_min_all :: proc(a: ^OT_Tensor) -> ^OT_Tensor ---
	ot_tensor_max_all :: proc(a: ^OT_Tensor) -> ^OT_Tensor ---
	ot_tensor_argmax :: proc(a: ^OT_Tensor, dim: i64, keepdim: bool) -> ^OT_Tensor ---

	ot_grad_enabled :: proc() -> bool ---
	ot_set_grad_enabled :: proc(enabled: bool) -> bool ---
	ot_tensor_set_requires_grad :: proc(t: ^OT_Tensor, requires_grad: bool) -> bool ---
	ot_tensor_retain_grad :: proc(t: ^OT_Tensor) -> bool ---
	ot_tensor_backward :: proc(t: ^OT_Tensor, gradient: ^OT_Tensor) -> bool ---
	ot_tensor_backward_ex :: proc(t: ^OT_Tensor, gradient: ^OT_Tensor, retain_graph: bool, create_graph: bool) -> bool ---
	ot_tensor_zero_grad :: proc(t: ^OT_Tensor) -> bool ---
	ot_tensor_clear_grad :: proc(t: ^OT_Tensor) -> bool ---
	ot_tensor_has_grad :: proc(t: ^OT_Tensor) -> i32 ---
	ot_tensor_grad :: proc(t: ^OT_Tensor) -> ^OT_Tensor ---
}
