// LibTorch provider: primitive acceleration beneath the Odin-owned execution
// contract. No public differentiation or metadata semantics are delegated here.
package torch

import "core:c"
import "core:strings"
import "odintorch:core"

@(private = "file")
libtorch_error_string :: proc() -> string {
	if msg := ot_last_error(); msg != nil {
		return strings.clone(string(msg))
	}
	return strings.clone("OdinTORCH: LibTorch primitive failed without an error message")
}

@(private = "file")
libtorch_release_handle :: proc(h: rawptr) {
	if h != nil {
		ot_tensor_free(cast(^OT_Tensor)h)
	}
}

@(private = "file")
libtorch_shape_ptr :: proc(shape: []i64) -> [^]i64 {
	if len(shape) == 0 {
		return nil
	}
	return raw_data(shape)
}

@(private = "file")
libtorch_handle_of :: proc(e: ^core.Tensor_Entry) -> (^OT_Tensor, string) {
	s, ok := core.get_storage(e.storage)
	if !ok || s.native_handle == nil {
		return nil, strings.clone("OdinTORCH: LibTorch tensor has no provider handle")
	}
	return cast(^OT_Tensor)s.native_handle, ""
}

@(private = "file")
libtorch_register :: proc(h: ^OT_Tensor, req: ^core.Exec_Request) -> (core.Tensor_Id, string) {
	if h == nil {
		return core.Tensor_Id{}, libtorch_error_string()
	}
	tid := core.register_external_tensor(
		.LibTorch,
		rawptr(h),
		libtorch_release_handle,
		req.out_shape,
		req.out_strides,
		req.out_offset,
		req.out_dtype,
		req.out_device,
	)
	return tid, ""
}

@(private = "file")
libtorch_ensure_contiguous :: proc(h: ^OT_Tensor) -> ^OT_Tensor {
	if h == nil {
		return nil
	}
	out := ot_tensor_contiguous(h)
	if out == nil {
		ot_tensor_free(h)
		return nil
	}
	ot_tensor_free(h)
	return out
}

@(private = "file")
libtorch_execute :: proc(req: ^core.Exec_Request) -> (core.Tensor_Id, string) {
	switch req.op {
	case .Create_From_Bytes:
		data_ptr: rawptr = nil
		if len(req.data) > 0 {
			data_ptr = raw_data(req.data)
		}
		sp := libtorch_shape_ptr(req.out_shape)
		rank := c.size_t(len(req.out_shape))
		h: ^OT_Tensor = nil
		switch req.out_dtype {
		case .F32:
			h = ot_tensor_from_f32(cast([^]f32)data_ptr, sp, rank, i32(req.out_dtype), i32(req.out_device.kind), req.out_device.index, false)
		case .F64:
			h = ot_tensor_from_f64(cast([^]f64)data_ptr, sp, rank, i32(req.out_dtype), i32(req.out_device.kind), req.out_device.index, false)
		case .I64:
			h = ot_tensor_from_i64(cast([^]i64)data_ptr, sp, rank, i32(req.out_dtype), i32(req.out_device.kind), req.out_device.index, false)
		case .I32:
			h = ot_tensor_from_i32(cast([^]i32)data_ptr, sp, rank, i32(req.out_dtype), i32(req.out_device.kind), req.out_device.index, false)
		}
		return libtorch_register(h, req)
	case .Clone:
		a, aok := core.get_tensor(req.inputs[0])
		if !aok { return core.Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
		ah, h_err := libtorch_handle_of(a)
		if h_err != "" { return core.Tensor_Id{}, h_err }
		return libtorch_register(ot_tensor_clone(ah), req)
	case .Reshape:
		a, aok := core.get_tensor(req.inputs[0])
		if !aok { return core.Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
		ah, herr := libtorch_handle_of(a)
		if herr != "" { return core.Tensor_Id{}, herr }
		h := ot_tensor_reshape(ah, libtorch_shape_ptr(req.out_shape), c.size_t(len(req.out_shape)))
		if h != nil && !core.is_contiguous_layout(a.shape, a.strides) {
			h = libtorch_ensure_contiguous(h)
		}
		return libtorch_register(h, req)
	case .Transpose:
		a, aok := core.get_tensor(req.inputs[0])
		if !aok { return core.Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
		ah, herr := libtorch_handle_of(a)
		if herr != "" { return core.Tensor_Id{}, herr }
		return libtorch_register(ot_tensor_transpose(ah, req.dim0, req.dim1), req)
	case .Contiguous:
		a, aok := core.get_tensor(req.inputs[0])
		if !aok { return core.Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
		ah, herr := libtorch_handle_of(a)
		if herr != "" { return core.Tensor_Id{}, herr }
		return libtorch_register(ot_tensor_contiguous(ah), req)
	case .To_Dtype:
		a, aok := core.get_tensor(req.inputs[0])
		if !aok { return core.Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
		ah, herr := libtorch_handle_of(a)
		if herr != "" { return core.Tensor_Id{}, herr }
		h := ot_tensor_to_dtype(ah, i32(req.out_dtype))
		if h != nil && !core.is_contiguous_layout(a.shape, a.strides) {
			h = libtorch_ensure_contiguous(h)
		}
		return libtorch_register(h, req)
	case .To_Device:
		a, aok := core.get_tensor(req.inputs[0])
		if !aok { return core.Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
		ah, herr := libtorch_handle_of(a)
		if herr != "" { return core.Tensor_Id{}, herr }
		return libtorch_register(ot_tensor_to_device(ah, i32(req.out_device.kind), req.out_device.index), req)
	case .Slice:
		a, aok := core.get_tensor(req.inputs[0])
		if !aok { return core.Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
		ah, herr := libtorch_handle_of(a)
		if herr != "" { return core.Tensor_Id{}, herr }
		return libtorch_register(ot_tensor_slice(ah, req.axis, req.start, req.end, req.step), req)
	case .Index_Select:
		a, aok := core.get_tensor(req.inputs[0])
		if !aok { return core.Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
		idx, iok := core.get_tensor(req.inputs[1])
		if !iok { return core.Tensor_Id{}, strings.clone("OdinTORCH: stale index Tensor") }
		ah, herr := libtorch_handle_of(a)
		if herr != "" { return core.Tensor_Id{}, herr }
		ih, iherr := libtorch_handle_of(idx)
		if iherr != "" { return core.Tensor_Id{}, iherr }
		return libtorch_register(ot_tensor_index_select(ah, req.axis, ih), req)
	case .Binary:
		a, aok := core.get_tensor(req.inputs[0])
		if !aok { return core.Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor a") }
		b, bok := core.get_tensor(req.inputs[1])
		if !bok { return core.Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor b") }
		ah, aherr := libtorch_handle_of(a)
		if aherr != "" { return core.Tensor_Id{}, aherr }
		bh, bherr := libtorch_handle_of(b)
		if bherr != "" { return core.Tensor_Id{}, bherr }
		h: ^OT_Tensor = nil
		switch req.binary_op {
		case .Add: h = ot_tensor_add(ah, bh)
		case .Sub: h = ot_tensor_sub(ah, bh)
		case .Mul: h = ot_tensor_mul(ah, bh)
		case .Div: h = ot_tensor_div(ah, bh)
		}
		return libtorch_register(h, req)
	case .Scalar:
		a, aok := core.get_tensor(req.inputs[0])
		if !aok { return core.Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
		ah, herr := libtorch_handle_of(a)
		if herr != "" { return core.Tensor_Id{}, herr }
		if req.scalar_kind == .Integer {
			h: ^OT_Tensor = nil
			switch req.binary_op {
			case .Add: h = ot_tensor_add_scalar_i64(ah, req.scalar_i64)
			case .Sub: h = ot_tensor_sub_scalar_i64(ah, req.scalar_i64)
			case .Mul: h = ot_tensor_mul_scalar_i64(ah, req.scalar_i64)
			case .Div: return core.Tensor_Id{}, strings.clone("OdinTORCH: integer scalar division is not supported")
			}
			return libtorch_register(h, req)
		}
		temp: ^OT_Tensor = nil
		if a.dtype != req.out_dtype {
			temp = ot_tensor_to_dtype(ah, i32(req.out_dtype))
			if temp == nil { return core.Tensor_Id{}, libtorch_error_string() }
			ah = temp
		}
		h: ^OT_Tensor = nil
		if req.is_pow {
			h = ot_tensor_pow_scalar(ah, req.scalar)
		} else {
			switch req.binary_op {
			case .Add: h = ot_tensor_add_scalar(ah, req.scalar)
			case .Sub: h = ot_tensor_sub_scalar(ah, req.scalar)
			case .Mul: h = ot_tensor_mul_scalar(ah, req.scalar)
			case .Div: h = ot_tensor_div_scalar(ah, req.scalar)
			}
		}
		if temp != nil { ot_tensor_free(temp) }
		return libtorch_register(h, req)
	case .Unary:
		a, aok := core.get_tensor(req.inputs[0])
		if !aok { return core.Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
		ah, herr := libtorch_handle_of(a)
		if herr != "" { return core.Tensor_Id{}, herr }
		h: ^OT_Tensor = nil
		switch req.unary_op {
		case .Neg: h = ot_tensor_neg(ah)
		case .Abs: h = ot_tensor_abs(ah)
		case .Exp: h = ot_tensor_exp(ah)
		case .Log: h = ot_tensor_log(ah)
		case .Sqrt: h = ot_tensor_sqrt(ah)
		case .Sin: h = ot_tensor_sin(ah)
		case .Cos: h = ot_tensor_cos(ah)
		}
		return libtorch_register(h, req)
	case .Matmul:
		a, aok := core.get_tensor(req.inputs[0])
		if !aok { return core.Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor a") }
		b, bok := core.get_tensor(req.inputs[1])
		if !bok { return core.Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor b") }
		ah, aherr := libtorch_handle_of(a)
		if aherr != "" { return core.Tensor_Id{}, aherr }
		bh, bherr := libtorch_handle_of(b)
		if bherr != "" { return core.Tensor_Id{}, bherr }
		return libtorch_register(ot_tensor_matmul(ah, bh), req)
	case .Sum_All:
		a, aok := core.get_tensor(req.inputs[0])
		if !aok { return core.Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
		ah, herr := libtorch_handle_of(a)
		if herr != "" { return core.Tensor_Id{}, herr }
		return libtorch_register(ot_tensor_sum_all(ah), req)
	case .Sum_Dim:
		a, aok := core.get_tensor(req.inputs[0])
		if !aok { return core.Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
		ah, herr := libtorch_handle_of(a)
		if herr != "" { return core.Tensor_Id{}, herr }
		return libtorch_register(ot_tensor_sum_dim(ah, req.axis, req.keepdim), req)
	case .Mean_All:
		a, aok := core.get_tensor(req.inputs[0])
		if !aok { return core.Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
		ah, herr := libtorch_handle_of(a)
		if herr != "" { return core.Tensor_Id{}, herr }
		return libtorch_register(ot_tensor_mean_all(ah), req)
	case .Mean_Dim:
		a, aok := core.get_tensor(req.inputs[0])
		if !aok { return core.Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
		ah, herr := libtorch_handle_of(a)
		if herr != "" { return core.Tensor_Id{}, herr }
		return libtorch_register(ot_tensor_mean_dim(ah, req.axis, req.keepdim), req)
	case .Min_All:
		a, aok := core.get_tensor(req.inputs[0])
		if !aok { return core.Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
		ah, herr := libtorch_handle_of(a)
		if herr != "" { return core.Tensor_Id{}, herr }
		return libtorch_register(ot_tensor_min_all(ah), req)
	case .Max_All:
		a, aok := core.get_tensor(req.inputs[0])
		if !aok { return core.Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
		ah, herr := libtorch_handle_of(a)
		if herr != "" { return core.Tensor_Id{}, herr }
		return libtorch_register(ot_tensor_max_all(ah), req)
	case .Argmax:
		a, aok := core.get_tensor(req.inputs[0])
		if !aok { return core.Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
		ah, herr := libtorch_handle_of(a)
		if herr != "" { return core.Tensor_Id{}, herr }
		return libtorch_register(ot_tensor_argmax(ah, req.axis, req.keepdim), req)
	}
	return core.Tensor_Id{}, strings.clone("OdinTORCH: unsupported LibTorch execution request")
}

@(private = "file")
libtorch_inspect_output :: proc(tid: core.Tensor_Id) -> (core.Actual_Output_Metadata, string) {
	m := core.Actual_Output_Metadata{}
	e, ok := core.get_tensor(tid)
	if !ok {
		return m, strings.clone("OdinTORCH: LibTorch provider cannot inspect stale tensor")
	}
	ah, herr := libtorch_handle_of(e)
	if herr != "" {
		return m, herr
	}
	cm := OT_Tensor_Metadata{}
	if !ot_tensor_inspect_metadata(ah, &cm) {
		return m, libtorch_error_string()
	}
	if cm.rank < 0 || cm.rank > 64 {
		return m, strings.clone("OdinTORCH: LibTorch reported invalid metadata rank")
	}
	m.backend = .LibTorch
	m.dtype = core.DType(cm.dtype)
	m.device = core.Device{kind = core.Device_Kind(cm.device_kind), index = i32(cm.device_index)}
	m.rank = int(cm.rank)
	m.offset = cm.storage_offset
	m.numel = cm.numel
	for i in 0 ..< m.rank {
		m.shape[i] = cm.shape[i]
		m.strides[i] = cm.strides[i]
	}
	return m, ""
}

@(private = "file")
libtorch_copy_bytes :: proc(t: ^core.Tensor_Entry, out: []u8) -> string {
	ah, herr := libtorch_handle_of(t)
	if herr != "" { return herr }
	if len(out) == 0 {
		return ""
	}
	if !ot_tensor_copy_data(ah, raw_data(out), c.size_t(len(out))) {
		return libtorch_error_string()
	}
	return ""
}

@(private = "file")
libtorch_mutate_zero :: proc(t: ^core.Tensor_Entry) -> string {
	ah, herr := libtorch_handle_of(t)
	if herr != "" { return herr }
	if !ot_tensor_zero_data(ah) {
		return libtorch_error_string()
	}
	return ""
}

@(private = "file")
libtorch_storage_capabilities :: proc "contextless" () -> core.Storage_Capabilities {
	return core.Storage_Capabilities{
		name = "LibTorch CPU storage (C ABI v1)",
		backend = .LibTorch,
		supports_f32 = true,
		supports_f64 = true,
		supports_i64 = true,
		supports_i32 = true,
		supports_copy_bytes = true,
		supports_mutate_zero = true,
	}
}

@(private = "file")
libtorch_kernel_capabilities :: proc "contextless" () -> core.Kernel_Capabilities {
	return core.Kernel_Capabilities{
		name = "LibTorch CPU kernels (C ABI v1)",
		provider_id = "libtorch_cpu",
		supports_f32 = true,
		supports_f64 = true,
		supports_i64 = true,
		supports_i32 = true,
		supports_elementwise = true,
		supports_scalar = true,
		supports_matmul = true,
		supports_reductions = true,
		supports_grad = true,
		failure_isolation = false,
	}
}

@(private = "file")
libtorch_provider_ops :: proc "contextless" () -> core.Provider_Ops {
	return core.Provider_Ops{
		backend = .LibTorch,
		storage_capabilities = libtorch_storage_capabilities,
		kernel_capabilities = libtorch_kernel_capabilities,
		execute = libtorch_execute,
		copy_bytes = libtorch_copy_bytes,
		mutate_zero = libtorch_mutate_zero,
		inspect_output = libtorch_inspect_output,
	}
}

@(init)
init_libtorch_provider :: proc "contextless" () {
	_ = core.register_provider(libtorch_provider_ops())
}
