// Odin-owned reverse-mode automatic differentiation and differentiable
// computational operations over the native CPU reference provider (and
// pluggable accelerated kernels such as Futhark).
package core

import "core:fmt"
import "core:math"
import "core:mem"
import "core:slice"
import "core:strings"

@(private = "file")
g_grad_enabled := true

No_Grad_Guard :: struct {
	previous: bool,
}

grad_enabled :: proc() -> bool {
	return g_grad_enabled
}

set_grad_enabled :: proc(enabled: bool) -> bool {
	prev := g_grad_enabled
	g_grad_enabled = enabled
	return prev
}

begin_no_grad :: proc() -> No_Grad_Guard {
	return No_Grad_Guard{previous = set_grad_enabled(false)}
}

end_no_grad :: proc(g: No_Grad_Guard) {
	_ = set_grad_enabled(g.previous)
}

Grad_Op :: enum {
	Add,
	Sub,
	Mul,
	Div,
	Matmul,
	Add_Scalar,
	Sub_Scalar,
	Mul_Scalar,
	Div_Scalar,
	Pow_Scalar,
	Neg,
	Abs,
	Exp,
	Log,
	Sqrt,
	Sin,
	Cos,
	Sum_All,
	Sum_Dim,
	Mean_All,
	Mean_Dim,
	Reshape,
	Transpose,
	Futhark_Saxpy,
	Futhark_Row_Sum,
	Clone,
	Contiguous,
	To_Dtype,
	To_Device,
	Slice,
	Index_Select,
}

Grad_Node :: struct {
	ref_count:    int,
	op:           Grad_Op,
	inputs:       [2]Tensor_Id,
	num_inputs:   int,
	saved:        [2]Tensor_Id,
	num_saved:    int,
	next_nodes:   [2]^Grad_Node,
	scalar:       f64,
	axis:         i64,
	keepdim:      bool,
	dim0:         i64,
	dim1:         i64,
	start:        i64,
	step:         i64,
	input_shapes: [2][]i64,
	result_shape: []i64,
	output_id:    Tensor_Id, // non-owning weak reference for retained non-leaf grad check
}

retain_grad_node :: proc(n: ^Grad_Node) -> ^Grad_Node {
	if n != nil {
		n.ref_count += 1
	}
	return n
}

release_grad_node :: proc(np: ^^Grad_Node) {
	if np == nil || np^ == nil {
		return
	}
	n := np^
	np^ = nil
	n.ref_count -= 1
	if n.ref_count <= 0 {
		for i in 0 ..< n.num_saved {
			release_tensor(&n.saved[i])
		}
		for i in 0 ..< n.num_inputs {
			release_grad_node(&n.next_nodes[i])
			if n.input_shapes[i] != nil {
				delete(n.input_shapes[i])
			}
			// Release retained leaf/input references held by the graph node.
			release_tensor(&n.inputs[i])
		}
		if n.result_shape != nil {
			delete(n.result_shape)
			n.result_shape = nil
		}
		free(n)
	}
}

@(private = "file")
make_grad_node :: proc(op: Grad_Op, out_id: Tensor_Id) -> ^Grad_Node {
	n := new(Grad_Node)
	n.ref_count = 1
	n.op = op
	n.output_id = out_id
	return n
}

@(private = "file")
attach_input :: proc(node: ^Grad_Node, slot: int, tid: Tensor_Id) {
	e, ok := get_tensor(tid)
	if !ok {
		return
	}
	retained, _ := retain_tensor(tid)
	node.inputs[slot] = retained
	node.input_shapes[slot] = slice.clone(e.shape)
	if e.grad_node != nil {
		node.next_nodes[slot] = retain_grad_node(e.grad_node)
	}
	if slot + 1 > node.num_inputs {
		node.num_inputs = slot + 1
	}
}

@(private = "file")
save_tensor :: proc(node: ^Grad_Node, slot: int, tid: Tensor_Id) {
	retained, ok := retain_tensor(tid)
	if ok {
		node.saved[slot] = retained
		if slot + 1 > node.num_saved {
			node.num_saved = slot + 1
		}
	}
}

// Tracked Odin-owned forward operations --------------------------------------

op_binary :: proc(a_id, b_id: Tensor_Id, op: Binary_Op) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor a") }
	b, bok := get_tensor(b_id)
	if !bok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor b") }

	out_id, err := prim_binary(a_id, b_id, op)
	if err != "" { return Tensor_Id{}, err }

	if g_grad_enabled && (a.requires_grad || b.requires_grad) {
		out_e, _ := get_tensor(out_id)
		out_e.requires_grad = true
		out_e.is_leaf = false
		gop: Grad_Op
		switch op {
		case .Add: gop = .Add
		case .Sub: gop = .Sub
		case .Mul: gop = .Mul
		case .Div: gop = .Div
		}
		node := make_grad_node(gop, out_id)
		attach_input(node, 0, a_id)
		attach_input(node, 1, b_id)
		if op == .Mul || op == .Div {
			save_tensor(node, 0, a_id)
			save_tensor(node, 1, b_id)
		}
		out_e.grad_node = node
	}
	return out_id, ""
}

// Kernel-provider tensor operations ------------------------------------------
// Kernel-only providers compute raw output bytes through core.kernel_dispatch.
// Odin validates the actual kernel output, creates the result tensor using the
// input tensors' storage provider, and attaches Odin-owned differentiation.

@(private = "file")
create_kernel_f32_result :: proc(backend: Backend_Kind, res: ^Kernel_Result, shape: []i64, device: Device) -> (Tensor_Id, string) {
	defer kernel_result_destroy(res)
	return create_f32_from_bytes(backend, res.data, shape, device)
}

op_kernel_vector_add :: proc(provider_id: string, a_id, b_id: Tensor_Id) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor a") }
	b, bok := get_tensor(b_id)
	if !bok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor b") }
	if a.dtype != .F32 || b.dtype != .F32 {
		return Tensor_Id{}, strings.clone("OdinTORCH: kernel vector_add requires F32 tensors")
	}
	if len(a.shape) != 1 || len(b.shape) != 1 || a.shape[0] != b.shape[0] {
		return Tensor_Id{}, strings.clone("OdinTORCH: kernel vector_add requires equal-length 1-D tensors")
	}
	if a.backend != b.backend || a.device != b.device {
		return Tensor_Id{}, strings.clone("OdinTORCH: kernel vector_add operands must share storage provider and device")
	}
	a_data, aerr := prim_to_f32_slice(a_id)
	if aerr != "" { return Tensor_Id{}, aerr }
	defer delete(a_data)
	b_data, berr := prim_to_f32_slice(b_id)
	if berr != "" { return Tensor_Id{}, berr }
	defer delete(b_data)
	shape := []i64{a.shape[0]}
	defer delete(shape)
	req := Kernel_Request{
		op = .Vector_Add, dtype = .F32, device = a.device,
		inputs = [2][]u8{mem.slice_to_bytes(a_data), mem.slice_to_bytes(b_data)},
		input_count = 2, out_shape = shape,
	}
	res, err := kernel_dispatch(provider_id, &req)
	if err != "" { return Tensor_Id{}, err }
	out_id, cerr := create_kernel_f32_result(a.backend, &res, shape, a.device)
	if cerr != "" { return Tensor_Id{}, cerr }
	if g_grad_enabled && (a.requires_grad || b.requires_grad) {
		out_e, _ := get_tensor(out_id)
		out_e.requires_grad = true
		out_e.is_leaf = false
		node := make_grad_node(.Add, out_id)
		attach_input(node, 0, a_id)
		attach_input(node, 1, b_id)
		out_e.grad_node = node
	}
	return out_id, ""
}

op_kernel_saxpy :: proc(provider_id: string, alpha: f32, x_id, y_id: Tensor_Id) -> (Tensor_Id, string) {
	x, xok := get_tensor(x_id)
	if !xok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor x") }
	y, yok := get_tensor(y_id)
	if !yok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor y") }
	if x.dtype != .F32 || y.dtype != .F32 {
		return Tensor_Id{}, strings.clone("OdinTORCH: kernel saxpy requires F32 tensors")
	}
	if !shapes_equal(x.shape, y.shape) {
		return Tensor_Id{}, strings.clone("OdinTORCH: kernel saxpy requires matching tensor shapes")
	}
	if x.backend != y.backend || x.device != y.device {
		return Tensor_Id{}, strings.clone("OdinTORCH: kernel saxpy operands must share storage provider and device")
	}
	x_data, xerr := prim_to_f32_slice(x_id)
	if xerr != "" { return Tensor_Id{}, xerr }
	defer delete(x_data)
	y_data, yerr := prim_to_f32_slice(y_id)
	if yerr != "" { return Tensor_Id{}, yerr }
	defer delete(y_data)
	shape := slice.clone(x.shape)
	defer delete(shape)
	req := Kernel_Request{
		op = .Saxpy, dtype = .F32, device = x.device,
		inputs = [2][]u8{mem.slice_to_bytes(x_data), mem.slice_to_bytes(y_data)},
		input_count = 2, out_shape = shape, alpha = alpha,
	}
	res, err := kernel_dispatch(provider_id, &req)
	if err != "" { return Tensor_Id{}, err }
	out_id, cerr := create_kernel_f32_result(x.backend, &res, shape, x.device)
	if cerr != "" { return Tensor_Id{}, cerr }
	if g_grad_enabled && (x.requires_grad || y.requires_grad) {
		out_e, _ := get_tensor(out_id)
		out_e.requires_grad = true
		out_e.is_leaf = false
		node := make_grad_node(.Futhark_Saxpy, out_id)
		node.scalar = f64(alpha)
		attach_input(node, 0, x_id)
		attach_input(node, 1, y_id)
		out_e.grad_node = node
	}
	return out_id, ""
}

op_kernel_row_sum :: proc(provider_id: string, x_id: Tensor_Id) -> (Tensor_Id, string) {
	x, xok := get_tensor(x_id)
	if !xok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	if x.dtype != .F32 || len(x.shape) != 2 {
		return Tensor_Id{}, strings.clone("OdinTORCH: kernel row_sum requires a 2-D F32 tensor")
	}
	m := x.shape[0]
	n := x.shape[1]
	if m != 0 && n > i64(max(int) / size_of(f32)) / m {
		return Tensor_Id{}, strings.clone("OdinTORCH: kernel row_sum input byte size overflows int")
	}
	data, derr := prim_to_f32_slice(x_id)
	if derr != "" { return Tensor_Id{}, derr }
	defer delete(data)
	shape := []i64{m}
	defer delete(shape)
	req := Kernel_Request{
		op = .Row_Sum, dtype = .F32, device = x.device,
		inputs = [2][]u8{mem.slice_to_bytes(data), nil},
		input_count = 1, out_shape = shape, m = m, n = n,
	}
	res, err := kernel_dispatch(provider_id, &req)
	if err != "" { return Tensor_Id{}, err }
	out_id, cerr := create_kernel_f32_result(x.backend, &res, shape, x.device)
	if cerr != "" { return Tensor_Id{}, cerr }
	if g_grad_enabled && x.requires_grad {
		out_e, _ := get_tensor(out_id)
		out_e.requires_grad = true
		out_e.is_leaf = false
		node := make_grad_node(.Futhark_Row_Sum, out_id)
		node.axis = 1
		node.keepdim = false
		attach_input(node, 0, x_id)
		out_e.grad_node = node
	}
	return out_id, ""
}

op_kernel_matmul :: proc(provider_id: string, a_id, b_id: Tensor_Id) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor a") }
	b, bok := get_tensor(b_id)
	if !bok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor b") }
	if a.dtype != .F32 || b.dtype != .F32 {
		return Tensor_Id{}, strings.clone("OdinTORCH: kernel matmul requires F32 tensors")
	}
	if len(a.shape) != 2 || len(b.shape) != 2 {
		return Tensor_Id{}, strings.clone("OdinTORCH: kernel matmul requires 2-D tensors")
	}
	if a.shape[1] != b.shape[0] {
		return Tensor_Id{}, strings.clone("OdinTORCH: kernel matmul inner dimensions must match")
	}
	if a.backend != b.backend || a.device != b.device {
		return Tensor_Id{}, strings.clone("OdinTORCH: kernel matmul operands must share storage provider and device")
	}
	m := a.shape[0]
	k := a.shape[1]
	n := b.shape[1]
	a_data, aerr := prim_to_f32_slice(a_id)
	if aerr != "" { return Tensor_Id{}, aerr }
	defer delete(a_data)
	b_data, berr := prim_to_f32_slice(b_id)
	if berr != "" { return Tensor_Id{}, berr }
	defer delete(b_data)
	shape := []i64{m, n}
	defer delete(shape)
	req := Kernel_Request{
		op = .Matmul, dtype = .F32, device = a.device,
		inputs = [2][]u8{mem.slice_to_bytes(a_data), mem.slice_to_bytes(b_data)},
		input_count = 2, out_shape = shape, m = m, k = k, n = n,
	}
	res, err := kernel_dispatch(provider_id, &req)
	if err != "" { return Tensor_Id{}, err }
	out_id, cerr := create_kernel_f32_result(a.backend, &res, shape, a.device)
	if cerr != "" { return Tensor_Id{}, cerr }
	if g_grad_enabled && (a.requires_grad || b.requires_grad) {
		out_e, _ := get_tensor(out_id)
		out_e.requires_grad = true
		out_e.is_leaf = false
		node := make_grad_node(.Matmul, out_id)
		attach_input(node, 0, a_id)
		attach_input(node, 1, b_id)
		save_tensor(node, 0, a_id)
		save_tensor(node, 1, b_id)
		out_e.grad_node = node
	}
	return out_id, ""
}

// Futhark-accelerated tracked binary addition (CI01: preserves Odin graph!).
// The caller supplies the raw F32 result slice computed by Futhark; Odin owns
// the output tensor, shape, and differentiation graph node.
op_futhark_add_result :: proc(a_id, b_id: Tensor_Id, result_data: []f32, shape: []i64) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor a") }
	b, bok := get_tensor(b_id)
	if !bok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor b") }

	if a.backend != b.backend || a.device != b.device {
		return Tensor_Id{}, strings.clone("OdinTORCH: Futhark add operands must share provider and device")
	}
	out_shape, berr := broadcast_shapes(a.shape, b.shape)
	if berr != "" { return Tensor_Id{}, berr }
	defer delete(out_shape)
	if !shapes_equal(out_shape, shape) {
		return Tensor_Id{}, strings.clone("OdinTORCH: Futhark add result shape does not match Odin broadcast semantics")
	}
	out_id, err := from_f32_slice(a.backend, result_data, shape, .F32, false, a.device)
	if err != "" { return Tensor_Id{}, err }

	if g_grad_enabled && (a.requires_grad || b.requires_grad) {
		out_e, _ := get_tensor(out_id)
		out_e.requires_grad = true
		out_e.is_leaf = false
		node := make_grad_node(.Add, out_id)
		attach_input(node, 0, a_id)
		attach_input(node, 1, b_id)
		out_e.grad_node = node
	}
	return out_id, ""
}

op_futhark_saxpy_result :: proc(alpha: f32, x_id, y_id: Tensor_Id, result_data: []f32, shape: []i64) -> (Tensor_Id, string) {
	x, xok := get_tensor(x_id)
	if !xok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor x") }
	y, yok := get_tensor(y_id)
	if !yok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor y") }

	if x.backend != y.backend || x.device != y.device {
		return Tensor_Id{}, strings.clone("OdinTORCH: Futhark saxpy operands must share provider and device")
	}
	if !shapes_equal(x.shape, shape) || !shapes_equal(y.shape, shape) {
		return Tensor_Id{}, strings.clone("OdinTORCH: Futhark saxpy result shape must match operands")
	}
	out_id, err := from_f32_slice(x.backend, result_data, shape, .F32, false, x.device)
	if err != "" { return Tensor_Id{}, err }

	if g_grad_enabled && (x.requires_grad || y.requires_grad) {
		out_e, _ := get_tensor(out_id)
		out_e.requires_grad = true
		out_e.is_leaf = false
		node := make_grad_node(.Futhark_Saxpy, out_id)
		node.scalar = f64(alpha)
		attach_input(node, 0, x_id)
		attach_input(node, 1, y_id)
		out_e.grad_node = node
	}
	return out_id, ""
}

op_futhark_row_sum_result :: proc(x_id: Tensor_Id, result_data: []f32, shape: []i64) -> (Tensor_Id, string) {
	x, xok := get_tensor(x_id)
	if !xok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor x") }

	if len(x.shape) != 2 || len(shape) != 1 || shape[0] != x.shape[0] {
		return Tensor_Id{}, strings.clone("OdinTORCH: Futhark row_sum result shape must be [rows]")
	}
	out_id, err := from_f32_slice(x.backend, result_data, shape, .F32, false, x.device)
	if err != "" { return Tensor_Id{}, err }

	if g_grad_enabled && x.requires_grad {
		out_e, _ := get_tensor(out_id)
		out_e.requires_grad = true
		out_e.is_leaf = false
		node := make_grad_node(.Futhark_Row_Sum, out_id)
		node.axis = 1
		node.keepdim = false
		attach_input(node, 0, x_id)
		out_e.grad_node = node
	}
	return out_id, ""
}

op_futhark_matmul_result :: proc(a_id, b_id: Tensor_Id, result_data: []f32, shape: []i64) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor a") }
	b, bok := get_tensor(b_id)
	if !bok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor b") }

	if a.backend != b.backend || a.device != b.device {
		return Tensor_Id{}, strings.clone("OdinTORCH: Futhark matmul operands must share provider and device")
	}
	if len(a.shape) != 2 || len(b.shape) != 2 || a.shape[1] != b.shape[0] ||
	   len(shape) != 2 || shape[0] != a.shape[0] || shape[1] != b.shape[1] {
		return Tensor_Id{}, strings.clone("OdinTORCH: Futhark matmul result shape does not match Odin matmul semantics")
	}
	out_id, err := from_f32_slice(a.backend, result_data, shape, .F32, false, a.device)
	if err != "" { return Tensor_Id{}, err }

	if g_grad_enabled && (a.requires_grad || b.requires_grad) {
		out_e, _ := get_tensor(out_id)
		out_e.requires_grad = true
		out_e.is_leaf = false
		node := make_grad_node(.Matmul, out_id)
		attach_input(node, 0, a_id)
		attach_input(node, 1, b_id)
		save_tensor(node, 0, a_id)
		save_tensor(node, 1, b_id)
		out_e.grad_node = node
	}
	return out_id, ""
}

op_scalar :: proc(a_id: Tensor_Id, scalar: f64, op: Binary_Op, is_pow := false) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }

	out_id, err := prim_scalar(a_id, scalar, op, is_pow)
	if err != "" { return Tensor_Id{}, err }

	if g_grad_enabled && a.requires_grad {
		out_e, _ := get_tensor(out_id)
		out_e.requires_grad = true
		out_e.is_leaf = false
		gop: Grad_Op
		if is_pow {
			gop = .Pow_Scalar
		} else {
			switch op {
			case .Add: gop = .Add_Scalar
			case .Sub: gop = .Sub_Scalar
			case .Mul: gop = .Mul_Scalar
			case .Div: gop = .Div_Scalar
			}
		}
		node := make_grad_node(gop, out_id)
		node.scalar = scalar
		attach_input(node, 0, a_id)
		if is_pow {
			save_tensor(node, 0, a_id)
		}
		out_e.grad_node = node
	}
	return out_id, ""
}

op_scalar_i64 :: proc(a_id: Tensor_Id, scalar: i64, op: Binary_Op) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	if op != .Add && op != .Sub && op != .Mul {
		return Tensor_Id{}, strings.clone("OdinTORCH: integer scalar operations support add, sub and mul")
	}
	out_id, err := prim_scalar_i64(a_id, scalar, op)
	if err != "" { return Tensor_Id{}, err }
	if g_grad_enabled && a.requires_grad {
		out_e, _ := get_tensor(out_id)
		out_e.requires_grad = true
		out_e.is_leaf = false
		gop: Grad_Op
		switch op {
		case .Add: gop = .Add_Scalar
		case .Sub: gop = .Sub_Scalar
		case .Mul: gop = .Mul_Scalar
		case .Div: gop = .Div_Scalar
		}
		node := make_grad_node(gop, out_id)
		node.scalar = f64(f32(scalar)) if out_e.dtype == .F32 else f64(scalar)
		attach_input(node, 0, a_id)
		out_e.grad_node = node
	}
	return out_id, ""
}

op_unary :: proc(a_id: Tensor_Id, op: Unary_Op) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }

	out_id, err := prim_unary(a_id, op)
	if err != "" { return Tensor_Id{}, err }

	if g_grad_enabled && a.requires_grad {
		out_e, _ := get_tensor(out_id)
		out_e.requires_grad = true
		out_e.is_leaf = false
		gop: Grad_Op
		switch op {
		case .Neg:  gop = .Neg
		case .Abs:  gop = .Abs
		case .Exp:  gop = .Exp
		case .Log:  gop = .Log
		case .Sqrt: gop = .Sqrt
		case .Sin:  gop = .Sin
		case .Cos:  gop = .Cos
		}
		node := make_grad_node(gop, out_id)
		attach_input(node, 0, a_id)
		if op == .Exp || op == .Sqrt || op == .Abs || op == .Log || op == .Sin || op == .Cos {
			save_tensor(node, 0, a_id)
		}
		out_e.grad_node = node
	}
	return out_id, ""
}

op_matmul :: proc(a_id, b_id: Tensor_Id) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor a") }
	b, bok := get_tensor(b_id)
	if !bok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor b") }

	out_id, err := prim_matmul(a_id, b_id)
	if err != "" { return Tensor_Id{}, err }

	if g_grad_enabled && (a.requires_grad || b.requires_grad) {
		out_e, _ := get_tensor(out_id)
		out_e.requires_grad = true
		out_e.is_leaf = false
		node := make_grad_node(.Matmul, out_id)
		attach_input(node, 0, a_id)
		attach_input(node, 1, b_id)
		save_tensor(node, 0, a_id)
		save_tensor(node, 1, b_id)
		out_e.grad_node = node
	}
	return out_id, ""
}

op_sum_all :: proc(a_id: Tensor_Id) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }

	out_id, err := prim_sum_all(a_id)
	if err != "" { return Tensor_Id{}, err }

	if g_grad_enabled && a.requires_grad {
		out_e, _ := get_tensor(out_id)
		out_e.requires_grad = true
		out_e.is_leaf = false
		node := make_grad_node(.Sum_All, out_id)
		attach_input(node, 0, a_id)
		out_e.grad_node = node
	}
	return out_id, ""
}

op_mean_all :: proc(a_id: Tensor_Id) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }

	out_id, err := prim_mean_all(a_id)
	if err != "" { return Tensor_Id{}, err }

	if g_grad_enabled && a.requires_grad {
		out_e, _ := get_tensor(out_id)
		out_e.requires_grad = true
		out_e.is_leaf = false
		node := make_grad_node(.Mean_All, out_id)
		n, _ := checked_numel(a.shape)
		node.scalar = f64(n)
		attach_input(node, 0, a_id)
		out_e.grad_node = node
	}
	return out_id, ""
}

op_sum_dim :: proc(a_id: Tensor_Id, dim: i64, keepdim: bool) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	rank := i64(len(a.shape))
	d, derr := normalize_axis(dim, rank, true)
	if derr != "" { return Tensor_Id{}, derr }

	out_id, err := prim_sum_dim(a_id, d, keepdim)
	if err != "" { return Tensor_Id{}, err }

	if g_grad_enabled && a.requires_grad {
		out_e, _ := get_tensor(out_id)
		out_e.requires_grad = true
		out_e.is_leaf = false
		node := make_grad_node(.Sum_Dim, out_id)
		node.axis = d
		node.keepdim = keepdim
		attach_input(node, 0, a_id)
		out_e.grad_node = node
	}
	return out_id, ""
}

op_mean_dim :: proc(a_id: Tensor_Id, dim: i64, keepdim: bool) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	rank := i64(len(a.shape))
	d, derr := normalize_axis(dim, rank, true)
	if derr != "" { return Tensor_Id{}, derr }

	out_id, err := prim_mean_dim(a_id, d, keepdim)
	if err != "" { return Tensor_Id{}, err }

	if g_grad_enabled && a.requires_grad {
		out_e, _ := get_tensor(out_id)
		out_e.requires_grad = true
		out_e.is_leaf = false
		node := make_grad_node(.Mean_Dim, out_id)
		node.axis = d
		node.keepdim = keepdim
		node.scalar = f64(a.shape[d]) if rank > 0 else 1.0
		attach_input(node, 0, a_id)
		out_e.grad_node = node
	}
	return out_id, ""
}

op_reshape :: proc(a_id: Tensor_Id, new_shape: []i64) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }

	out_id, err := prim_reshape(a_id, new_shape)
	if err != "" { return Tensor_Id{}, err }

	if g_grad_enabled && a.requires_grad {
		out_e, _ := get_tensor(out_id)
		out_e.requires_grad = true
		out_e.is_leaf = false
		node := make_grad_node(.Reshape, out_id)
		attach_input(node, 0, a_id)
		out_e.grad_node = node
	}
	return out_id, ""
}

op_transpose :: proc(a_id: Tensor_Id, dim0, dim1: i64) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }

	out_id, err := prim_transpose(a_id, dim0, dim1)
	if err != "" { return Tensor_Id{}, err }

	if g_grad_enabled && a.requires_grad {
		out_e, _ := get_tensor(out_id)
		out_e.requires_grad = true
		out_e.is_leaf = false
		node := make_grad_node(.Transpose, out_id)
		node.dim0 = dim0
		node.dim1 = dim1
		attach_input(node, 0, a_id)
		out_e.grad_node = node
	}
	return out_id, ""
}

op_clone :: proc(a_id: Tensor_Id) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	out_id, err := prim_clone(a_id)
	if err != "" { return Tensor_Id{}, err }
	if g_grad_enabled && a.requires_grad {
		out_e, _ := get_tensor(out_id)
		out_e.requires_grad = true
		out_e.is_leaf = false
		node := make_grad_node(.Clone, out_id)
		attach_input(node, 0, a_id)
		out_e.grad_node = node
	}
	return out_id, ""
}

op_contiguous :: proc(a_id: Tensor_Id) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	out_id, err := prim_contiguous(a_id)
	if err != "" { return Tensor_Id{}, err }
	if g_grad_enabled && a.requires_grad {
		out_e, _ := get_tensor(out_id)
		out_e.requires_grad = true
		out_e.is_leaf = false
		node := make_grad_node(.Contiguous, out_id)
		attach_input(node, 0, a_id)
		out_e.grad_node = node
	}
	return out_id, ""
}

op_to_dtype :: proc(a_id: Tensor_Id, target: DType) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	out_id, err := prim_to_dtype(a_id, target)
	if err != "" { return Tensor_Id{}, err }
	if g_grad_enabled && a.requires_grad {
		out_e, _ := get_tensor(out_id)
		out_e.requires_grad = true
		out_e.is_leaf = false
		node := make_grad_node(.To_Dtype, out_id)
		attach_input(node, 0, a_id)
		out_e.grad_node = node
	}
	return out_id, ""
}

op_to_device :: proc(a_id: Tensor_Id, target: Device) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	out_id, err := prim_to_device(a_id, target)
	if err != "" { return Tensor_Id{}, err }
	if g_grad_enabled && a.requires_grad {
		out_e, _ := get_tensor(out_id)
		out_e.requires_grad = true
		out_e.is_leaf = false
		node := make_grad_node(.To_Device, out_id)
		attach_input(node, 0, a_id)
		out_e.grad_node = node
	}
	return out_id, ""
}

op_slice :: proc(a_id: Tensor_Id, dim, start, end: i64, step: i64 = 1) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	if step <= 0 { return Tensor_Id{}, strings.clone("OdinTORCH: slice step must be positive") }
	rank := i64(len(a.shape))
	d, derr := normalize_axis(dim, rank, false)
	if derr != "" { return Tensor_Id{}, derr }
	dim_len := a.shape[d]
	s := start
	e := end
	if s < 0 { s += dim_len }
	if e < 0 { e += dim_len }
	if s < 0 { s = 0 }
	if s > dim_len { s = dim_len }
	if e < s { e = s }
	if e > dim_len { e = dim_len }
	out_id, err := prim_slice(a_id, dim, start, end, step)
	if err != "" { return Tensor_Id{}, err }
	if g_grad_enabled && a.requires_grad {
		out_e, _ := get_tensor(out_id)
		out_e.requires_grad = true
		out_e.is_leaf = false
		node := make_grad_node(.Slice, out_id)
		node.axis = d
		node.start = s
		node.step = step
		node.result_shape = slice.clone(out_e.shape)
		attach_input(node, 0, a_id)
		out_e.grad_node = node
	}
	return out_id, ""
}

op_index_select :: proc(a_id: Tensor_Id, dim: i64, index_id: Tensor_Id) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	idx_e, iok := get_tensor(index_id)
	if !iok { return Tensor_Id{}, strings.clone("OdinTORCH: stale index Tensor") }
	rank := i64(len(a.shape))
	d, derr := normalize_axis(dim, rank, false)
	if derr != "" { return Tensor_Id{}, derr }
	out_id, err := prim_index_select(a_id, dim, index_id)
	if err != "" { return Tensor_Id{}, err }
	if g_grad_enabled && a.requires_grad {
		out_e, _ := get_tensor(out_id)
		out_e.requires_grad = true
		out_e.is_leaf = false
		node := make_grad_node(.Index_Select, out_id)
		node.axis = d
		node.result_shape = slice.clone(out_e.shape)
		attach_input(node, 0, a_id)
		save_tensor(node, 0, index_id)
		out_e.grad_node = node
	}
	_ = idx_e
	return out_id, ""
}

op_detach :: proc(a_id: Tensor_Id) -> (Tensor_Id, string) {
	return prim_detach(a_id)
}

op_min_all :: proc(a_id: Tensor_Id) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	if g_grad_enabled && a.requires_grad {
		return Tensor_Id{}, strings.clone("OdinTORCH: min_all is not differentiable; detach or disable grad")
	}
	return prim_min_all(a_id)
}

op_max_all :: proc(a_id: Tensor_Id) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	if g_grad_enabled && a.requires_grad {
		return Tensor_Id{}, strings.clone("OdinTORCH: max_all is not differentiable; detach or disable grad")
	}
	return prim_max_all(a_id)
}

op_argmax :: proc(a_id: Tensor_Id, dim: i64, keepdim := false) -> (Tensor_Id, string) {
	a, aok := get_tensor(a_id)
	if !aok { return Tensor_Id{}, strings.clone("OdinTORCH: stale Tensor") }
	if g_grad_enabled && a.requires_grad {
		return Tensor_Id{}, strings.clone("OdinTORCH: argmax is not differentiable; detach or disable grad")
	}
	return prim_argmax(a_id, dim, keepdim)
}

op_set_requires_grad :: proc(tid: Tensor_Id, value: bool) -> string {
	e, ok := get_tensor(tid)
	if !ok { return strings.clone("OdinTORCH: stale Tensor") }
	if value && !is_floating_dtype(e.dtype) {
		return strings.clone("OdinTORCH: only floating-point tensors can require gradients")
	}
	if !e.is_leaf {
		return strings.clone("OdinTORCH: cannot change requires_grad on a non-leaf tensor; use detach instead")
	}
	e.requires_grad = value
	return ""
}

// Gradient accumulation, retention, zeroing, clearing ------------------------

op_retain_grad :: proc(tid: Tensor_Id) -> string {
	e, ok := get_tensor(tid)
	if !ok { return strings.clone("OdinTORCH: stale Tensor") }
	if !e.requires_grad {
		return strings.clone("OdinTORCH: cannot retain_grad on a tensor that does not require grad")
	}
	e.retains_grad = true
	return ""
}

op_zero_grad :: proc(tid: Tensor_Id) -> string {
	e, ok := get_tensor(tid)
	if !ok { return strings.clone("OdinTORCH: stale Tensor") }
	if e.grad_id.generation == 0 {
		return ""
	}
	ge, gok := get_tensor(e.grad_id)
	if !gok {
		e.grad_id = Tensor_Id{}
		return ""
	}
	_ = ge
	if err := prim_mutate_zero(e.grad_id); err != "" {
		return err
	}
	return ""
}

op_clear_grad :: proc(tid: Tensor_Id) -> string {
	e, ok := get_tensor(tid)
	if !ok { return strings.clone("OdinTORCH: stale Tensor") }
	if e.grad_id.generation != 0 {
		gid := e.grad_id
		e.grad_id = Tensor_Id{}
		release_tensor(&gid)
	}
	return ""
}

op_has_grad :: proc(tid: Tensor_Id) -> (bool, string) {
	e, ok := get_tensor(tid)
	if !ok { return false, strings.clone("OdinTORCH: stale Tensor") }
	if !e.is_leaf && !e.retains_grad {
		return false, ""
	}
	return e.grad_id.generation != 0, ""
}

op_grad :: proc(tid: Tensor_Id) -> (Tensor_Id, bool, string) {
	e, ok := get_tensor(tid)
	if !ok { return Tensor_Id{}, false, strings.clone("OdinTORCH: stale Tensor") }
	if !e.is_leaf && !e.retains_grad {
		return Tensor_Id{}, false, ""
	}
	if e.grad_id.generation == 0 {
		return Tensor_Id{}, false, ""
	}
	retained, rok := retain_tensor(e.grad_id)
	if !rok {
		return Tensor_Id{}, false, ""
	}
	return retained, true, ""
}

// Reverse-mode backward pass -------------------------------------------------

@(private = "file")
reduce_grad_to_shape :: proc(grad_id: Tensor_Id, target_shape: []i64) -> (Tensor_Id, string) {
	g, gok := get_tensor(grad_id)
	if !gok { return Tensor_Id{}, strings.clone("OdinTORCH: stale grad tensor") }
	if shapes_equal(g.shape, target_shape) {
		retained, _ := retain_tensor(grad_id)
		return retained, ""
	}
	cur, _ := retain_tensor(grad_id)
	// Sum extra leading dimensions
	for len(get_tensor_shape_helper(cur)) > len(target_shape) {
		next, err := op_sum_dim(cur, 0, false)
		release_tensor(&cur)
		if err != "" { return Tensor_Id{}, err }
		cur = next
	}
	// Sum broadcasted size-1 dimensions
	for i in 0 ..< len(target_shape) {
		cs := get_tensor_shape_helper(cur)
		if target_shape[i] == 1 && cs[i] != 1 {
			next, err := op_sum_dim(cur, i64(i), true)
			release_tensor(&cur)
			if err != "" { return Tensor_Id{}, err }
			cur = next
		}
	}
	return cur, ""
}

@(private = "file")
get_tensor_shape_helper :: proc(tid: Tensor_Id) -> []i64 {
	e, ok := get_tensor(tid)
	if !ok { return nil }
	return e.shape
}

@(private = "file")
accumulate_grad :: proc(target_id: Tensor_Id, incoming_id: Tensor_Id, target_shape: []i64, node_map: ^map[^Grad_Node]Tensor_Id) -> string {
	target, tok := get_tensor(target_id)
	if !tok || !target.requires_grad {
		return ""
	}
	reduced, rerr := reduce_grad_to_shape(incoming_id, target_shape)
	if rerr != "" { return rerr }

	if target.grad_node != nil {
		// Accumulate for intermediate node in topological map
		if existing, has := node_map[target.grad_node]; has {
			summed, serr := op_binary(existing, reduced, .Add)
			release_tensor(&existing)
			release_tensor(&reduced)
			if serr != "" { return serr }
			node_map[target.grad_node] = summed
		} else {
			retained, _ := retain_tensor(reduced)
			node_map[target.grad_node] = retained
			release_tensor(&reduced)
		}
		// Also store into .grad if retain_grad() was requested on this non-leaf
		if target.retains_grad {
			if target.grad_id.generation == 0 {
				retained, _ := retain_tensor(node_map[target.grad_node])
				target.grad_id = retained
			} else {
				summed, serr := op_binary(target.grad_id, node_map[target.grad_node], .Add)
				if serr != "" { return serr }
				old := target.grad_id
				target.grad_id = summed
				release_tensor(&old)
			}
		}
	} else {
		// Leaf tensor: accumulate directly into target.grad_id
		if target.grad_id.generation == 0 {
			target.grad_id = reduced
		} else {
			summed, serr := op_binary(target.grad_id, reduced, .Add)
			release_tensor(&reduced)
			if serr != "" { return serr }
			old := target.grad_id
			target.grad_id = summed
			release_tensor(&old)
		}
	}
	return ""
}

@(private = "file")
topo_visit :: proc(node: ^Grad_Node, visited: ^map[^Grad_Node]bool, order: ^[dynamic]^Grad_Node) {
	if node == nil || node in visited {
		return
	}
	visited[node] = true
	for i in 0 ..< node.num_inputs {
		topo_visit(node.next_nodes[i], visited, order)
	}
	append(order, node)
}

op_backward_ex :: proc(
	t_id: Tensor_Id,
	gradient: Maybe(Tensor_Id) = nil,
	retain_graph := false,
	create_graph := false,
) -> string {
	t, tok := get_tensor(t_id)
	if !tok {
		return strings.clone("OdinTORCH: use of an uninitialized or destroyed Tensor")
	}
	if !t.requires_grad {
		return strings.clone("OdinTORCH: tensor does not require grad and does not have a grad_fn")
	}

	var_seed: Tensor_Id
	if g_id, has_seed := gradient.?; has_seed {
		g, gok := get_tensor(g_id)
		if !gok {
			return strings.clone("OdinTORCH: explicit gradient tensor is stale or destroyed")
		}
		if !shapes_equal(g.shape, t.shape) {
			return fmt.aprintf("OdinTORCH: explicit gradient shape does not match tensor shape")
		}
		if g.backend != t.backend || g.device != t.device {
			return strings.clone("OdinTORCH: explicit gradient must use the same provider and device as the output")
		}
		var_seed, _ = retain_tensor(g_id)
	} else {
		n, _ := checked_numel(t.shape)
		if n != 1 {
			return strings.clone("OdinTORCH: grad can be implicitly created only for scalar outputs")
		}
		seed, serr := create_ones(t.backend, t.shape, t.dtype, false, t.device)
		if serr != "" { return serr }
		var_seed = seed
	}
	defer release_tensor(&var_seed)

	if t.is_leaf {
		// Leaf backward directly accumulates into t.grad_id
		prev_grad_mode := set_grad_enabled(create_graph)
		defer set_grad_enabled(prev_grad_mode)
		dummy := make(map[^Grad_Node]Tensor_Id)
		defer delete(dummy)
		return accumulate_grad(t_id, var_seed, t.shape, &dummy)
	}

	if t.grad_node == nil {
		return strings.clone("OdinTORCH: trying to backward through the graph a second time without retain_graph=true")
	}

	visited := make(map[^Grad_Node]bool)
	defer delete(visited)
	order := make([dynamic]^Grad_Node)
	defer delete(order)
	topo_visit(t.grad_node, &visited, &order)

	node_grads := make(map[^Grad_Node]Tensor_Id)
	defer {
		for _, gid in node_grads {
			g := gid
			release_tensor(&g)
		}
		delete(node_grads)
	}

	retained_seed, _ := retain_tensor(var_seed)
	node_grads[t.grad_node] = retained_seed
	if t.retains_grad {
		prev_gm := set_grad_enabled(create_graph)
		if t.grad_id.generation == 0 {
			r, _ := retain_tensor(var_seed)
			t.grad_id = r
		} else {
			summed, serr := op_binary(t.grad_id, var_seed, .Add)
			if serr != "" {
				set_grad_enabled(prev_gm)
				return serr
			}
			old := t.grad_id
			t.grad_id = summed
			release_tensor(&old)
		}
		set_grad_enabled(prev_gm)
	}

	prev_grad_mode := set_grad_enabled(create_graph)
	defer set_grad_enabled(prev_grad_mode)

	for idx := len(order) - 1; idx >= 0; idx -= 1 {
		node := order[idx]
		grad_out, has_g := node_grads[node]
		if !has_g {
			continue
		}

		switch node.op {
		case .Add:
			if e := accumulate_grad(node.inputs[0], grad_out, node.input_shapes[0], &node_grads); e != "" { return e }
			if e := accumulate_grad(node.inputs[1], grad_out, node.input_shapes[1], &node_grads); e != "" { return e }
		case .Sub:
			if e := accumulate_grad(node.inputs[0], grad_out, node.input_shapes[0], &node_grads); e != "" { return e }
			neg_g, err := op_unary(grad_out, .Neg)
			if err != "" { return err }
			e := accumulate_grad(node.inputs[1], neg_g, node.input_shapes[1], &node_grads)
			release_tensor(&neg_g)
			if e != "" { return e }
		case .Mul:
			_, sa0 := get_tensor(node.saved[0])
			_, sa1 := get_tensor(node.saved[1])
			g0, err0 := op_binary(grad_out, node.saved[1], .Mul)
			if err0 != "" { return err0 }
			e0 := accumulate_grad(node.inputs[0], g0, node.input_shapes[0], &node_grads)
			release_tensor(&g0)
			if e0 != "" { return e0 }

			g1, err1 := op_binary(grad_out, node.saved[0], .Mul)
			if err1 != "" { return err1 }
			e1 := accumulate_grad(node.inputs[1], g1, node.input_shapes[1], &node_grads)
			release_tensor(&g1)
			if e1 != "" { return e1 }
		case .Div:
			g0, err0 := op_binary(grad_out, node.saved[1], .Div)
			if err0 != "" { return err0 }
			e0 := accumulate_grad(node.inputs[0], g0, node.input_shapes[0], &node_grads)
			release_tensor(&g0)
			if e0 != "" { return e0 }

			num, err_n := op_binary(grad_out, node.saved[0], .Mul)
			if err_n != "" { return err_n }
			neg_num, err_nn := op_unary(num, .Neg)
			release_tensor(&num)
			if err_nn != "" { return err_nn }
			sq_b, err_s := op_binary(node.saved[1], node.saved[1], .Mul)
			if err_s != "" { release_tensor(&neg_num); return err_s }
			g1, err1 := op_binary(neg_num, sq_b, .Div)
			release_tensor(&neg_num)
			release_tensor(&sq_b)
			if err1 != "" { return err1 }
			e1 := accumulate_grad(node.inputs[1], g1, node.input_shapes[1], &node_grads)
			release_tensor(&g1)
			if e1 != "" { return e1 }
		case .Matmul:
			bt, err_bt := op_transpose(node.saved[1], 0, 1)
			if err_bt != "" { return err_bt }
			g0, err0 := op_matmul(grad_out, bt)
			release_tensor(&bt)
			if err0 != "" { return err0 }
			e0 := accumulate_grad(node.inputs[0], g0, node.input_shapes[0], &node_grads)
			release_tensor(&g0)
			if e0 != "" { return e0 }

			at, err_at := op_transpose(node.saved[0], 0, 1)
			if err_at != "" { return err_at }
			g1, err1 := op_matmul(at, grad_out)
			release_tensor(&at)
			if err1 != "" { return err1 }
			e1 := accumulate_grad(node.inputs[1], g1, node.input_shapes[1], &node_grads)
			release_tensor(&g1)
			if e1 != "" { return e1 }
		case .Add_Scalar, .Sub_Scalar:
			if e := accumulate_grad(node.inputs[0], grad_out, node.input_shapes[0], &node_grads); e != "" { return e }
		case .Mul_Scalar:
			g0, err0 := op_scalar(grad_out, node.scalar, .Mul)
			if err0 != "" { return err0 }
			e0 := accumulate_grad(node.inputs[0], g0, node.input_shapes[0], &node_grads)
			release_tensor(&g0)
			if e0 != "" { return e0 }
		case .Div_Scalar:
			g0, err0 := op_scalar(grad_out, node.scalar, .Div)
			if err0 != "" { return err0 }
			e0 := accumulate_grad(node.inputs[0], g0, node.input_shapes[0], &node_grads)
			release_tensor(&g0)
			if e0 != "" { return e0 }
		case .Pow_Scalar:
			p_minus_1, err_p := op_scalar(node.saved[0], node.scalar - 1.0, .Add, true)
			if err_p != "" { return err_p }
			scaled, err_sc := op_scalar(p_minus_1, node.scalar, .Mul)
			release_tensor(&p_minus_1)
			if err_sc != "" { return err_sc }
			g0, err0 := op_binary(grad_out, scaled, .Mul)
			release_tensor(&scaled)
			if err0 != "" { return err0 }
			e0 := accumulate_grad(node.inputs[0], g0, node.input_shapes[0], &node_grads)
			release_tensor(&g0)
			if e0 != "" { return e0 }
		case .Neg:
			g0, err0 := op_unary(grad_out, .Neg)
			if err0 != "" { return err0 }
			e0 := accumulate_grad(node.inputs[0], g0, node.input_shapes[0], &node_grads)
			release_tensor(&g0)
			if e0 != "" { return e0 }
		case .Abs:
			in_e, in_ok := get_tensor(node.saved[0])
			if !in_ok { return strings.clone("OdinTORCH: stale saved tensor for abs") }
			in_vals, verr := export_f64_values(in_e)
			if verr != "" { return verr }
			n := len(in_vals)
			sign_vals := make([]f64, n)
			for i in 0 ..< n {
				v := in_vals[i]
				sign_vals[i] = 1.0 if v > 0 else (-1.0 if v < 0 else 0.0)
			}
			sign_id, serr := create_from_f64_values(in_e.backend, sign_vals, in_e.shape, in_e.dtype, in_e.device)
			delete(in_vals)
			delete(sign_vals)
			if serr != "" { return serr }
			g0, err0 := op_binary(grad_out, sign_id, .Mul)
			release_tensor(&sign_id)
			if err0 != "" { return err0 }
			e0 := accumulate_grad(node.inputs[0], g0, node.input_shapes[0], &node_grads)
			release_tensor(&g0)
			if e0 != "" { return e0 }
		case .Exp:
			ex, err_ex := op_unary(node.saved[0], .Exp)
			if err_ex != "" { return err_ex }
			g0, err0 := op_binary(grad_out, ex, .Mul)
			release_tensor(&ex)
			if err0 != "" { return err0 }
			e0 := accumulate_grad(node.inputs[0], g0, node.input_shapes[0], &node_grads)
			release_tensor(&g0)
			if e0 != "" { return e0 }
		case .Log:
			g0, err0 := op_binary(grad_out, node.saved[0], .Div)
			if err0 != "" { return err0 }
			e0 := accumulate_grad(node.inputs[0], g0, node.input_shapes[0], &node_grads)
			release_tensor(&g0)
			if e0 != "" { return e0 }
		case .Sqrt:
			sx, err_sx := op_unary(node.saved[0], .Sqrt)
			if err_sx != "" { return err_sx }
			two_sqrt, err_t := op_scalar(sx, 2.0, .Mul)
			release_tensor(&sx)
			if err_t != "" { return err_t }
			g0, err0 := op_binary(grad_out, two_sqrt, .Div)
			release_tensor(&two_sqrt)
			if err0 != "" { return err0 }
			e0 := accumulate_grad(node.inputs[0], g0, node.input_shapes[0], &node_grads)
			release_tensor(&g0)
			if e0 != "" { return e0 }
		case .Sin:
			c, err_c := op_unary(node.saved[0], .Cos)
			if err_c != "" { return err_c }
			g0, err0 := op_binary(grad_out, c, .Mul)
			release_tensor(&c)
			if err0 != "" { return err0 }
			e0 := accumulate_grad(node.inputs[0], g0, node.input_shapes[0], &node_grads)
			release_tensor(&g0)
			if e0 != "" { return e0 }
		case .Cos:
			s, err_s := op_unary(node.saved[0], .Sin)
			if err_s != "" { return err_s }
			ns, err_ns := op_unary(s, .Neg)
			release_tensor(&s)
			if err_ns != "" { return err_ns }
			g0, err0 := op_binary(grad_out, ns, .Mul)
			release_tensor(&ns)
			if err0 != "" { return err0 }
			e0 := accumulate_grad(node.inputs[0], g0, node.input_shapes[0], &node_grads)
			release_tensor(&g0)
			if e0 != "" { return e0 }
		case .Sum_All:
			ge, _ := get_tensor(grad_out)
			ones_id, oerr := create_ones(ge.backend, node.input_shapes[0], ge.dtype, false, ge.device)
			if oerr != "" { return oerr }
			g0, err0 := op_binary(grad_out, ones_id, .Mul)
			release_tensor(&ones_id)
			if err0 != "" { return err0 }
			e0 := accumulate_grad(node.inputs[0], g0, node.input_shapes[0], &node_grads)
			release_tensor(&g0)
			if e0 != "" { return e0 }
		case .Mean_All:
			ge, _ := get_tensor(grad_out)
			ones_id, oerr := create_ones(ge.backend, node.input_shapes[0], ge.dtype, false, ge.device)
			if oerr != "" { return oerr }
			scaled, serr := op_scalar(ones_id, node.scalar, .Div)
			release_tensor(&ones_id)
			if serr != "" { return serr }
			g0, err0 := op_binary(grad_out, scaled, .Mul)
			release_tensor(&scaled)
			if err0 != "" { return err0 }
			e0 := accumulate_grad(node.inputs[0], g0, node.input_shapes[0], &node_grads)
			release_tensor(&g0)
			if e0 != "" { return e0 }
		case .Sum_Dim, .Futhark_Row_Sum:
			ge, _ := get_tensor(grad_out)
			expanded := grad_out
			need_release := false
			if !node.keepdim && len(node.input_shapes[0]) > 0 {
				new_sh := slice.clone(node.input_shapes[0])
				new_sh[node.axis] = 1
				rs, rerr := op_reshape(grad_out, new_sh)
				delete(new_sh)
				if rerr != "" { return rerr }
				expanded = rs
				need_release = true
			}
			ones_id, oerr := create_ones(ge.backend, node.input_shapes[0], ge.dtype, false, ge.device)
			if oerr != "" {
				if need_release { release_tensor(&expanded) }
				return oerr
			}
			g0, err0 := op_binary(expanded, ones_id, .Mul)
			release_tensor(&ones_id)
			if need_release { release_tensor(&expanded) }
			if err0 != "" { return err0 }
			e0 := accumulate_grad(node.inputs[0], g0, node.input_shapes[0], &node_grads)
			release_tensor(&g0)
			if e0 != "" { return e0 }
		case .Mean_Dim:
			ge, _ := get_tensor(grad_out)
			expanded := grad_out
			need_release := false
			if !node.keepdim && len(node.input_shapes[0]) > 0 {
				new_sh := slice.clone(node.input_shapes[0])
				new_sh[node.axis] = 1
				rs, rerr := op_reshape(grad_out, new_sh)
				delete(new_sh)
				if rerr != "" { return rerr }
				expanded = rs
				need_release = true
			}
			ones_id, oerr := create_ones(ge.backend, node.input_shapes[0], ge.dtype, false, ge.device)
			if oerr != "" {
				if need_release { release_tensor(&expanded) }
				return oerr
			}
			scaled, serr := op_scalar(ones_id, node.scalar, .Div)
			release_tensor(&ones_id)
			if serr != "" {
				if need_release { release_tensor(&expanded) }
				return serr
			}
			g0, err0 := op_binary(expanded, scaled, .Mul)
			release_tensor(&scaled)
			if need_release { release_tensor(&expanded) }
			if err0 != "" { return err0 }
			e0 := accumulate_grad(node.inputs[0], g0, node.input_shapes[0], &node_grads)
			release_tensor(&g0)
			if e0 != "" { return e0 }
		case .Reshape:
			g0, err0 := op_reshape(grad_out, node.input_shapes[0])
			if err0 != "" { return err0 }
			e0 := accumulate_grad(node.inputs[0], g0, node.input_shapes[0], &node_grads)
			release_tensor(&g0)
			if e0 != "" { return e0 }
		case .Transpose:
			g0, err0 := op_transpose(grad_out, node.dim0, node.dim1)
			if err0 != "" { return err0 }
			e0 := accumulate_grad(node.inputs[0], g0, node.input_shapes[0], &node_grads)
			release_tensor(&g0)
			if e0 != "" { return e0 }
		case .Clone, .Contiguous, .To_Device:
			e0 := accumulate_grad(node.inputs[0], grad_out, node.input_shapes[0], &node_grads)
			if e0 != "" { return e0 }
		case .To_Dtype:
			in_e, in_ok := get_tensor(node.inputs[0])
			if !in_ok { return strings.clone("OdinTORCH: stale input tensor for cast backward") }
			g0, err0 := op_to_dtype(grad_out, in_e.dtype)
			if err0 != "" { return err0 }
			e0 := accumulate_grad(node.inputs[0], g0, node.input_shapes[0], &node_grads)
			release_tensor(&g0)
			if e0 != "" { return e0 }
		case .Slice:
			in_e, in_ok := get_tensor(node.inputs[0])
			if !in_ok { return strings.clone("OdinTORCH: stale input tensor for slice backward") }
			ge, g_ok := get_tensor(grad_out)
			if !g_ok { return strings.clone("OdinTORCH: stale gradient for slice backward") }
			out_shape := ge.shape if node.result_shape == nil else node.result_shape
			grad_vals, verr := export_f64_values(ge)
			if verr != "" { return verr }
			in_shape := node.input_shapes[0]
			in_n, _ := checked_numel(in_shape)
			buf := make([]f64, int(in_n))
			out_n, _ := checked_numel(out_shape)
			out_coords := make([]i64, len(out_shape))
			in_coords := make([]i64, len(in_shape))
			for oi := i64(0); oi < out_n; oi += 1 {
				rem := oi
				for k := len(out_shape) - 1; k >= 0; k -= 1 {
					dsz := out_shape[k]
					if dsz > 0 { out_coords[k] = rem % dsz; rem /= dsz } else { out_coords[k] = 0 }
				}
				copy(in_coords, out_coords)
				in_coords[node.axis] = node.start + out_coords[node.axis] * node.step
				flat: i64 = 0
				for k in 0 ..< len(in_shape) {
					flat = flat * in_shape[k] + in_coords[k]
				}
				buf[int(flat)] = grad_vals[int(oi)]
			}
			g0, cerr := create_from_f64_values(in_e.backend, buf, in_shape, in_e.dtype, in_e.device)
			delete(grad_vals)
			delete(buf)
			delete(out_coords)
			delete(in_coords)
			if cerr != "" { return cerr }
			e0 := accumulate_grad(node.inputs[0], g0, in_shape, &node_grads)
			release_tensor(&g0)
			if e0 != "" { return e0 }
		case .Index_Select:
			in_e, in_ok := get_tensor(node.inputs[0])
			if !in_ok { return strings.clone("OdinTORCH: stale input tensor for index_select backward") }
			idx_e, idx_ok := get_tensor(node.saved[0])
			if !idx_ok { return strings.clone("OdinTORCH: stale index tensor for index_select backward") }
			ge, g_ok := get_tensor(grad_out)
			if !g_ok { return strings.clone("OdinTORCH: stale gradient for index_select backward") }
			out_shape := ge.shape if node.result_shape == nil else node.result_shape
			indices, ierr := export_i64_values(idx_e)
			if ierr != "" { return ierr }
			grad_vals, verr := export_f64_values(ge)
			if verr != "" { delete(indices); return verr }
			in_shape := node.input_shapes[0]
			in_n, _ := checked_numel(in_shape)
			buf := make([]f64, int(in_n))
			out_n, _ := checked_numel(out_shape)
			out_coords := make([]i64, len(out_shape))
			in_coords := make([]i64, len(in_shape))
			for oi := i64(0); oi < out_n; oi += 1 {
				rem := oi
				for k := len(out_shape) - 1; k >= 0; k -= 1 {
					dsz := out_shape[k]
					if dsz > 0 { out_coords[k] = rem % dsz; rem /= dsz } else { out_coords[k] = 0 }
				}
				copy(in_coords, out_coords)
				sel := out_coords[node.axis]
				if sel < 0 || sel >= i64(len(indices)) { delete(indices); delete(grad_vals); delete(buf); delete(out_coords); delete(in_coords); return strings.clone("OdinTORCH: index out of bounds in backward") }
				in_coords[node.axis] = indices[int(sel)]
				flat: i64 = 0
				for k in 0 ..< len(in_shape) {
					flat = flat * in_shape[k] + in_coords[k]
				}
				buf[int(flat)] += grad_vals[int(oi)]
			}
			g0, cerr := create_from_f64_values(in_e.backend, buf, in_shape, in_e.dtype, in_e.device)
			delete(indices)
			delete(grad_vals)
			delete(buf)
			delete(out_coords)
			delete(in_coords)
			if cerr != "" { return cerr }
			e0 := accumulate_grad(node.inputs[0], g0, in_shape, &node_grads)
			release_tensor(&g0)
			if e0 != "" { return e0 }
		case .Futhark_Saxpy:
			g0, err0 := op_scalar(grad_out, node.scalar, .Mul)
			if err0 != "" { return err0 }
			e0 := accumulate_grad(node.inputs[0], g0, node.input_shapes[0], &node_grads)
			release_tensor(&g0)
			if e0 != "" { return e0 }
			if e1 := accumulate_grad(node.inputs[1], grad_out, node.input_shapes[1], &node_grads); e1 != "" { return e1 }
		}
	}

	if !retain_graph {
		end_t, end_ok := get_tensor(t_id)
		if end_ok {
			release_grad_node(&end_t.grad_node)
		}
	}
	return ""
}

@(private = "file")
read_elem_f64_at :: proc(s: ^Storage_Entry, e: ^Tensor_Entry, flat: i64) -> f64 {
	idx := flat
	if len(e.shape) > 0 {
		rem := flat
		idx = e.offset
		for i := len(e.shape) - 1; i >= 0; i -= 1 {
			d := e.shape[i]
			if d > 0 {
				coord := rem % d
				rem /= d
				idx += coord * e.strides[i]
			}
		}
	} else {
		idx = e.offset
	}
	switch s.dtype {
	case .F32:
		p := cast([^]f32)raw_data(s.raw_bytes)
		return f64(p[idx])
	case .F64:
		p := cast([^]f64)raw_data(s.raw_bytes)
		return p[idx]
	case .I64:
		p := cast([^]i64)raw_data(s.raw_bytes)
		return f64(p[idx])
	case .I32:
		p := cast([^]i32)raw_data(s.raw_bytes)
		return f64(p[idx])
	}
	return 0
}

@(private = "file")
write_elem_f64_at :: proc(s: ^Storage_Entry, idx: i64, val: f64) {
	switch s.dtype {
	case .F32:
		p := cast([^]f32)raw_data(s.raw_bytes)
		p[idx] = f32(val)
	case .F64:
		p := cast([^]f64)raw_data(s.raw_bytes)
		p[idx] = val
	case .I64:
		p := cast([^]i64)raw_data(s.raw_bytes)
		p[idx] = i64(val)
	case .I32:
		p := cast([^]i32)raw_data(s.raw_bytes)
		p[idx] = i32(val)
	}
}
