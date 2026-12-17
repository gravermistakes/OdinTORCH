package main

import "core:fmt"
import "core:os"
import "odintorch:futhark"
import "odintorch:torch"

main :: proc() {
	if len(os.args) < 2 {
		fmt.eprintln("usage: ci_probe <ci01|ci03|ci04|ci05>")
		os.exit(2)
	}
	mode := os.args[1]

	switch mode {
	case "ci01":
		prev := torch.set_provider(.Native_CPU)
		defer torch.set_provider(prev)
		ctx := futhark.create_context()
		defer futhark.destroy_context(&ctx)
		x := torch.from_slice_f32([]f32{3.0}, []i64{1}, .F32, true)
		defer torch.destroy(&x)
		s := futhark.vector_add_tensor(&ctx, x, x)
		defer torch.destroy(&s)
		y := torch.mul(s, x)
		defer torch.destroy(&y)
		torch.backward(y)
		gx, ok := torch.grad(x)
		if !ok {
			fmt.println("NO_GRAD")
			os.exit(1)
		}
		defer torch.destroy(&gx)
		fmt.printfln("FORWARD=%.17g GRAD=%.17g", torch.item_f64(y), torch.item_f64(gx))
	case "ci02":
		a := []f32{1, 2, 3, 4}
		b := []f32{8, 7, 6, 5}
		res, err := futhark.try_vector_add_isolated(a, b)
		if err != "" {
			fmt.printfln("ISOLATED_ERR=%s", err)
			delete(err)
			os.exit(0)
		}
		defer delete(res)
		fmt.printfln("ISOLATED_OK=%v,%v,%v,%v", res[0], res[1], res[2], res[3])
	case "ci03":
		x := torch.from_slice_f64([]f64{3.0}, []i64{}, .F64, true)
		defer torch.destroy(&x)
		y := torch.mul(x, x)
		defer torch.destroy(&y)
		seed := torch.from_slice_f64([]f64{4.0}, []i64{})
		torch.destroy(&seed)
		// Baseline bug: backward_ex treats destroyed seed (handle == nil) as omitted!
		err := torch.try_backward_ex(y, seed)
		if err != "" {
			fmt.printfln("REJECTED=%s", err)
			delete(err)
			os.exit(0)
		}
		gx, ok := torch.grad(x)
		if !ok {
			fmt.println("NO_GRAD")
			os.exit(1)
		}
		defer torch.destroy(&gx)
		fmt.printfln("ACCEPTED_GRAD=%.17g", torch.item_f64(gx))
	case "ci04":
		x := torch.from_slice_f64([]f64{3.0}, []i64{}, .F64, true)
		defer torch.destroy(&x)
		y := torch.exp(x)
		defer torch.destroy(&y)
		torch.backward_ex(y, retain_graph = true, create_graph = true)
		gx, ok := torch.grad(x)
		if !ok { os.exit(1) }
		defer torch.destroy(&gx)
		d1 := torch.item_f64(gx)
		torch.clear_grad(x)
		torch.backward(gx)
		g2, ok2 := torch.grad(x)
		if !ok2 { os.exit(1) }
		defer torch.destroy(&g2)
		d2 := torch.item_f64(g2)
		torch.clear_grad(x)
		fmt.printfln("D1=%.17g D2=%.17g", d1, d2)
	case "ci05":
		s := torch.full([]i64{}, 3.0, .F64)
		defer torch.destroy(&s)
		r1 := torch.sum_dim(s, 0)
		defer torch.destroy(&r1)
		fmt.printfln("SUM0=%.17g", torch.item_f64(r1))
	}
}
