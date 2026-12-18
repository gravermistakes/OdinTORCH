package main

import "core:fmt"
import "core:os"
import "core:strings"
import "odintorch:futhark"
import "odintorch:torch"

futhark_import :: proc(vals: []f32) -> torch.Tensor {
	return torch.from_slice_f32(vals, []i64{i64(len(vals))})
}
futhark_import_2d :: proc(vals: []f32, m, n: i64) -> torch.Tensor {
	return torch.from_slice_f32(vals, []i64{m, n})
}
tensor_values :: proc(t: torch.Tensor) -> []f32 {
	return torch.to_f32_slice(t)
}
obs :: proc(name: string, vals: []f32) {
	b := strings.builder_make()
	defer strings.builder_destroy(&b)
	fmt.sbprintf(&b, "OBS %s", name)
	for v in vals {
		fmt.sbprintf(&b, " %.17g", f64(v))
	}
	fmt.println(strings.to_string(b))
}

run_mode :: proc(mode: string) {
	switch mode {
	case "vector_add":
		res, err := futhark.try_vector_add(nil, []f32{1, 2, 3, 4}, []f32{8, 7, 6, 5})
		if err != "" { fmt.printfln("CONTAINED_ERR=%s", err); delete(err); return }
		defer delete(res)
		obs("result", res)
	case "saxpy":
		res, err := futhark.try_saxpy(nil, 2.5, []f32{1, 2, 3, 4}, []f32{8, 7, 6, 5})
		if err != "" { fmt.printfln("CONTAINED_ERR=%s", err); delete(err); return }
		defer delete(res)
		obs("result", res)
	case "row_sum":
		res, err := futhark.try_row_sum_2d(nil, []f32{1, 2, 3, 4, 5, 6}, 2, 3)
		if err != "" { fmt.printfln("CONTAINED_ERR=%s", err); delete(err); return }
		defer delete(res)
		obs("result", res)
	case "matmul":
		res, err := futhark.try_matmul_2d(nil, []f32{1, 2, 3, 4, 5, 6}, []f32{0.5, -1.0, 2.0, 1.5, 0.0, -0.5}, 2, 3, 2)
		if err != "" { fmt.printfln("CONTAINED_ERR=%s", err); delete(err); return }
		defer delete(res)
		obs("result", res)
	case "vector_add_tensor":
		ctx := futhark.create_context()
		defer futhark.destroy_context(&ctx)
		a := futhark_import([]f32{1, 2, 3, 4})
		b := futhark_import([]f32{8, 7, 6, 5})
		res, err := futhark.try_vector_add_tensor(&ctx, a, b)
		if err != "" { fmt.printfln("CONTAINED_ERR=%s", err); delete(err); return }
		data := tensor_values(res)
		obs("result", data)
	case "saxpy_tensor":
		ctx := futhark.create_context()
		defer futhark.destroy_context(&ctx)
		a := futhark_import([]f32{1, 2, 3, 4})
		b := futhark_import([]f32{8, 7, 6, 5})
		res, err := futhark.try_saxpy_tensor(&ctx, 2.5, a, b)
		if err != "" { fmt.printfln("CONTAINED_ERR=%s", err); delete(err); return }
		data := tensor_values(res)
		obs("result", data)
	case "row_sum_tensor":
		ctx := futhark.create_context()
		defer futhark.destroy_context(&ctx)
		a := futhark_import_2d([]f32{1, 2, 3, 4, 5, 6}, 2, 3)
		res, err := futhark.try_row_sum_tensor(&ctx, a)
		if err != "" { fmt.printfln("CONTAINED_ERR=%s", err); delete(err); return }
		data := tensor_values(res)
		obs("result", data)
	case "matmul_tensor":
		ctx := futhark.create_context()
		defer futhark.destroy_context(&ctx)
		a := futhark_import_2d([]f32{1, 2, 3, 4, 5, 6}, 2, 3)
		b := futhark_import_2d([]f32{0.5, -1.0, 2.0, 1.5, 0.0, -0.5}, 3, 2)
		res, err := futhark.try_matmul_tensor(&ctx, a, b)
		if err != "" { fmt.printfln("CONTAINED_ERR=%s", err); delete(err); return }
		data := tensor_values(res)
		obs("result", data)
	case:
		fmt.eprintln("unknown mode:", mode)
		os.exit(2)
	}
}

main :: proc() {
	if len(os.args) < 2 {
		fmt.eprintln("usage: oom_probe <mode>")
		os.exit(2)
	}
	if os.args[1] != "vector_add" && os.args[1] != "saxpy" && os.args[1] != "row_sum" && os.args[1] != "matmul" {
		_ = futhark.capabilities()
	}
	run_mode(os.args[1])
	fmt.println("PROBE_OK")
}
