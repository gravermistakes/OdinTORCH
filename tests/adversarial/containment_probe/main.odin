package main

import "core:fmt"
import "core:os"
import "core:thread"
import "core:time"
import "odintorch:futhark"
import "odintorch:torch"

check :: proc(cond: bool, msg: string) {
	if !cond {
		fmt.eprintln("CONTAINMENT_CHECK_FAILED:", msg)
		os.exit(1)
	}
}

alloc_thread :: proc(t: ^thread.Thread) {
	for i in 0 ..< 30000 {
		buf := make([]u8, 2048)
		buf[0] = u8(i)
		delete(buf)
	}
}

main :: proc() {
	if len(os.args) < 2 {
		fmt.eprintln("usage: containment_probe <normal|timeout|multithreaded|cleanup>")
		os.exit(2)
	}
	switch os.args[1] {
	case "normal":
		res, err := futhark.try_vector_add(nil, []f32{1, 2, 3, 4}, []f32{8, 7, 6, 5})
		check(err == "", fmt.aprintf("normal vector_add: %s", err))
		defer delete(res)
		check(len(res) == 4 && res[0] == 9 && res[3] == 9, "normal values")
		mm, merr := futhark.try_matmul_2d(nil, []f32{1, 2, 3, 4, 5, 6}, []f32{0.5, -1.0, 2.0, 1.5, 0.0, -0.5}, 2, 3, 2)
		check(merr == "", fmt.aprintf("normal matmul: %s", merr))
		defer delete(mm)
		check(mm[0] == 4.5 && mm[3] == 0.5, "normal matmul values")
		fmt.println("CONTAINMENT_NORMAL_OK")
	case "timeout":
		start := time.tick_now()
		res, err := futhark.try_vector_add(nil, []f32{1, 2, 3, 4}, []f32{8, 7, 6, 5})
		elapsed_ms := time.duration_milliseconds(time.tick_since(start))
		if err == "" {
			delete(res)
			fmt.println("UNEXPECTED_SUCCESS")
			os.exit(1)
		}
		defer delete(err)
		fmt.printfln("CONTAINED_ERR=%s", err)
		fmt.printfln("ELAPSED_MS=%.1f", elapsed_ms)
		check(time.tick_since(start) < 5 * time.Second, "timeout bounded")
	case "cleanup":
		contained := 0
		for i in 0 ..< 3 {
			_, err := futhark.try_vector_add(nil, []f32{1, 2}, []f32{3, 4})
			check(err != "", "repeated timeout contained")
			delete(err)
			contained += 1
		}
		fmt.printfln("CONTAINED_COUNT=%d", contained)
	case "multithreaded":
		threads: [4]^thread.Thread
		for i in 0 ..< 4 {
			threads[i] = thread.create(alloc_thread)
			thread.start(threads[i])
		}
		ok_count := 0
		for i in 0 ..< 12 {
			_, err := futhark.try_vector_add(nil, []f32{1, 2, 3, 4}, []f32{8, 7, 6, 5})
			if err != "" {
				fmt.printfln("CONTAINED_ERR=%s", err)
				delete(err)
				os.exit(1)
			}
			ok_count += 1
		}
		for i in 0 ..< 4 {
			thread.join(threads[i])
			thread.destroy(threads[i])
		}
		fmt.printfln("MULTITHREAD_OK=%d", ok_count)
	case:
		fmt.eprintln("unknown mode")
		os.exit(2)
	}
}
