package main

import "odintorch:torch"
import "odintorch:futhark"

main :: proc() {
    // An inner scope must restore its parent, including a disabled parent.
    if !torch.grad_enabled() { panic("expected default grad mode") }
    outer := torch.begin_no_grad()
    inner := torch.begin_no_grad()
    torch.end_no_grad(inner)
    if torch.grad_enabled() { panic("inner guard enabled outer scope") }
    torch.end_no_grad(outer)
    if !torch.grad_enabled() { panic("outer guard did not restore grad mode") }

    ctx := futhark.create_context()
    defer futhark.destroy_context(&ctx)
    rows := futhark.row_sum_2d(&ctx, nil, 3, 0)
    defer delete(rows)
    if len(rows) != 3 { panic("empty row reduction shape") }
    for v in rows {
        if v != 0 { panic("empty row reduction identity") }
    }
    product := futhark.matmul_2d(&ctx, nil, nil, 2, 0, 3)
    defer delete(product)
    if len(product) != 6 { panic("empty contraction shape") }
    for v in product {
        if v != 0 { panic("empty contraction identity") }
    }

    // Non-square output and unequal dimensions expose axis swaps.
    a := torch.from_slice_f32([]f32{1,2,3,4,5,6}, []i64{3,2})
    defer torch.destroy(&a)
    at := torch.transpose(a, 0, 1)
    defer torch.destroy(&at)
    b := torch.from_slice_f32([]f32{1,0,0,1, 0,1,0,1, 0,0,1,1}, []i64{3,4})
    defer torch.destroy(&b)
    c := futhark.matmul_tensor(&ctx, at, b)
    defer torch.destroy(&c)
    dims := torch.shape(c)
    defer delete(dims)
    if len(dims) != 2 || dims[0] != 2 || dims[1] != 4 { panic("matrix shape") }
    got := torch.to_f32_slice(c)
    defer delete(got)
    expected := []f32{1,3,5,9, 2,4,6,12}
    if len(got) != len(expected) { panic("matrix count") }
    for v, i in got {
        if v != expected[i] { panic("strided matrix product") }
    }

    original := torch.ones([]i64{2}, .F64)
    cloned := torch.clone(original)
    defer torch.destroy(&cloned)
    alias := original
    torch.destroy(&original)
    torch.destroy(&original)
    _, err := torch.try_reshape(original, []i64{2})
    if err == "" { panic("destroyed handle accepted") }
    delete(err)
    _, alias_err := torch.try_reshape(alias, []i64{2})
    if alias_err == "" { panic("stale alias handle accepted") }
    delete(alias_err)
    torch.destroy(&alias)
    if torch.numel(cloned) != 2 { panic("independent handle invalidated") }

    shared := torch.ones([]i64{2}, .F64)
    retained := torch.retain(shared)
    torch.destroy(&shared)
    if torch.numel(retained) != 2 { panic("retained handle lost storage") }
    torch.destroy(&retained)
}
