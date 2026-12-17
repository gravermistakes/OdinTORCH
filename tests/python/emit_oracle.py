#!/usr/bin/env python3
"""External PyTorch behavioral oracle serializer for OdinTORCH.

Executes PyTorch computations and emits JSON to stdout.
Does NOT perform test selection, comparison, or pass/fail classification;
those responsibilities belong to Perl (tests/run.pl).
"""

from __future__ import annotations

import json
import torch


def f32(values, shape):
    return torch.tensor(values, dtype=torch.float32).reshape(shape)


def f64(values, shape):
    return torch.tensor(values, dtype=torch.float64).reshape(shape)


def reference_cases():
    cases = {}

    a = f32([1, 2, 3, 4, 5, 6], (2, 3))
    b = f32([0.5, 1.5, 2.5, 3.5, 4.5, 5.5], (2, 3))
    cases["expr"] = ((a + b) / (a - b)) * 2.0

    x = f64([0.25, 1.0, 2.25, 4.0], (4,))
    u = torch.sqrt(x)
    v = torch.exp(-u) + torch.sin(u)
    cases["unary_f64"] = torch.log(v + 2.0) + torch.cos(u)

    m1 = f64([1, 2, 3, 4, 5, 6], (2, 3))
    m2 = f64([0.5, -1.0, 2.0, 1.5, 0.0, -0.5], (3, 2))
    cases["matmul_reshape"] = ((m1 @ m2).reshape(4) + 1.0)
    cases["transpose"] = m1.t()

    grid = torch.arange(1.0, 7.0, 1.0, dtype=torch.float64).reshape(2, 3)
    cases["sum_all"] = grid.sum()
    cases["mean_all"] = grid.mean()
    cases["sum_dim"] = grid.sum(dim=1)

    cases["cast_f64"] = f32([1.5, -2.25, 3.0], (3,)).to(torch.float64)
    cases["scalar_sub_div"] = (f64([10.0, 20.0, 30.0], (3,)) - 4.0) / 2.0
    cases["sum_dim_keepdim"] = grid.sum(dim=-1, keepdim=True)
    cases["int_sum"] = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.int64).reshape(2, 3).sum()
    cases["cast_i32"] = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.int64).reshape(2, 3).to(torch.int32)
    cases["from_i32"] = torch.tensor([10, -20, 30, 40], dtype=torch.int32).reshape(2, 2)

    r = f64([3.0, 1.0, 5.0, 2.0, 6.0, 4.0], (2, 3))
    cases["min_all"] = r.min()
    cases["max_all"] = r.max()
    cases["mean_dim"] = r.mean(dim=0)
    cases["argmax_dim1"] = r.argmax(dim=1, keepdim=True)
    cases["slice_step2"] = r[:, 0:3:2]
    cases["index_select_cols"] = r.index_select(1, torch.tensor([2, 0], dtype=torch.int64))

    x = f64([2.0, -3.0, 0.5], (3,)).requires_grad_(True)
    y = f64([1.5, 4.0, -2.0], (3,)).requires_grad_(True)
    loss = ((x * y + 1.5) ** 2).sum()
    loss.backward()
    cases["ag_loss"] = loss.detach()
    cases["ag_grad_x"] = x.grad.detach()
    cases["ag_grad_y"] = y.grad.detach()

    a = f64([1, 2, 3, 4, 5, 6], (2, 3)).requires_grad_(True)
    b = f64([0.5, -1.0, 2.0, 1.5, 0.0, -0.5], (3, 2)).requires_grad_(True)
    c = a @ b
    loss = (c.sum() * 0.5) + (a * a).sum()
    loss.backward()
    cases["ag2_loss"] = loss.detach()
    cases["ag2_grad_a"] = a.grad.detach()
    cases["ag2_grad_b"] = b.grad.detach()

    x = f64([2.0, -1.0, 0.5], (3,)).requires_grad_(True)
    y = x * x
    v = f64([1.0, 2.0, 3.0], (3,))
    y.backward(v)
    cases["ag3_grad"] = x.grad.detach()

    x = f64([1.0, 2.0], (2,)).requires_grad_(True)
    (x * 2).sum().backward()
    (x * 3).sum().backward()
    cases["ag4_grad"] = x.grad.detach().clone()
    x.grad.zero_()
    cases["ag4_zeroed"] = x.grad.detach().clone()

    x = f64([2.0, -3.0, 0.5], (3,)).requires_grad_(True)
    y = x * x
    y.retain_grad()
    loss = y.sum()
    loss.backward(retain_graph=True)
    loss.backward(retain_graph=False)
    cases["ag5_retain_leaf_grad"] = x.grad.detach().clone()
    cases["ag5_retain_nonleaf_grad"] = y.grad.detach().clone()

    fa = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8], dtype=torch.float32)
    fb = torch.tensor([8, 7, 6, 5, 4, 3, 2, 1], dtype=torch.float32)
    cases["futhark_vector_add"] = fa + fb
    cases["futhark_saxpy"] = 2.5 * fa + fb
    cases["futhark_vector_add_tensor"] = fa + fb
    cases["futhark_saxpy_tensor"] = 2.5 * fa + fb

    fm1 = f32([1, 2, 3, 4, 5, 6], (2, 3))
    fm2 = f32([0.5, -1.0, 2.0, 1.5, 0.0, -0.5], (3, 2))
    cases["futhark_row_sum"] = fm1.sum(dim=1)
    cases["futhark_matmul_2d"] = fm1 @ fm2
    cases["futhark_row_sum_tensor"] = fm1.sum(dim=1)
    cases["futhark_matmul_tensor"] = fm1 @ fm2

    return {name: value.detach().cpu() for name, value in cases.items()}


DTYPE_NAMES = {
    torch.float32: "f32",
    torch.float64: "f64",
    torch.int64: "i64",
    torch.int32: "i32",
}


def main():
    payload = {
        "torch_version": torch.__version__,
        "cases": {},
    }
    for name, tensor in reference_cases().items():
        payload["cases"][name] = {
            "dtype": DTYPE_NAMES[tensor.dtype],
            "shape": list(tensor.shape),
            "values": tensor.reshape(-1).tolist(),
        }
    print(json.dumps(payload))


if __name__ == "__main__":
    main()
