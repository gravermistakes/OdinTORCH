#!/usr/bin/env python3
"""Compare OdinTORCH RESULT lines with PyTorch reference computations.

Usage:
    python tests/python/check_reference.py build/odin-test-output.txt

Only reads a text file and prints a comparison report. It does not call Odin or
LibTorch itself. The reference values are computed in PyTorch from the same
hard-coded inputs as tests/odin/main.odin.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch


def f32(values, shape):
    return torch.tensor(values, dtype=torch.float32).reshape(shape)


def f64(values, shape):
    return torch.tensor(values, dtype=torch.float64).reshape(shape)


def reference_cases():
    # Keep this dictionary in sync with tests/odin/main.odin.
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


def parse_results(path: Path):
    parsed = {}
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw_line.startswith("RESULT "):
            continue
        parts = raw_line.split()
        if len(parts) < 5:
            raise ValueError(f"line {line_number}: malformed RESULT line")
        name, dtype_name = parts[1], parts[2]
        rank = int(parts[3])
        if len(parts) < 4 + rank + 1:
            raise ValueError(f"line {line_number}: {name} has an incomplete header")
        shape_values = tuple(int(token) for token in parts[4 : 4 + rank])
        count_index = 4 + rank
        count = int(parts[count_index])
        tokens = parts[count_index + 1 :]
        if len(tokens) != count:
            raise ValueError(
                f"line {line_number}: {name} declares {count} values but has {len(tokens)}"
            )
        expected_count = 1
        for dim in shape_values:
            expected_count *= dim
        if count != expected_count:
            raise ValueError(
                f"line {line_number}: {name} has shape {shape_values} but {count} values"
            )
        if dtype_name in ("f32", "f64"):
            values = [float(token) for token in tokens]
        else:
            values = [int(token) for token in tokens]
        if name in parsed:
            raise ValueError(f"line {line_number}: duplicate RESULT {name}")
        parsed[name] = (dtype_name, shape_values, values)
    return parsed


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} <odin-test-output.txt>", file=sys.stderr)
        return 2
    output_path = Path(sys.argv[1])
    if not output_path.is_file():
        print(f"error: test output not found: {output_path}", file=sys.stderr)
        return 2
    text = output_path.read_text(encoding="utf-8")
    if "ODIN_TESTS_PASSED" not in text:
        print("error: Odin test output lacks ODIN_TESTS_PASSED", file=sys.stderr)
        return 1

    references = reference_cases()
    actual = parse_results(output_path)

    missing = sorted(set(references) - set(actual))
    unexpected = sorted(set(actual) - set(references))
    failures = 0
    if missing:
        print(f"FAIL missing RESULT line(s): {', '.join(missing)}")
        failures += 1
    if unexpected:
        print(f"FAIL unexpected RESULT line(s): {', '.join(unexpected)}")
        failures += 1

    print(f"PyTorch {torch.__version__}: checking {len(references)} numerical cases")
    worst_error = 0.0
    worst_case = ""
    for name in sorted(references):
        expected = references[name]
        if name not in actual:
            continue
        dtype_name, shape_values, raw_values = actual[name]
        expected_dtype_name = DTYPE_NAMES[expected.dtype]
        if dtype_name != expected_dtype_name:
            print(
                f"FAIL {name}: dtype is {dtype_name}, expected {expected_dtype_name}"
            )
            failures += 1
            continue
        if expected.dtype in (torch.float32, torch.float64):
            tensor_dtype = torch.float32 if expected.dtype == torch.float32 else torch.float64
        else:
            tensor_dtype = torch.int64 if expected.dtype == torch.int64 else torch.int32
        if raw_values:
            got = torch.tensor(raw_values, dtype=tensor_dtype).reshape(shape_values)
        else:
            got = torch.empty(shape_values, dtype=tensor_dtype)

        if got.shape != expected.shape:
            print(f"FAIL {name}: shape {tuple(got.shape)} != {tuple(expected.shape)}")
            failures += 1
            continue

        if expected.is_floating_point():
            tolerance = 1e-5 if expected.dtype == torch.float32 else 1e-10
            try:
                torch.testing.assert_close(got, expected, rtol=tolerance, atol=tolerance)
            except AssertionError as error:
                print(f"FAIL {name}: {error}")
                failures += 1
                continue
            error_value = (got - expected).abs().max().item() if got.numel() else 0.0
            if error_value > worst_error:
                worst_error = error_value
                worst_case = name
            print(f"PASS {name:<26} {dtype_name:<3} max_abs_error={error_value:.3e}")
        else:
            if not torch.equal(got, expected):
                print(f"FAIL {name}: integer values differ: {got.tolist()} != {expected.tolist()}")
                failures += 1
                continue
            print(f"PASS {name:<26} {dtype_name:<3} exact")

    if failures:
        print(f"FAILED: {failures} numerical check(s) failed")
        return 1
    worst_label = worst_case if worst_case else "all compared values exact"
    print(
        f"ALL_REFERENCE_CHECKS_PASSED: {len(references)} cases, "
        f"worst float abs error {worst_error:.3e} ({worst_label})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
