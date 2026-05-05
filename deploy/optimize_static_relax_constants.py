"""Eliminate static Relax overhead before deployment.

This script performs two narrow optimizations:
1. Pre-transpose fixed Linear weights so runtime R.permute_dims kernels disappear.
2. Precompute the static IQN cosine basis when it is provably independent of input state.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

sys.dont_write_bytecode = True

from tvm_bootstrap import ensure_tvm_importable

ensure_tvm_importable()

import tvm
from tvm import relax
from tvm.script import ir as I  # noqa: F401
from tvm.script import relax as R  # noqa: F401

try:
    from tvm.script import tir as T  # noqa: F401
except ImportError:
    from tvm.script import tirx as T  # noqa: F401

try:
    import tvm.tir as TIR
except ImportError:
    import tvm.tirx as TIR


DEFAULT_RELAX_IR = Path("artifacts_v2/iqn_deploy_relax_ir.py")
DEFAULT_PARAMS = Path("artifacts_v2/iqn_deploy_params.npz")
DEFAULT_CONFIG = Path("artifacts_v2/iqn_deploy_config.json")
DEFAULT_OUTPUT_DIR = Path("artifacts_v2/static_relax_constant_optimization")

OPT_RELAX_IR_NAME = "iqn_deploy_relax_ir_static_optimized.py"
OPT_PARAMS_NAME = "iqn_deploy_params_static_optimized.npz"
REPORT_JSON_NAME = "static_relax_constant_optimization_report.json"
REPORT_TXT_NAME = "static_relax_constant_optimization_report.txt"

INTERMEDIATE_TOKENS = (
    "matmul_intermediate",
    "T_add_intermediate",
    "TVMBackendAllocWorkspace",
    "TVMBackendFreeWorkspace",
)
WORKSPACE_TOKENS = ("TVMBackendAllocWorkspace", "TVMBackendFreeWorkspace")


WEIGHT_TRANSPOSE_SPECS = [
    {
        "param_name": "p_head_weight",
        "param_key": "param_0",
        "source_var": "lv",
        "old_shape": [512, 7],
        "new_shape": [7, 512],
    },
    {
        "param_name": "p_cos_embedding_weight",
        "param_key": "param_2",
        "source_var": "lv8",
        "old_shape": [512, 64],
        "new_shape": [64, 512],
    },
    {
        "param_name": "p_hidden_layer_weight",
        "param_key": "param_4",
        "source_var": "lv16",
        "old_shape": [512, 512],
        "new_shape": [512, 512],
    },
    {
        "param_name": "p_hidden_layer_2_weight",
        "param_key": "param_6",
        "source_var": "lv20",
        "old_shape": [512, 512],
        "new_shape": [512, 512],
    },
    {
        "param_name": "p_output_layer_weight",
        "param_key": "param_8",
        "source_var": "lv24",
        "old_shape": [12, 512],
        "new_shape": [512, 12],
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Precompute static Relax constants and validate end-to-end."
    )
    parser.add_argument("--relax-ir", type=str, default=str(DEFAULT_RELAX_IR))
    parser.add_argument("--params", type=str, default=str(DEFAULT_PARAMS))
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG))
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--target", type=str, default="llvm")
    parser.add_argument("--num-tests", type=int, default=20)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-5)
    return parser.parse_args()


def load_ir_module_and_metadata(py_path: Path) -> Tuple[tvm.IRModule, Optional[Any]]:
    if not py_path.exists():
        raise FileNotFoundError(f"Cannot find Relax IR file: {py_path}")

    module_name = f"loaded_{py_path.stem}_for_static_relax_constant_opt"
    spec = importlib.util.spec_from_file_location(module_name, str(py_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to create import spec for: {py_path}")

    mod_py = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod_py
    mod_py.tvm = tvm
    mod_py.I = I
    mod_py.R = R
    mod_py.T = T
    try:
        spec.loader.exec_module(mod_py)
    finally:
        sys.modules.pop(module_name, None)

    ir_mod = None
    for value in mod_py.__dict__.values():
        if isinstance(value, tvm.IRModule):
            ir_mod = value
            break
    if ir_mod is None:
        raise RuntimeError(f"No TVM IRModule found in {py_path}")
    return ir_mod, getattr(mod_py, "metadata", None)


def load_ir_module_from_python_file(py_path: Path) -> tvm.IRModule:
    return load_ir_module_and_metadata(py_path)[0]


def load_json_dict(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_params(params_path: Path) -> Dict[str, np.ndarray]:
    if not params_path.exists():
        raise FileNotFoundError(f"Cannot find params file: {params_path}")
    npz = np.load(params_path, allow_pickle=True)
    if "main" in npz.files:
        raw = npz["main"]
        values = raw.tolist() if isinstance(raw, np.ndarray) and raw.dtype == object else [raw]
        return {f"param_{i}": np.asarray(value, dtype=np.float32) for i, value in enumerate(values)}
    return {key: np.asarray(npz[key], dtype=np.float32) for key in npz.files}


def sorted_param_items(params: Dict[str, np.ndarray]) -> List[Tuple[str, np.ndarray]]:
    def sort_key(item: Tuple[str, np.ndarray]) -> int:
        match = re.match(r"param_(\d+)$", item[0])
        return int(match.group(1)) if match else 10**9

    return sorted(params.items(), key=sort_key)


def params_to_list(params: Dict[str, np.ndarray]) -> List[np.ndarray]:
    return [value for _, value in sorted_param_items(params)]


def save_params(params: Dict[str, np.ndarray], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = {key: value for key, value in sorted_param_items(params)}
    np.savez(out_path, **ordered)


def tensor_from_numpy(array: np.ndarray):
    tensor_ctor = getattr(tvm.runtime, "tensor", None)
    if callable(tensor_ctor):
        return tensor_ctor(np.asarray(array, dtype=np.float32))
    return tvm.runtime.ndarray.array(np.asarray(array, dtype=np.float32))


def make_metadata_block_for_constant(array: np.ndarray) -> str:
    constant = relax.Constant(tensor_from_numpy(array))
    bb = relax.BlockBuilder()
    with bb.function("main", []):
        bb.emit_func_output(constant)
    dummy_script = bb.get().script(show_meta=True)
    marker = "\n# from tvm.script import ir as I"
    if marker not in dummy_script:
        raise RuntimeError("Could not locate TVMScript metadata marker")
    return dummy_script[: dummy_script.index(marker)].rstrip() + "\n"


def script_header() -> str:
    return (
        "import tvm\n"
        "from tvm.script import ir as I\n"
        "from tvm.script import relax as R\n"
        "try:\n"
        "    from tvm.script import tir as T\n"
        "except ImportError:\n"
        "    from tvm.script import tirx as T\n\n"
    )


def find_module_block(source_text: str) -> str:
    marker = "@I.ir_module"
    if marker not in source_text:
        raise RuntimeError("Could not find @I.ir_module in Relax IR")
    return source_text[source_text.index(marker) :]


def replace_signature_shapes(module_text: str) -> str:
    replacements = {
        "p_head_weight: R.Tensor((512, 7), dtype=\"float32\")": (
            "p_head_weight: R.Tensor((7, 512), dtype=\"float32\")"
        ),
        "p_cos_embedding_weight: R.Tensor((512, 64), dtype=\"float32\")": (
            "p_cos_embedding_weight: R.Tensor((64, 512), dtype=\"float32\")"
        ),
        "p_output_layer_weight: R.Tensor((12, 512), dtype=\"float32\")": (
            "p_output_layer_weight: R.Tensor((512, 12), dtype=\"float32\")"
        ),
    }
    for before, after in replacements.items():
        module_text = module_text.replace(before, after)
    return module_text


def word_replace(text: str, old: str, new: str) -> str:
    return re.sub(rf"\b{re.escape(old)}\b", new, text)


def remove_static_weight_transposes(
    module_text: str, params: Dict[str, np.ndarray]
) -> Tuple[str, Dict[str, np.ndarray], List[Dict[str, Any]]]:
    optimized_params = {key: np.array(value, copy=True) for key, value in params.items()}
    lines = module_text.splitlines(keepends=True)
    kept_lines: List[str] = []
    removed_vars: Dict[str, str] = {}
    report: List[Dict[str, Any]] = []

    for line in lines:
        matched_spec = None
        for spec in WEIGHT_TRANSPOSE_SPECS:
            needle = f"= R.permute_dims({spec['param_name']}, axes=[1, 0])"
            if needle in line:
                matched_spec = spec
                break
        if matched_spec is None:
            kept_lines.append(line)
            continue

        source_var = matched_spec["source_var"]
        param_name = matched_spec["param_name"]
        param_key = matched_spec["param_key"]
        original_shape = list(optimized_params[param_key].shape)
        consumer_re = rf"R\.matmul\([^,\n]+,\s*{re.escape(source_var)}\s*,\s*out_dtype="
        used_as_rhs = bool(re.search(consumer_re, module_text))
        is_linear_weight_layout = (
            original_shape == matched_spec["old_shape"]
            and "_weight" in param_name
            and used_as_rhs
        )
        if not is_linear_weight_layout:
            kept_lines.append(line)
            report.append(
                {
                    "param_name": param_name,
                    "param_key": param_key,
                    "handled": False,
                    "reason": (
                        "not confirmed as fixed Linear [out,in] -> [in,out] transpose"
                    ),
                    "original_shape": original_shape,
                    "expected_shape": matched_spec["old_shape"],
                    "used_as_matmul_rhs": used_as_rhs,
                }
            )
            continue

        optimized_params[param_key] = np.ascontiguousarray(optimized_params[param_key].T)
        removed_vars[source_var] = param_name
        report.append(
            {
                "param_name": param_name,
                "param_key": param_key,
                "handled": True,
                "confirmed_linear_weight_layout": True,
                "source_var_removed": source_var,
                "original_shape": original_shape,
                "new_shape": list(optimized_params[param_key].shape),
                "used_as_matmul_rhs": used_as_rhs,
            }
        )

    module_text = "".join(kept_lines)
    for source_var, param_name in removed_vars.items():
        module_text = word_replace(module_text, source_var, param_name)
    module_text = replace_signature_shapes(module_text)
    return module_text, optimized_params, report


def metadata_constant_to_numpy(metadata: Any, index: int) -> np.ndarray:
    constant = metadata["relax.expr.Constant"][index]
    return np.asarray(constant.data.numpy(), dtype=np.float32)


def try_precompute_static_cos_basis(
    module_text: str, metadata: Optional[Any]
) -> Tuple[str, Optional[np.ndarray], Dict[str, Any]]:
    report: Dict[str, Any] = {
        "attempted": True,
        "precomputed": False,
        "reason": None,
    }
    required_patterns = [
        'lv4: R.Tensor((1, 32, 1), dtype="float32") = R.broadcast_to(metadata["relax.expr.Constant"][0], R.shape([1, 32, 1]))',
        'lv5: R.Tensor((1, 32, 64), dtype="float32") = R.multiply(lv4, metadata["relax.expr.Constant"][1])',
        'lv6: R.Tensor((1, 32, 64), dtype="float32") = R.cos(lv5)',
        'lv7: R.Tensor((32, 64), dtype="float32") = R.reshape(lv6, R.shape([32, 64]))',
    ]
    missing = [pattern for pattern in required_patterns if pattern not in module_text]
    if missing:
        report["reason"] = "cos basis subgraph did not match the expected static metadata pattern"
        report["missing_patterns"] = missing
        return module_text, None, report
    if metadata is None:
        report["reason"] = "Relax IR metadata was unavailable"
        return module_text, None, report
    if "inputs" in "\n".join(required_patterns):
        report["reason"] = "cos basis subgraph depends on runtime input"
        return module_text, None, report

    tau = metadata_constant_to_numpy(metadata, 0)
    multiplier = metadata_constant_to_numpy(metadata, 1)
    cos_basis = np.cos(tau * multiplier).astype(np.float32).reshape(32, 64)

    lines = module_text.splitlines(keepends=True)
    optimized_lines = []
    removed = []
    for line in lines:
        stripped = line.strip()
        if any(stripped == pattern for pattern in required_patterns):
            removed.append(stripped)
            continue
        optimized_lines.append(line)
    module_text = "".join(optimized_lines)
    module_text = word_replace(module_text, "lv7", 'metadata["relax.expr.Constant"][0]')

    report.update(
        {
            "precomputed": True,
            "reason": "cos input is fully static metadata and independent of runtime state",
            "removed_relax_ops": ["broadcast_to", "multiply", "cos", "reshape"],
            "removed_bindings": ["lv4", "lv5", "lv6", "lv7"],
            "cos_basis_shape": list(cos_basis.shape),
            "cos_basis_dtype": str(cos_basis.dtype),
            "tau_shape": list(tau.shape),
            "multiplier_shape": list(multiplier.shape),
        }
    )
    return module_text, cos_basis, report


def build_optimized_relax_source(
    original_text: str, metadata: Optional[Any], params: Dict[str, np.ndarray]
) -> Tuple[str, Dict[str, np.ndarray], Dict[str, Any]]:
    module_text = find_module_block(original_text)
    before_source_counts = {
        "permute_dims": original_text.count("R.permute_dims("),
        "cos": original_text.count("R.cos("),
        "broadcast_to": original_text.count("R.broadcast_to("),
        "multiply": original_text.count("R.multiply("),
        "reshape": original_text.count("R.reshape("),
    }

    module_text, optimized_params, transpose_report = remove_static_weight_transposes(
        module_text, params
    )
    module_text, cos_basis, cos_report = try_precompute_static_cos_basis(module_text, metadata)

    if cos_basis is not None:
        metadata_block = make_metadata_block_for_constant(cos_basis)
    else:
        metadata_block = original_text[: original_text.index("@I.ir_module")].rstrip() + "\n"

    optimized_source = script_header() + metadata_block + "\n" + module_text
    after_source_counts = {
        "permute_dims": optimized_source.count("R.permute_dims("),
        "cos": optimized_source.count("R.cos("),
        "broadcast_to": optimized_source.count("R.broadcast_to("),
        "multiply": optimized_source.count("R.multiply("),
        "reshape": optimized_source.count("R.reshape("),
    }

    optimization_report = {
        "weight_transpose": {
            "pretransposed_params": transpose_report,
            "pretransposed_count": sum(1 for item in transpose_report if item["handled"]),
        },
        "cos_basis": cos_report,
        "source_relax_op_counts": {
            "before": before_source_counts,
            "after": after_source_counts,
        },
    }
    return optimized_source, optimized_params, optimization_report


def is_tir_primfunc(func: Any) -> bool:
    primfunc_type = getattr(TIR, "PrimFunc", None)
    if primfunc_type is not None and isinstance(func, primfunc_type):
        return True
    return type(func).__name__ == "PrimFunc"


def is_relax_function(func: Any) -> bool:
    relax_function_type = getattr(relax, "Function", None)
    return relax_function_type is not None and isinstance(func, relax_function_type)


def iter_global_funcs(mod: tvm.IRModule) -> Iterable[Tuple[str, Any]]:
    for gv in mod.get_global_vars():
        yield gv.name_hint, mod[gv]


def iter_primfuncs(mod: tvm.IRModule) -> Iterable[Tuple[str, Any]]:
    for name, func in iter_global_funcs(mod):
        if is_tir_primfunc(func):
            yield name, func


def inspect_zero_module(mod: tvm.IRModule) -> Dict[str, Any]:
    per = {}
    for name, func in iter_primfuncs(mod):
        script = func.script()
        per[name] = {
            "name": name,
            "has_transpose": "transpose" in name or "T_transpose" in script,
            "has_cos": "cos" in name or "T.cos" in script or "tir_cos" in script,
            "has_permute_name": "permute" in name,
            "script_line_count": len(script.splitlines()),
        }
    script = mod.script(show_meta=True)
    return {
        "primfunc_count": len(per),
        "primfunc_names": sorted(per),
        "transpose_primfunc_count": sum(1 for item in per.values() if item["has_transpose"]),
        "transpose_primfunc_names": sorted(
            name for name, item in per.items() if item["has_transpose"]
        ),
        "cos_primfunc_count": sum(1 for item in per.values() if item["has_cos"]),
        "cos_primfunc_names": sorted(name for name, item in per.items() if item["has_cos"]),
        "relax_script_has_cos": "R.cos(" in script or "tir_cos" in script,
        "per_primfunc": per,
    }


def compare_modules(before: tvm.IRModule, after: tvm.IRModule) -> Dict[str, Any]:
    before_names = {name for name, _ in iter_global_funcs(before)}
    after_names = {name for name, _ in iter_global_funcs(after)}
    shared = sorted(before_names & after_names)
    changed_tir = []
    changed_relax = []
    changed_other = []
    for name in shared:
        lhs = before[name]
        rhs = after[name]
        changed = not tvm.ir.structural_equal(lhs, rhs)
        if is_tir_primfunc(lhs):
            if changed:
                changed_tir.append(name)
        elif is_relax_function(lhs):
            if changed:
                changed_relax.append(name)
        elif changed:
            changed_other.append(name)
    return {
        "added_global_funcs": sorted(after_names - before_names),
        "removed_global_funcs": sorted(before_names - after_names),
        "changed_tir_func_names": changed_tir,
        "changed_relax_func_names": changed_relax,
        "changed_other_func_names": changed_other,
        "rewritten_function_count": len(changed_tir),
    }


def extract_rewritten_specs(zero_mod: tvm.IRModule, opt_mod: tvm.IRModule) -> List[Dict[str, Any]]:
    diff = compare_modules(zero_mod, opt_mod)
    specs = []
    for name in diff["changed_tir_func_names"]:
        func = zero_mod[name]
        buffers = [func.buffer_map[param] for param in func.params]
        shapes = [list(map(lambda dim: int(dim.value) if hasattr(dim, "value") else int(dim), b.shape)) for b in buffers]
        if len(shapes) != 4:
            specs.append({"name": name, "M": None, "K": None, "N": None, "has_relu": None})
            continue
        input_shape, weight_shape, bias_shape, output_shape = shapes
        has_relu = "T.max(" in func.script() or "max(" in func.script()
        specs.append(
            {
                "name": name,
                "M": input_shape[0],
                "K": input_shape[1],
                "N": output_shape[1],
                "has_relu": bool(has_relu),
                "input_shape": input_shape,
                "weight_shape": weight_shape,
                "bias_shape": bias_shape,
                "output_shape": output_shape,
            }
        )
    return specs


def tvm_value_to_numpy(value: Any) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value
    if hasattr(value, "numpy"):
        return value.numpy()
    if isinstance(value, (tuple, list)):
        if len(value) != 1:
            raise TypeError(f"Expected one output, got {len(value)}")
        return tvm_value_to_numpy(value[0])
    if hasattr(value, "__len__") and hasattr(value, "__getitem__") and not isinstance(
        value, (str, bytes)
    ):
        if len(value) != 1:
            raise TypeError(f"Expected one container output, got {len(value)}")
        return tvm_value_to_numpy(value[0])
    runtime_container = getattr(tvm.runtime, "container", None)
    adt_type = getattr(runtime_container, "ADT", None)
    if adt_type is not None and isinstance(value, adt_type):
        if len(value) != 1:
            raise TypeError(f"Expected one ADT output, got {len(value)}")
        return tvm_value_to_numpy(value[0])
    raise TypeError(f"Unsupported VM output type: {type(value)!r}")


def to_tvm_tensor(array: np.ndarray, dev):
    tensor_ctor = getattr(tvm.runtime, "tensor", None)
    array = np.asarray(array, dtype=np.float32)
    if callable(tensor_ctor):
        return tensor_ctor(array, device=dev)
    return tvm.runtime.ndarray.array(array, dev)


def maybe_sync_device(dev) -> None:
    sync = getattr(dev, "sync", None)
    if callable(sync):
        sync()


def build_vm(mod: tvm.IRModule, target: tvm.target.Target):
    started = time.perf_counter()
    ex = relax.build(mod, target=target)
    build_ms = (time.perf_counter() - started) * 1000.0
    dev = tvm.cpu() if target.kind.name == "llvm" else tvm.device(target.kind.name, 0)
    return relax.VirtualMachine(ex, dev), dev, build_ms


def prepare_params(params: Sequence[np.ndarray], dev) -> List[Any]:
    return [to_tvm_tensor(param, dev) for param in params]


def run_vm(main_fn, x_tvm, params_tvm: Sequence[Any]) -> np.ndarray:
    return np.asarray(tvm_value_to_numpy(main_fn(x_tvm, *params_tvm)), dtype=np.float32)


def error_metrics(lhs: np.ndarray, rhs: np.ndarray) -> Dict[str, float]:
    diff = np.abs(lhs - rhs)
    return {"max_abs_err": float(diff.max()), "mean_abs_err": float(diff.mean())}


def verify_full_model(
    baseline_vm,
    baseline_dev,
    optimized_vm,
    optimized_dev,
    baseline_params: Sequence[np.ndarray],
    optimized_params: Sequence[np.ndarray],
    inputs: Sequence[np.ndarray],
    atol: float,
    rtol: float,
) -> Dict[str, Any]:
    baseline_params_tvm = prepare_params(baseline_params, baseline_dev)
    optimized_params_tvm = prepare_params(optimized_params, optimized_dev)
    baseline_main = baseline_vm["main"]
    optimized_main = optimized_vm["main"]
    diffs = []
    samples = []
    allclose = True
    for index, x_np in enumerate(inputs):
        baseline_out = run_vm(baseline_main, to_tvm_tensor(x_np, baseline_dev), baseline_params_tvm)
        optimized_out = run_vm(
            optimized_main, to_tvm_tensor(x_np, optimized_dev), optimized_params_tvm
        )
        metrics = error_metrics(optimized_out, baseline_out)
        ok = bool(np.allclose(optimized_out, baseline_out, atol=atol, rtol=rtol))
        allclose = bool(allclose and ok)
        diffs.append(np.abs(optimized_out - baseline_out).reshape(-1))
        samples.append({"sample": index, "allclose": ok, **metrics})
    diff_arr = np.concatenate(diffs) if diffs else np.array([np.nan], dtype=np.float32)
    return {
        "success": True,
        "allclose": allclose,
        "correctness": allclose,
        "max_abs_err": float(diff_arr.max()),
        "mean_abs_err": float(diff_arr.mean()),
        "num_tests": len(inputs),
        "atol": float(atol),
        "rtol": float(rtol),
        "sample_metrics": samples,
    }


def benchmark_vm(vm, dev, params: Sequence[np.ndarray], x_np: np.ndarray, warmup: int, runs: int):
    params_tvm = prepare_params(params, dev)
    x_tvm = to_tvm_tensor(x_np, dev)
    main_fn = vm["main"]
    for _ in range(warmup):
        _ = run_vm(main_fn, x_tvm, params_tvm)
    maybe_sync_device(dev)
    evaluator = vm.time_evaluator("main", dev, number=1, repeat=runs)
    result = evaluator(x_tvm, *params_tvm)
    times_ms = np.asarray(result.results, dtype=np.float64) * 1000.0
    return {
        "mean_ms": float(times_ms.mean()),
        "median_ms": float(np.median(times_ms)),
        "p95_ms": float(np.percentile(times_ms, 95)),
        "min_ms": float(times_ms.min()),
        "max_ms": float(times_ms.max()),
        "raw_times_ms": [float(x) for x in times_ms.tolist()],
        "time_evaluator_number": 1,
        "time_evaluator_repeat": int(runs),
    }


def benchmark_full_model(
    baseline_vm,
    baseline_dev,
    optimized_vm,
    optimized_dev,
    baseline_params: Sequence[np.ndarray],
    optimized_params: Sequence[np.ndarray],
    benchmark_input: np.ndarray,
    warmup: int,
    runs: int,
) -> Dict[str, Any]:
    baseline = benchmark_vm(baseline_vm, baseline_dev, baseline_params, benchmark_input, warmup, runs)
    optimized = benchmark_vm(
        optimized_vm, optimized_dev, optimized_params, benchmark_input, warmup, runs
    )
    return {
        "success": True,
        "baseline": baseline,
        "optimized": optimized,
        "baseline_mean_ms": baseline["mean_ms"],
        "optimized_mean_ms": optimized["mean_ms"],
        "speedup_vs_previous_optimized": baseline["mean_ms"] / optimized["mean_ms"],
    }


def try_extract_source(runtime_mod, fmt: str) -> Tuple[bool, Optional[str], Optional[str]]:
    last_error = None
    for method_name in ("inspect_source", "get_source"):
        try:
            return True, str(getattr(runtime_mod, method_name)(fmt)), None
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
    return False, None, last_error


def analyze_generated_text(text: str) -> Dict[str, Any]:
    return {
        "has_matmul_intermediate": "matmul_intermediate" in text,
        "has_T_add_intermediate": "T_add_intermediate" in text,
        "has_TVMBackendAllocWorkspace": "TVMBackendAllocWorkspace" in text,
        "has_TVMBackendFreeWorkspace": "TVMBackendFreeWorkspace" in text,
        "line_count": len(text.splitlines()) if text else 0,
    }


def codegen_sanity(
    opt_mod: tvm.IRModule, rewritten_names: Sequence[str], target: str
) -> Dict[str, Any]:
    per_function: Dict[str, Any] = {}
    for name in rewritten_names:
        func = opt_mod[name]
        runtime_mods: Dict[str, Any] = {}
        build_errors = {}
        for key, target_name in (("primary", target), ("c", "c")):
            try:
                runtime_mods[key] = tvm.build(
                    func.with_attr("global_symbol", f"{name}_static_const_codegen_{key}"),
                    target=target_name,
                )
            except Exception as exc:
                build_errors[key] = f"{type(exc).__name__}: {exc}"
        combined = []
        formats = {}
        for fmt, key in (("ll", "primary"), ("asm", "primary"), ("c", "c")):
            info: Dict[str, Any] = {"success": False}
            runtime_mod = runtime_mods.get(key)
            if runtime_mod is None:
                info["error"] = build_errors.get(key, "runtime module unavailable")
            else:
                ok, text, error = try_extract_source(runtime_mod, fmt)
                if ok and text is not None:
                    info.update({"success": True, "analysis": analyze_generated_text(text)})
                    combined.append(text)
                else:
                    info["error"] = error
            formats[fmt] = info
        combined_analysis = analyze_generated_text("\n".join(combined))
        per_function[name] = {
            "formats": formats,
            "combined_analysis": combined_analysis,
            "build_errors": build_errors,
            "sanity_ok": (
                all(info.get("success") for info in formats.values())
                and not any(combined_analysis[token] for token in [
                    "has_matmul_intermediate",
                    "has_T_add_intermediate",
                    "has_TVMBackendAllocWorkspace",
                    "has_TVMBackendFreeWorkspace",
                ])
            ),
        }
    return {
        "per_function": per_function,
        "checked_function_count": len(per_function),
        "codegen_sanity_ok": all(item["sanity_ok"] for item in per_function.values()),
    }


def failure(stage: str, exc: Exception) -> Dict[str, Any]:
    return {"success": False, "stage": stage, "error": f"{type(exc).__name__}: {exc}"}


def write_reports(report: Dict[str, Any], output_dir: Path) -> None:
    json_path = output_dir / REPORT_JSON_NAME
    txt_path = output_dir / REPORT_TXT_NAME
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    weight = report["optimization"]["weight_transpose"]
    cos = report["optimization"]["cos_basis"]
    bench = report["benchmark"]
    correctness = report["correctness"]
    lines = [
        "Static Relax constant optimization report",
        f"optimized_relax_ir: {report['optimized_relax_ir']}",
        f"optimized_params: {report['optimized_params']}",
        f"weight_transpose_eliminated_count: {weight['pretransposed_count']}",
        f"cos_basis_precomputed: {cos['precomputed']}",
        f"cos_basis_reason: {cos['reason']}",
        f"zero_transpose_primfunc_count_before: {report['zero_pipeline_compare']['before']['transpose_primfunc_count']}",
        f"zero_transpose_primfunc_count_after: {report['zero_pipeline_compare']['after']['transpose_primfunc_count']}",
        f"zero_cos_primfunc_count_before: {report['zero_pipeline_compare']['before']['cos_primfunc_count']}",
        f"zero_cos_primfunc_count_after: {report['zero_pipeline_compare']['after']['cos_primfunc_count']}",
        f"zero_total_primfunc_count_before: {report['zero_pipeline_compare']['before']['primfunc_count']}",
        f"zero_total_primfunc_count_after: {report['zero_pipeline_compare']['after']['primfunc_count']}",
        f"generalized_rewritten_function_count: {report['generalized_pass']['optimized']['rewritten_function_count']}",
        f"generalized_rewritten_function_names: {report['generalized_pass']['optimized']['rewritten_function_names']}",
        f"full_model_max_abs_err: {correctness.get('max_abs_err')}",
        f"full_model_mean_abs_err: {correctness.get('mean_abs_err')}",
        f"allclose: {correctness.get('allclose')}",
        f"baseline_mean_ms: {bench.get('baseline_mean_ms')}",
        f"optimized_mean_ms: {bench.get('optimized_mean_ms')}",
        f"speedup_vs_previous_optimized: {bench.get('speedup_vs_previous_optimized')}",
        f"codegen_sanity_ok: {report['codegen_sanity']['codegen_sanity_ok']}",
        "",
        "Pre-transposed weights:",
    ]
    for item in weight["pretransposed_params"]:
        new_shape = item.get("new_shape")
        lines.append(
            "  {param_name} ({param_key}): handled={handled}, "
            "{original_shape}->{new_shape}".format(
                param_name=item.get("param_name"),
                param_key=item.get("param_key"),
                handled=item.get("handled"),
                original_shape=item.get("original_shape"),
                new_shape=new_shape,
            )
        )
    lines.extend(
        [
            "",
            "Remaining optimized PrimFuncs:",
            f"  {report['remaining_primfuncs_after_static_optimization']}",
            f"recommendation: {report['recommendation']}",
        ]
    )
    if report["errors"]:
        lines.append("")
        lines.append("Errors:")
        lines.extend(report["errors"])
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def print_summary(report: Dict[str, Any]) -> None:
    weight = report["optimization"]["weight_transpose"]
    cos = report["optimization"]["cos_basis"]
    bench = report["benchmark"]
    correctness = report["correctness"]
    print("\n==== Static Relax Constant Optimization ====")
    print(f"optimized Relax IR          : {report['optimized_relax_ir']}")
    print(f"optimized params            : {report['optimized_params']}")
    print(f"weight transposes eliminated: {weight['pretransposed_count']}")
    print(f"cos basis precomputed       : {cos['precomputed']} ({cos['reason']})")
    print(
        "zero transpose PrimFuncs    : "
        f"{report['zero_pipeline_compare']['before']['transpose_primfunc_count']} -> "
        f"{report['zero_pipeline_compare']['after']['transpose_primfunc_count']}"
    )
    print(
        "zero cos PrimFuncs          : "
        f"{report['zero_pipeline_compare']['before']['cos_primfunc_count']} -> "
        f"{report['zero_pipeline_compare']['after']['cos_primfunc_count']}"
    )
    print(
        "zero total PrimFuncs        : "
        f"{report['zero_pipeline_compare']['before']['primfunc_count']} -> "
        f"{report['zero_pipeline_compare']['after']['primfunc_count']}"
    )
    print(
        "generalized rewrites        : "
        f"{report['generalized_pass']['optimized']['rewritten_function_count']} "
        f"{report['generalized_pass']['optimized']['rewritten_function_names']}"
    )
    print(
        "full model err max/mean     : "
        f"{correctness.get('max_abs_err')} / {correctness.get('mean_abs_err')}"
    )
    print(f"allclose                    : {correctness.get('allclose')}")
    print(
        "baseline/optimized/speedup  : "
        f"{bench.get('baseline_mean_ms')} / {bench.get('optimized_mean_ms')} / "
        f"{bench.get('speedup_vs_previous_optimized')}"
    )
    print(f"codegen sanity ok           : {report['codegen_sanity']['codegen_sanity_ok']}")
    print(f"recommendation              : {report['recommendation']}")
    print(f"report json                 : {report['report_json']}")
    print(f"report txt                  : {report['report_txt']}")


def main() -> None:
    args = parse_args()
    if args.num_tests <= 0 or args.runs <= 0:
        raise ValueError("num-tests and runs must be positive")
    if args.warmup < 0:
        raise ValueError("warmup must be non-negative")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    optimized_ir_path = output_dir / OPT_RELAX_IR_NAME
    optimized_params_path = output_dir / OPT_PARAMS_NAME
    report_json_path = output_dir / REPORT_JSON_NAME
    report_txt_path = output_dir / REPORT_TXT_NAME
    target = tvm.target.Target(args.target)
    errors: List[str] = []

    original_ir_path = Path(args.relax_ir)
    original_params_path = Path(args.params)
    original_text = original_ir_path.read_text(encoding="utf-8")
    _, metadata = load_ir_module_and_metadata(original_ir_path)
    original_params = load_params(original_params_path)

    optimized_source, optimized_params, optimization_report = build_optimized_relax_source(
        original_text, metadata, original_params
    )
    optimized_ir_path.write_text(optimized_source, encoding="utf-8")
    save_params(optimized_params, optimized_params_path)

    original_mod = load_ir_module_from_python_file(original_ir_path)
    optimized_mod = load_ir_module_from_python_file(optimized_ir_path)

    zero_pipeline_success = False
    baseline_zero = original_mod
    optimized_zero = optimized_mod
    try:
        baseline_zero = relax.get_pipeline("zero")(original_mod)
        optimized_zero = relax.get_pipeline("zero")(optimized_mod)
        zero_pipeline_success = True
    except Exception as exc:
        errors.append(f"zero pipeline failed: {type(exc).__name__}: {exc}")

    pass_importable = False
    pass_callable = False
    baseline_pass_mod = baseline_zero
    optimized_pass_mod = optimized_zero
    baseline_pass_diff: Dict[str, Any] = {}
    optimized_pass_diff: Dict[str, Any] = {}
    baseline_rewritten_specs: List[Dict[str, Any]] = []
    optimized_rewritten_specs: List[Dict[str, Any]] = []
    if zero_pipeline_success:
        try:
            pass_factory = getattr(tvm.s_tir.transform, "FuseHeadEpilogue")
            pass_importable = True
            pass_obj = pass_factory()
            pass_callable = True
            baseline_pass_mod = pass_obj(baseline_zero)
            optimized_pass_mod = pass_obj(optimized_zero)
            baseline_pass_diff = compare_modules(baseline_zero, baseline_pass_mod)
            optimized_pass_diff = compare_modules(optimized_zero, optimized_pass_mod)
            baseline_rewritten_specs = extract_rewritten_specs(baseline_zero, baseline_pass_mod)
            optimized_rewritten_specs = extract_rewritten_specs(optimized_zero, optimized_pass_mod)
        except Exception as exc:
            errors.append(f"generalized C++ pass failed: {type(exc).__name__}: {exc}")

    zero_before = inspect_zero_module(baseline_zero)
    zero_after = inspect_zero_module(optimized_zero)

    config = load_json_dict(Path(args.config))
    state_size = int(config.get("state_size", 7))
    rng = np.random.default_rng(args.seed)
    inputs = [rng.standard_normal((1, state_size)).astype(np.float32) for _ in range(args.num_tests)]
    benchmark_input = inputs[0].copy()

    baseline_params = params_to_list(original_params)
    optimized_params_list = params_to_list(optimized_params)
    correctness: Dict[str, Any] = {"success": False, "allclose": False}
    benchmark: Dict[str, Any] = {
        "success": False,
        "baseline_mean_ms": None,
        "optimized_mean_ms": None,
        "speedup_vs_previous_optimized": None,
    }
    baseline_build_ms = None
    optimized_build_ms = None
    if pass_callable and zero_pipeline_success:
        try:
            baseline_vm, baseline_dev, baseline_build_ms = build_vm(baseline_pass_mod, target)
            optimized_vm, optimized_dev, optimized_build_ms = build_vm(optimized_pass_mod, target)
            correctness = verify_full_model(
                baseline_vm,
                baseline_dev,
                optimized_vm,
                optimized_dev,
                baseline_params,
                optimized_params_list,
                inputs,
                args.atol,
                args.rtol,
            )
            benchmark = benchmark_full_model(
                baseline_vm,
                baseline_dev,
                optimized_vm,
                optimized_dev,
                baseline_params,
                optimized_params_list,
                benchmark_input,
                args.warmup,
                args.runs,
            )
        except Exception as exc:
            failed = failure("build_correctness_or_benchmark", exc)
            correctness = failed
            errors.append(failed["error"])

    try:
        codegen = codegen_sanity(
            optimized_pass_mod,
            optimized_pass_diff.get("changed_tir_func_names", []),
            args.target,
        )
    except Exception as exc:
        codegen = {"codegen_sanity_ok": False, "checked_function_count": 0, "error": str(exc)}
        errors.append(f"codegen sanity failed: {type(exc).__name__}: {exc}")

    remaining_names = sorted(
        name
        for name, _ in iter_primfuncs(optimized_pass_mod)
        if name not in set(optimized_pass_diff.get("changed_tir_func_names", []))
    )
    speedup = benchmark.get("speedup_vs_previous_optimized")
    recommendation = (
        "Static cleanup removed the obvious parameter transpose overhead. Remaining PrimFuncs are "
        "state-dependent reshape/multiply/mean plumbing or already-fused linear kernels; do not "
        "continue optimizing Relax small operators unless hardware profiling shows they dominate."
    )
    if speedup is not None and speedup < 1.03:
        recommendation = (
            "No clear extra speedup after this static cleanup; the remaining Relax small operators "
            "are not worth broadening optimization scope before GAP8-specific profiling."
        )

    report: Dict[str, Any] = {
        "input_relax_ir": str(original_ir_path),
        "input_params": str(original_params_path),
        "config": str(args.config),
        "output_dir": str(output_dir),
        "optimized_relax_ir": str(optimized_ir_path),
        "optimized_params": str(optimized_params_path),
        "report_json": str(report_json_path),
        "report_txt": str(report_txt_path),
        "target": str(target),
        "optimization": optimization_report,
        "zero_pipeline_success": zero_pipeline_success,
        "zero_pipeline_compare": {"before": zero_before, "after": zero_after},
        "pass_importable": pass_importable,
        "pass_callable": pass_callable,
        "generalized_pass": {
            "baseline": {
                "rewritten_function_count": baseline_pass_diff.get("rewritten_function_count", 0),
                "rewritten_function_names": baseline_pass_diff.get("changed_tir_func_names", []),
                "rewritten_functions": baseline_rewritten_specs,
            },
            "optimized": {
                "rewritten_function_count": optimized_pass_diff.get("rewritten_function_count", 0),
                "rewritten_function_names": optimized_pass_diff.get("changed_tir_func_names", []),
                "rewritten_functions": optimized_rewritten_specs,
            },
        },
        "correctness": correctness,
        "full_model_max_abs_err": correctness.get("max_abs_err"),
        "full_model_mean_abs_err": correctness.get("mean_abs_err"),
        "allclose": correctness.get("allclose"),
        "benchmark": benchmark,
        "baseline_mean_ms": benchmark.get("baseline_mean_ms"),
        "optimized_mean_ms": benchmark.get("optimized_mean_ms"),
        "speedup_vs_previous_optimized": benchmark.get("speedup_vs_previous_optimized"),
        "baseline_build_ms": baseline_build_ms,
        "optimized_build_ms": optimized_build_ms,
        "codegen_sanity": codegen,
        "remaining_primfuncs_after_static_optimization": remaining_names,
        "recommendation": recommendation,
        "errors": errors,
    }

    write_reports(report, output_dir)
    print_summary(report)

    required_ok = (
        zero_pipeline_success
        and pass_importable
        and pass_callable
        and optimized_pass_diff.get("rewritten_function_count") == 4
        and correctness.get("allclose") is True
        and codegen.get("codegen_sanity_ok") is True
    )
    if not required_ok:
        raise RuntimeError("static Relax constant optimization validation failed; see report")


if __name__ == "__main__":
    main()
