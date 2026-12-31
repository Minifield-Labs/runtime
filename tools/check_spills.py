#!/usr/bin/env python3
"""Compile registered CUDA kernels offline and compare resource budgets."""

import argparse
import ctypes
import json
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KERNELS_RS = ROOT / "crates/backend-cuda/src/kernels.rs"
BASELINE = ROOT / "tools/spill_baseline.txt"
NVRTC_CANDIDATES = (
    "/usr/local/cuda-12.8/targets/x86_64-linux/lib/libnvrtc.so.12",
    "/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc.so.12",
    "libnvrtc.so.12",
)
NVRTC_FLAGS = ("--gpu-architecture=compute_86", "--fmad=false", "--std=c++17")
IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


class SpillError(ValueError):
    pass


@dataclass(frozen=True)
class Resource:
    spill_stores: int
    spill_loads: int
    stack: int
    local: int
    registers: int


def run(command, label, timeout=600):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise SpillError(f"cannot run {label}: {error}") from error
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()
        raise SpillError(f"{label} failed ({result.returncode}): {detail}")
    return result


def registry():
    harness = f"""#[path = {json.dumps(str(KERNELS_RS))}]
mod kernels;
fn main() {{
    for (index, kernel) in kernels::Kernel::ALL.iter().enumerate() {{
        assert_eq!(*kernel as usize, index);
        println!("{{}}", kernel.name());
    }}
    println!();
    print!("{{}}", kernels::library_source());
}}
"""
    rustc = shutil.which("rustc")
    if rustc is None:
        raise SpillError("rustc not found")
    with tempfile.TemporaryDirectory(prefix="minifield-registry-") as temporary:
        source = Path(temporary) / "registry.rs"
        binary = Path(temporary) / "registry"
        source.write_text(harness, encoding="utf-8")
        run([rustc, "+1.89.0", "--edition=2024", str(source), "-o", str(binary)], "rustc", 120)
        output = run([str(binary)], "registry harness", 120).stdout
    names_text, separator, source_text = output.partition("\n\n")
    names = tuple(names_text.splitlines()) if names_text else ()
    if not separator or not source_text or not names:
        raise SpillError("registry harness emitted malformed output")
    if len(set(names)) != len(names) or any(not IDENTIFIER.fullmatch(n) for n in names):
        raise SpillError("registry contains duplicate or invalid kernel names")
    return names, source_text


P = ctypes.POINTER(ctypes.c_void_p)
S = ctypes.POINTER(ctypes.c_size_t)
NVRTC_SIGNATURES = {
    "nvrtcCreateProgram": [P, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p],
    "nvrtcDestroyProgram": [P],
    "nvrtcCompileProgram": [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)],
    "nvrtcGetProgramLogSize": [ctypes.c_void_p, S],
    "nvrtcGetProgramLog": [ctypes.c_void_p, ctypes.c_char_p],
    "nvrtcGetPTXSize": [ctypes.c_void_p, S],
    "nvrtcGetPTX": [ctypes.c_void_p, ctypes.c_char_p],
}


def nvrtc():
    for path in NVRTC_CANDIDATES:
        try:
            library = ctypes.CDLL(path)
        except OSError:
            continue
        functions = {}
        for name, argtypes in NVRTC_SIGNATURES.items():
            function = getattr(library, name, None)
            if function is None:
                raise SpillError(f"NVRTC symbol missing: {name}")
            function.argtypes, function.restype = argtypes, ctypes.c_int
            functions[name] = function
        return functions
    raise SpillError("NVRTC 12 library not found")


def compile_ptx(source):
    if "\0" in source:
        raise SpillError("CUDA source contains NUL")
    fn = nvrtc()
    program = ctypes.c_void_p()
    status = fn["nvrtcCreateProgram"](ctypes.byref(program), source.encode(), b"kernels.cu", 0, None, None)
    if status or not program.value:
        raise SpillError(f"NVRTC program creation failed ({status})")
    try:
        options = (ctypes.c_char_p * len(NVRTC_FLAGS))(*(flag.encode() for flag in NVRTC_FLAGS))
        status = fn["nvrtcCompileProgram"](program, len(NVRTC_FLAGS), options)
        if status:
            size, log = ctypes.c_size_t(), ""
            if fn["nvrtcGetProgramLogSize"](program, ctypes.byref(size)) == 0 and size.value > 1:
                buffer = ctypes.create_string_buffer(size.value)
                if fn["nvrtcGetProgramLog"](program, buffer) == 0:
                    log = buffer.value.decode("utf-8", "replace").strip()
            raise SpillError(f"NVRTC compilation failed ({status})" + (f":\n{log}" if log else ""))
        size = ctypes.c_size_t()
        if fn["nvrtcGetPTXSize"](program, ctypes.byref(size)) or not size.value:
            raise SpillError("NVRTC PTX size query failed")
        buffer = ctypes.create_string_buffer(size.value)
        if fn["nvrtcGetPTX"](program, buffer):
            raise SpillError("NVRTC PTX retrieval failed")
        ptx = buffer.raw[: size.value]
        return ptx[:-1] if ptx.endswith(b"\0") else ptx
    finally:
        fn["nvrtcDestroyProgram"](ctypes.byref(program))


def parse_ptxas(text):
    info = r"\s*ptxas info\s*:\s*"
    properties = re.compile(info + r"Function properties for ([A-Za-z_][A-Za-z0-9_]*)\s*")
    spills = re.compile(r"\s*([0-9]+) bytes stack frame, ([0-9]+) bytes spill stores, ([0-9]+) bytes spill loads\s*")
    rows, seen = {}, set()
    lines = iter(text.splitlines())
    for line in lines:
        if not line.strip() or re.fullmatch(info + r"Compile time = [0-9]+(?:\.[0-9]+)? ms\s*", line):
            continue
        if not rows and re.fullmatch(info + r"[0-9]+ bytes gmem(?:, [0-9]+ bytes cmem\[[0-9]+\])*\s*", line):
            continue

        entry = re.fullmatch(info + r"Compiling entry function '([^']+)' for 'sm_86'\s*", line)
        header = properties.fullmatch(next(lines, "") if entry else line)
        if not header or (entry and header[1] != entry[1]) or (not entry and not rows):
            raise SpillError(f"ptxas unexpected or mismatched function record: {line}")
        name = header[1]
        # A helper must also be distinct from entries compiled later in the log.
        if name in seen:
            raise SpillError(f"ptxas duplicate function {name}")
        seen.add(name)
        fields = spills.fullmatch(next(lines, ""))
        if not fields:
            raise SpillError(f"ptxas missing or malformed spill row for {name}")
        stack, stores, loads = map(int, fields.groups())
        if not entry:
            if stack or stores or loads:
                raise SpillError(f"ptxas nonzero stack or spills for helper {name}")
            continue
        registers = re.fullmatch(info + r"Used ([0-9]+) registers(?:, .*)?\s*", next(lines, ""))
        if not registers:
            raise SpillError(f"ptxas missing or malformed register row for {name}")
        rows[name] = (stores, loads, stack, int(registers[1]))
    if not rows:
        raise SpillError("ptxas reported no entry functions")
    return rows


def parse_cuobjdump(text):
    rows, current = {}, None
    for line in text.splitlines():
        if match := re.match(r"\s*Function ([^:]+):\s*$", line):
            current = match.group(1).strip()
            if current in rows:
                raise SpillError(f"cuobjdump duplicate function {current}")
            rows[current] = {}
        elif current is not None and "REG:" in line:
            if rows[current]:
                raise SpillError(f"cuobjdump duplicate resource row for {current}")
            for key, value in re.findall(r"\b([A-Z]+):(\d+)", line):
                if key in rows[current]:
                    raise SpillError(f"cuobjdump duplicate field {key} for {current}")
                rows[current][key] = int(value)
    if not rows:
        raise SpillError("cuobjdump reported no functions")
    parsed = {}
    for name, fields in rows.items():
        if not {"REG", "STACK", "LOCAL"} <= set(fields):
            raise SpillError(f"cuobjdump incomplete row for {name}: {sorted(fields)}")
        parsed[name] = (fields["STACK"], fields["LOCAL"], fields["REG"])
    return parsed


def merge_resources(names, ptxas_rows, cuobjdump_rows):
    expected = set(names)
    for label, rows in (("ptxas", ptxas_rows), ("cuobjdump", cuobjdump_rows)):
        if set(rows) != expected:
            raise SpillError(f"{label} kernel set mismatch: missing={sorted(expected - set(rows))} extra={sorted(set(rows) - expected)}")
    resources = {}
    for name in names:
        spill_stores, spill_loads, stack, registers = ptxas_rows[name]
        cuda_stack, local, cuda_registers = cuobjdump_rows[name]
        if stack != cuda_stack or registers != cuda_registers:
            raise SpillError(f"tool mismatch for {name}: ptxas {stack}/{registers}, cuobjdump {cuda_stack}/{cuda_registers}")
        resources[name] = Resource(spill_stores, spill_loads, stack, local, registers)
    return resources


def measure(names, source):
    ptx = compile_ptx(source)
    ptxas, cuobjdump = shutil.which("ptxas"), shutil.which("cuobjdump")
    if ptxas is None or cuobjdump is None:
        raise SpillError("ptxas or cuobjdump not found")
    with tempfile.TemporaryDirectory(prefix="minifield-spills-") as temporary:
        directory = Path(temporary)
        ptx_path, cubin_path = directory / "kernels.ptx", directory / "kernels.cubin"
        ptx_path.write_bytes(ptx)
        ptxas_result = run([ptxas, "-arch=sm_86", "-v", "-o", str(cubin_path), str(ptx_path)], "ptxas")
        cuobjdump_result = run([cuobjdump, "--dump-resource-usage", str(cubin_path)], "cuobjdump")
    return merge_resources(names, parse_ptxas(ptxas_result.stderr), parse_cuobjdump(cuobjdump_result.stdout))


def parse_baseline(text):
    budgets = {}
    for line_number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 6 or not IDENTIFIER.fullmatch(parts[0]):
            raise SpillError(f"baseline line {line_number}: malformed row")
        if parts[0] in budgets:
            raise SpillError(f"baseline line {line_number}: duplicate {parts[0]}")
        if any(not re.fullmatch(r"\d+", value) for value in parts[1:]):
            raise SpillError(f"baseline line {line_number}: invalid resource value")
        budgets[parts[0]] = Resource(*(int(value) for value in parts[1:]))
    return budgets


def render_baseline(names, resources):
    lines = [
        "# Native CUDA kernel resource budgets for sm_86.",
        "# Fields: kernel spill_stores spill_loads stack local registers",
        "# Missing kernels allow zero spill/stack/local and report registers for review.",
        "# Capture: python3 tools/check_spills.py --print-baseline > tools/spill_baseline.txt",
    ]
    for name in names:
        row = resources[name]
        lines.append(f"{name} {row.spill_stores} {row.spill_loads} {row.stack} {row.local} {row.registers}")
    return "\n".join(lines) + "\n"


def check_resources(names, resources, budgets):
    issues, notices = [], []
    for name in names:
        row, budget = resources[name], budgets.get(name)
        if budget is None:
            if any((row.spill_stores, row.spill_loads, row.stack, row.local)):
                issues.append(f"unlisted kernel {name}: nonzero spill/stack/local; missing budget allows zero")
            else:
                notices.append(f"unlisted kernel {name}: zero spill/stack/local; measured registers={row.registers} (review required for budget)")
            continue
        for field in ("spill_stores", "spill_loads", "stack", "local", "registers"):
            measured, allowed = getattr(row, field), getattr(budget, field)
            if measured > allowed:
                issues.append(f"kernel {name}: {field} increased from {allowed} to {measured}")
        if any((budget.spill_stores, budget.spill_loads, budget.stack, budget.local, row.spill_stores, row.spill_loads, row.stack, row.local)):
            notices.append(f"legacy resources {name}: measured {row} budget {budget}")
    for name in budgets:
        if name not in resources:
            issues.append(f"baseline kernel missing from compiled output: {name}")
    return issues, notices


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compile registered CUDA kernels offline and compare resource budgets.")
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--print-baseline", action="store_true", help="print a baseline candidate to stdout")
    arguments = parser.parse_args(argv)
    try:
        names, source = registry()
        resources = measure(names, source)
        if arguments.print_baseline:
            sys.stdout.write(render_baseline(names, resources))
            return 0
        try:
            text = arguments.baseline.read_text(encoding="utf-8")
        except OSError as error:
            raise SpillError(f"cannot read baseline {arguments.baseline}: {error}") from error
        issues, notices = check_resources(names, resources, parse_baseline(text))
        for notice in notices:
            print(notice)
        if issues:
            for issue in issues:
                print(f"error: {issue}", file=sys.stderr)
            return 1
        print(f"spill gate passed: {len(names)} kernels on sm_86")
        return 0
    except SpillError as error:
        print(f"check_spills: error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
