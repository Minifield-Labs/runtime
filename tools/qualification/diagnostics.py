#!/usr/bin/env python3
"""Compare teacher-forced traces and exercise MFRT slot rotations."""

import argparse
import heapq
import json
import math
import socket
import struct
import sys
import time
from collections import namedtuple
from pathlib import Path

HEADER = struct.Struct("<4sBBHQQI")
MAGIC = b"MFRT"
VERSION = 1
MAX_PAYLOAD = 16 * 1024 * 1024
MAX_FILE = 64 * 1024 * 1024
MAX_RETAINED = 64 * 1024 * 1024
MAX_TOKENS = 131_072
MAX_STEPS = 256
MAX_REPEAT = 8
MAX_TEACH = 64
NOISE = 0.05
CORRUPTION = 1.0
Frame = namedtuple("Frame", "op flags request_id session_id body size")
Trace = namedtuple("Trace", "prefix targets scores")


class DiagError(ValueError):
    pass


def need(condition, message):
    if not condition:
        raise DiagError(message)


def integer(value, label, limit=0xFFFFFFFF):
    need(type(value) is int and 0 <= value <= limit, f"{label}: u32/u64")
    return value


def finite(value, label):
    need(isinstance(value, int | float) and not isinstance(value, bool), label)
    try:
        ok = math.isfinite(value)
    except OverflowError:
        ok = False
    need(ok, f"{label}: finite")
    return float(value)


def _pairs(items):
    out = {}
    for key, value in items:
        need(key not in out, f"duplicate {key!r}")
        out[key] = value
    return out


def parse_json(data, label, limit):
    need(len(data) <= limit, f"{label}: JSON size")
    try:
        return json.loads(
            data,
            object_pairs_hook=_pairs,
            parse_float=lambda text: finite(float(text), label),
            parse_constant=lambda text: need(False, f"{label}: {text}"),
        )
    except (
        UnicodeDecodeError,
        json.JSONDecodeError,
        ValueError,
        RecursionError,
        OverflowError,
    ) as error:
        raise DiagError(f"{label}: invalid JSON: {error}") from error


def validate_trace(data, label):
    need(isinstance(data, dict) and set(data) == {"prefix", "targets", "scores"}, label)
    prefix, targets, rows = data["prefix"], data["targets"], data["scores"]
    need(isinstance(prefix, list) and isinstance(targets, list), label)
    need(isinstance(rows, list) and targets and len(rows) == len(targets), label)
    need(len(prefix) <= MAX_TOKENS and len(targets) <= MAX_TOKENS, label)
    need(all(type(x) is int and 0 <= x <= 0xFFFFFFFF for x in prefix), label)
    need(all(type(x) is int and 0 <= x <= 0xFFFFFFFF for x in targets), label)
    scores, width = [], None
    for step, row in enumerate(rows):
        need(isinstance(row, list) and len(row) >= 2, f"{label}: row")
        width = len(row) if width is None else width
        need(len(row) == width and targets[step] < width, f"{label}: shape")
        scores.append(tuple(finite(value, label) for value in row))
    return Trace(tuple(prefix), tuple(targets), tuple(scores))


def load_pair(path):
    try:
        with path.open("rb") as handle:
            data = parse_json(handle.read(MAX_FILE + 1), f"trace {path}", MAX_FILE)
    except OSError as error:
        raise DiagError(f"cannot read {path}: {error}") from error
    need(
        isinstance(data, dict)
        and set(data) == {"schema_version", "reference", "candidate"},
        "pair",
    )
    need(type(data["schema_version"]) is int and data["schema_version"] == 1, "schema")
    return validate_trace(data["reference"], "reference"), validate_trace(
        data["candidate"], "candidate"
    )


def nll(row, target):
    maximum = max(row)
    return (maximum - row[target]) + math.log(
        math.fsum(math.exp(x - maximum) for x in row)
    )


def top_two(row):
    (a, first), (b, second) = heapq.nlargest(
        2, enumerate(row), key=lambda item: (item[1], -item[0])
    )
    return {"top1": [a, first], "top2": [b, second], "margin": first - second}


def compare_traces(reference, candidate):
    need(reference.prefix == candidate.prefix, "prefix mismatch")
    need(reference.targets == candidate.targets, "target mismatch")
    need(len(reference.scores[0]) == len(candidate.scores[0]), "vocab width")
    left_nlls, right_nlls, divergences, first = [], [], 0, None
    pairs = zip(reference.scores, candidate.scores, reference.targets, strict=True)
    for step, (left, right, target) in enumerate(pairs):
        try:
            left_nll, right_nll = nll(left, target), nll(right, target)
        except OverflowError as error:
            raise DiagError(f"NLL overflow at {step}") from error
        need(math.isfinite(left_nll) and math.isfinite(right_nll), f"NLL {step}")
        left_nlls.append(left_nll)
        right_nlls.append(right_nll)
        left_top = max(range(len(left)), key=lambda i: (left[i], -i))
        right_top = max(range(len(right)), key=lambda i: (right[i], -i))
        if left_top != right_top:
            divergences += 1
            if first is None:
                first = {
                    "step": step,
                    "target": target,
                    "reference": top_two(left),
                    "candidate": top_two(right),
                }
    try:
        reference_mean = math.fsum(left_nlls) / len(left_nlls)
        candidate_mean = math.fsum(right_nlls) / len(right_nlls)
    except OverflowError as error:
        raise DiagError("NLL mean overflow") from error
    need(math.isfinite(reference_mean) and math.isfinite(candidate_mean), "overflow")
    delta = candidate_mean - reference_mean
    absolute = abs(delta)
    need(math.isfinite(delta) and math.isfinite(absolute), "score overflow")
    if absolute >= CORRUPTION:
        category = "corruption"
    elif absolute >= NOISE:
        category = "review"
    else:
        category = "noise"
    if category == "corruption" or divergences:
        status = "fail"
    elif category == "review":
        status = "review"
    else:
        status = "pass"
    return {
        "status": status,
        "category": category,
        "reference_nll": reference_mean,
        "candidate_nll": candidate_mean,
        "delta": delta,
        "absolute_delta": absolute,
        "divergence_count": divergences,
        "first_divergence": first,
    }


def exit_code(result):
    return {"pass": 0, "review": 2, "fail": 1}[result["status"]]


def report(result):
    print(
        f"mean NLL: reference={result['reference_nll']:.6f} "
        f"candidate={result['candidate_nll']:.6f} delta={result['delta']:+.6f} "
        f"abs_delta={result['absolute_delta']:.6f} ({result['category']})"
    )
    first = result["first_divergence"]
    if first is None:
        print("greedy divergence: none")
    else:

        def top(entry):
            one, two = entry["top1"], entry["top2"]
            return (
                f"top1={one[0]}:{one[1]:.6f} "
                f"top2={two[0]}:{two[1]:.6f} margin={entry['margin']:.6f}"
            )

        print(
            f"first greedy divergence step {first['step']} target {first['target']}: "
            f"reference {top(first['reference'])}; "
            f"candidate {top(first['candidate'])}; "
            f"total={result['divergence_count']}"
        )
    print(f"result: {result['status'].upper()}")


class Mfrt:
    def __init__(self, path, timeout=30.0):
        need(math.isfinite(timeout) and timeout > 0, "timeout")
        self.timeout, self.next_id = timeout, 1
        self.socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            self.socket.settimeout(timeout)
            self.socket.connect(str(path))
        except (OSError, OverflowError, ValueError) as error:
            self.socket.close()
            raise DiagError(f"cannot connect to {path}: {error}") from error

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.socket.close()

    def send(self, op, sid, body):
        rid = self.next_id
        self.next_id += 1
        try:
            payload = json.dumps(body, allow_nan=False, separators=(",", ":")).encode()
        except (TypeError, ValueError) as error:
            raise DiagError(f"encode: {error}") from error
        need(0 < len(payload) <= MAX_PAYLOAD, "payload")
        try:
            frame = HEADER.pack(MAGIC, VERSION, op, 0, rid, sid, len(payload))
            self.socket.settimeout(self.timeout)
            self.socket.sendall(frame + payload)
        except (OSError, OverflowError, ValueError) as error:
            raise DiagError(f"write: {error}") from error
        return rid

    def _read(self, count, deadline):
        data = bytearray()
        try:
            while len(data) < count:
                left = deadline - time.monotonic()
                need(left > 0, "timeout")
                try:
                    self.socket.settimeout(left)
                    chunk = self.socket.recv(count - len(data))
                except (OSError, OverflowError, ValueError) as error:
                    raise DiagError(f"read: {error}") from error
                need(chunk, "EOF")
                data.extend(chunk)
        finally:
            self.socket.settimeout(self.timeout)
        return bytes(data)

    def recv(self, deadline):
        magic, version, op, flags, rid, sid, length = HEADER.unpack(
            self._read(HEADER.size, deadline)
        )
        need(
            magic == MAGIC and version == VERSION and flags in (1, 2, 5) and rid,
            "header",
        )
        need(0 < length <= MAX_PAYLOAD, "length")
        body = parse_json(self._read(length, deadline), f"reply {rid}", MAX_PAYLOAD)
        need(isinstance(body, dict), "body")
        return Frame(op, flags, rid, sid, body, length)

    def read_until(self, expected, retained_limit=MAX_RETAINED):
        pending = dict(expected)
        chunks = {rid: [] for rid in expected}
        terminals, retained = {}, 0
        deadline = time.monotonic() + self.timeout
        while pending:
            frame = self.recv(deadline)
            need(frame.request_id in pending, "request ID")
            op, sid, max_chunks = pending[frame.request_id]
            need(frame.op == op, "opcode")
            if frame.flags == 1 and op in (4, 12):
                need(frame.session_id != 0, "session")
            else:
                need(frame.session_id == sid, "session")
            if frame.flags == 5:
                need(
                    set(frame.body) == {"code"} and isinstance(frame.body["code"], str),
                    "error",
                )
                raise DiagError(f"server error {frame.body['code']}")
            need(frame.flags in (1, 2), "flags")
            if frame.flags == 2:
                need(op == 6, "chunk")
                need(len(chunks[frame.request_id]) < max_chunks, "chunk count")
                need(retained + frame.size <= retained_limit, "retained bytes")
                retained += frame.size
                chunks[frame.request_id].append(frame.body)
            else:
                terminals[frame.request_id] = frame
                del pending[frame.request_id]
        return chunks, terminals, retained


def call(client, op, sid, body):
    rid = client.send(op, sid, body)
    _, terminals, _ = client.read_until({rid: (op, sid, 0)})
    frame = terminals[rid]
    if op not in (3, 7):
        need(frame.body == {}, "body")
    return frame


def collect(chunks, output):
    need(chunks, "chunks")
    if output == "tokens":
        need(all(set(body) == {"token"} for body in chunks), "token fields")
        return [integer(body["token"], "token") for body in chunks]
    rows, width = [], None
    for body in chunks:
        need(set(body) == {"logits"}, "logits fields")
        values = body["logits"]
        need(isinstance(values, list) and values, "logits")
        width = len(values) if width is None else width
        need(len(values) == width, "width")
        rows.append(tuple(finite(value, "logit") for value in values))
    return rows


def preflight(client, model, output, needed):
    models = call(client, 3, 0, {}).body.get("models")
    need(isinstance(models, list), "models")
    for entry in models:
        if isinstance(entry, dict) and entry.get("model_id") == model:
            inputs, outputs = entry.get("inputs"), entry.get("outputs")
            need(isinstance(inputs, list) and "tokens" in inputs, "tokens")
            need(isinstance(outputs, list) and output in outputs, "output")
            max_tokens = integer(entry.get("max_tokens"), "max_tokens")
            need(needed <= max_tokens, "max_tokens")
            print(
                f"preflight: model={model} device={entry.get('device')} "
                f"inputs={inputs} outputs={outputs} max_tokens={max_tokens}"
            )
            print(
                "preflight note: send order does not establish shared batching; "
                "verify dispatch with server counters or trace"
            )
            return
    raise DiagError(f"model {model!r} not resident")


def open_session(client, model, max_tokens):
    return call(
        client, 4, 0, {"model_id": model, "limits": {"max_tokens": max_tokens}}
    ).session_id


def prefill(client, sid, values):
    call(client, 5, sid, {"tokens": list(values)})


def close_session(client, sid):
    call(client, 10, sid, {})


def generate_body(output, max_steps, credits):
    return {
        "output": output,
        "priority": "Live",
        "credits": credits,
        "max_steps": max_steps,
    }


def generate_raw(client, sid, output, max_steps, credits, retained_limit=MAX_RETAINED):
    rid = client.send(6, sid, generate_body(output, max_steps, credits))
    chunks, terminals, retained = client.read_until(
        {rid: (6, sid, max_steps)}, retained_limit
    )
    need(terminals[rid].body == {}, "Generate")
    return collect(chunks[rid], output), retained


def generate_once(client, model, prompt, max_steps, output):
    sid = open_session(client, model, len(prompt) + max_steps)
    prefill(client, sid, prompt)
    result, _ = generate_raw(client, sid, output, max_steps, max_steps)
    close_session(client, sid)
    return result


def teacher_trace(client, model, prefix, targets):
    needed = len(prefix) + len(targets)
    preflight(client, model, "logits", needed)
    sid = open_session(client, model, needed)
    prefill(client, sid, prefix)
    rows, width, retained = [], None, 0
    for target in targets:
        snapshot = call(client, 7, sid, {})
        need(set(snapshot.body) == {"snapshot_id"}, "snapshot")
        snapshot_id = integer(
            snapshot.body["snapshot_id"], "snapshot_id", 0xFFFFFFFFFFFFFFFF
        )
        need(snapshot_id > 0, "snapshot ID")
        generated, used = generate_raw(
            client, sid, "logits", 1, 1, MAX_RETAINED - retained
        )
        retained += used
        row = generated[0]
        width = len(row) if width is None else width
        need(len(row) == width and target < width, "logits")
        rows.append(row)
        call(client, 8, sid, {"snapshot_id": snapshot_id})
        prefill(client, sid, (target,))
    close_session(client, sid)
    return Trace(prefix, targets, tuple(rows))


def compare_outputs(expected, observed, label):
    if set(expected) != set(observed):
        return [f"{label}: prompt set"]
    return [
        f"{label}: logical prompt {logical} differs"
        for logical in sorted(expected)
        if expected[logical] != observed[logical]
    ]


def rotate(client, model, prompts, max_steps, output, repeat):
    preflight(client, model, output, max(len(p) + max_steps for p in prompts))
    oracle = {}
    for logical, prompt in enumerate(prompts):
        oracle[logical] = generate_once(client, model, prompt, max_steps, output)
    errors = []
    for repeat_pass in range(1, repeat):
        observed = {}
        for logical, prompt in enumerate(prompts):
            observed[logical] = generate_once(client, model, prompt, max_steps, output)
        mismatches = compare_outputs(oracle, observed, f"repeat pass {repeat_pass}")
        errors.extend(mismatches)
        if not mismatches:
            print(f"repeat pass {repeat_pass}: exact match on {len(prompts)} prompts")
    count = len(prompts)
    for shift in range(count):
        order = [(index + shift) % count for index in range(count)]
        handles = {}
        for logical in order:
            sid = open_session(client, model, len(prompts[logical]) + max_steps)
            prefill(client, sid, prompts[logical])
            handles[logical] = sid
        requests = {}
        for logical in order:
            body = generate_body(output, max_steps, 0)
            requests[client.send(6, handles[logical], body)] = logical
        grants = [{"request_id": rid, "credits": max_steps} for rid in requests]
        grant = client.send(11, 0, {"grants": grants})
        expected = {
            rid: (6, handles[logical], max_steps) for rid, logical in requests.items()
        }
        expected[grant] = (11, 0, 0)
        chunks, terminals, _ = client.read_until(expected)
        need(terminals[grant].body == {}, "Credit")
        observed = {}
        for rid, logical in requests.items():
            need(terminals[rid].body == {}, "Generate")
            observed[logical] = collect(chunks[rid], output)
        for logical in order:
            close_session(client, handles[logical])
        mismatches = compare_outputs(
            oracle, observed, f"rotation {shift} order {order}"
        )
        errors.extend(mismatches)
        if not mismatches:
            print(f"rotation {shift} order {order}: exact match on {count} prompts")
    if errors:
        for error in errors:
            print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"rotate passed: {count} prompts, {count} rotations, {repeat} runs")
    print(
        "dispatch note: send order does not establish shared batching; "
        "verify with server dispatch counters or trace"
    )
    return 0


def parse_tokens(text, label):
    need(isinstance(text, str) and text, f"{label}: comma-separated u32")
    parts = text.split(",")
    need(len(parts) <= MAX_TOKENS, f"{label}: token count")
    values = []
    for index, part in enumerate(parts):
        need(part.isascii() and part.isdigit(), f"{label}[{index}]: u32")
        try:
            value = int(part)
        except ValueError as error:
            raise DiagError(f"{label}[{index}]: u32") from error
        need(value <= 0xFFFFFFFF, f"{label}[{index}]: u32")
        values.append(value)
    return tuple(values)


def run_scores(arguments):
    reference, candidate = load_pair(arguments.input)
    result = compare_traces(reference, candidate)
    report(result)
    return exit_code(result)


def run_teacher_force(arguments):
    prefix = parse_tokens(arguments.prefix, "--prefix")
    targets = parse_tokens(arguments.targets, "--targets")
    need(
        len(prefix) + len(targets) <= MAX_TOKENS and len(targets) <= MAX_TEACH,
        "teacher bounds",
    )
    with Mfrt(arguments.socket, arguments.timeout) as client:
        reference = teacher_trace(client, arguments.reference_model, prefix, targets)
        candidate = teacher_trace(client, arguments.model, prefix, targets)
        result = compare_traces(reference, candidate)
        report(result)
        return exit_code(result)


def run_rotate(arguments):
    prompts = [
        parse_tokens(value, f"--prompt[{i}]")
        for i, value in enumerate(arguments.prompt)
    ]
    need(2 <= len(prompts) <= 4 and len(set(prompts)) == len(prompts), "rotate prompts")
    need(
        1 <= arguments.max_steps <= MAX_STEPS and 1 <= arguments.repeat <= MAX_REPEAT,
        "rotate bounds",
    )
    with Mfrt(arguments.socket, arguments.timeout) as client:
        return rotate(
            client,
            arguments.model,
            tuple(prompts),
            arguments.max_steps,
            arguments.output,
            arguments.repeat,
        )


def build_parser():
    parser = argparse.ArgumentParser(
        description="Teacher-forced score and MFRT slot-rotation diagnostics."
    )
    subcommands = parser.add_subparsers(dest="command", required=True)
    scores = subcommands.add_parser("scores", help="compare a paired score trace")
    scores.add_argument("--input", type=Path, required=True)
    scores.set_defaults(handler=run_scores)
    teacher = subcommands.add_parser(
        "teacher-force", help="compare live teacher-forced scores"
    )
    for name in ("--socket", "--model", "--reference-model", "--prefix", "--targets"):
        teacher.add_argument(
            name, type=Path if name == "--socket" else str, required=True
        )
    teacher.add_argument("--timeout", type=float, default=30.0)
    teacher.set_defaults(handler=run_teacher_force)
    rotate = subcommands.add_parser("rotate", help="compare slot rotations and repeats")
    rotate.add_argument("--socket", type=Path, required=True)
    rotate.add_argument("--model", required=True)
    rotate.add_argument("--prompt", action="append", required=True)
    rotate.add_argument("--max-steps", type=int, default=1)
    rotate.add_argument("--output", choices=("tokens", "logits"), default="tokens")
    rotate.add_argument("--repeat", type=int, default=2)
    rotate.add_argument("--timeout", type=float, default=30.0)
    rotate.set_defaults(handler=run_rotate)
    return parser


def main(argv=None):
    arguments = build_parser().parse_args(argv)
    try:
        return arguments.handler(arguments)
    except DiagError as error:
        print(f"diagnostics: error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
