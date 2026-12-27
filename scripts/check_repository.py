#!/usr/bin/env python3
"""Check repository paths, naming and explicit runtime configuration (Python 3.11+)."""

import argparse
import html
import re
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import unquote, urlsplit

NAME_EXEMPT_DIRS = (
    Path("contracts"),
    Path("docs/research"),
    Path("crates/decoding-protocol/fixtures"),
)
NAME_EXEMPT_FILES = {Path("THIRD_PARTY.md"), Path("scripts/check_repository.py")}
# Include concatenated identifiers, but only match the old unversioned fixture
# stem as a complete component (including underscore-delimited components).
PROHIBITED_NAME = re.compile(
    r"lfm[._ \t-]*[23]|(?<![a-z0-9])lfm(?![a-z0-9])"
    r"|d[._ \t-]*1[._ \t-]*omni|detector(?:[._-]*e|[ \t]+e(?![a-z]))"
    r"|liquid[._ \t-]*(?:codec|ai)|depth[._ \t-]*former"
    r"|turn[._ \t-]*detector|trained[._ \t-]*tiny|voice[._ \t-]*bench"
    r"|magic[._ \t-]*box",
    re.IGNORECASE,
)
ENV_OPERATIONS = {"var", "var_os", "vars", "vars_os", "set_var", "remove_var"}
Aliases = dict[str, "str | Aliases"]
ENV: Aliases = {op: op for op in ENV_OPERATIONS}
BUILTINS: Aliases = {"std": {"env": ENV}, "env": ENV}
PERSONAL_PATH = re.compile(r"/" + r"Users/[^\s`\"'<>)]*")
INLINE_LINK = re.compile(
    r"\]\(\s*(?P<target><[^>\n]+>|(?:\\.|[^\s()]|\([^\s()]*\))+)(?:\s+[^\n)]*)?\s*\)"
)
REFERENCE_LINK = re.compile(
    r"(?m)^ {0,3}\[(?!\^)[^]\n]+\]:\s*(?P<target><[^>\n]+>|\S+)"
)
RUST_NON_CODE = re.compile(
    r'//|/\*|(?:br|cr|r)(#{0,255})"|[bc]?"'
    r"|b?'(?:\\u\{[0-9a-fA-F_]+\}|\\x[0-9a-fA-F]{2}|\\.|[^'\\\n])'"
)
BLOCK_COMMENT = re.compile(r"/\*|\*/")
RUST_TOKEN = re.compile(r"(?:r#)?\w+|::|\S")
STRING_VALUE = re.compile(r'(?:r(#{0,255}))?"(.*)"(?(1)\1)', re.DOTALL)

# A positive cfg(any(test, ...)) can also activate in production. Check both
# policies there; only a required test predicate relaxes the core rule.
PRODUCTION, SHARED, TEST_ONLY = range(3)


def blank(text: str) -> str:
    return "".join("\n" if character == "\n" else " " for character in text)


def rust_code(source: str) -> tuple[str, dict[int, int]]:
    """Mask comments and literals, keeping offsets and one token per literal."""
    output = list(source)
    literals = {}
    index = 0
    while match := RUST_NON_CODE.search(source, index):
        start, index = match.span()
        if match[0] == "//":
            end = source.find("\n", index)
            index = len(source) if end == -1 else end
        elif match[0] == "/*":
            depth = 1
            for delimiter in BLOCK_COMMENT.finditer(source, index):
                depth += 1 if delimiter[0] == "/*" else -1
                if not depth:
                    index = delimiter.end()
                    break
            else:
                index = len(source)
        else:
            if match[1] is not None:
                closing = '"' + match[1]
                end = source.find(closing, index)
                index = len(source) if end == -1 else end + len(closing)
            elif match[0].endswith('"'):
                while index < len(source):
                    if source[index] == "\\":
                        index += 2
                    elif source[index] == '"':
                        index += 1
                        break
                    else:
                        index += 1
            literals[start] = index
        output[start:index] = blank(source[start:index])
        if start in literals:
            output[start] = '"'
    return "".join(output), literals


def module_base(path: Path) -> Path:
    if path.stem in {"lib", "main", "mod"} or path.parent.name in {
        "examples", "bin", "benches",
    }:
        return path.parent
    return path.with_suffix("")


class RustSource:
    """Lex once; use balanced token ranges for attributes, imports and calls."""

    def __init__(self, source: str):
        self.source = source
        code, self.literal_ends = rust_code(source)
        self.words: list[str] = []
        self.offsets: list[int] = []
        self.close: dict[int, int] = {}
        self.public_imports: set[int] = set()
        self.inline_modules: dict[int, str] = {}
        stack = []
        for token in RUST_TOKEN.finditer(code):
            word = token[0].removeprefix("r#")
            if word in ("{", "(", "["):
                stack.append(len(self.words))
            elif word in ("}", ")", "]") and stack:
                self.close[stack.pop()] = len(self.words)
            self.words.append(word)
            self.offsets.append(token.start())

    def string(self, index: int) -> str | None:
        start = self.offsets[index]
        if start in self.literal_ends:
            literal = self.source[start:self.literal_ends[start]]
            if match := STRING_VALUE.fullmatch(literal):
                return match[2]
        return None

    def arguments(self, start: int, end: int) -> Iterator[tuple[int, int]]:
        """Split a cfg or use group at top-level commas."""
        index = start
        while index < end:
            if self.words[index] == ",":
                if start < index:
                    yield start, index
                start = index + 1
            index = self.close.get(index, index) + 1
        if start < end:
            yield start, end

    def cfg_scope(self, start: int, end: int, negative: bool = False) -> int:
        if start < end and self.words[end - 1] == ",":
            end -= 1
        if start >= end:
            return PRODUCTION
        operator = self.words[start]
        if operator == "test" and start + 1 == end:
            return PRODUCTION if negative else TEST_ONLY
        if operator not in {"all", "any", "not"} or start + 1 not in self.close:
            return PRODUCTION
        children = [
            self.cfg_scope(a, b, negative ^ (operator == "not"))
            for a, b in self.arguments(start + 2, self.close[start + 1])
        ]
        if not any(children):
            return PRODUCTION
        if (operator == "any") ^ negative and min(children) != TEST_ONLY:
            return SHARED
        return max(children)

    def item_end(self, index: int) -> int:
        # Skip signatures, including const array lengths and grouped visibility.
        while index < len(self.words):
            if self.words[index] in (";", "{"):
                return self.close.get(index, index) + 1
            index = self.close.get(index, index) + 1
        return index

    def test_items(self, path: Path, modules: dict[Path, int]) -> bytearray:
        """Mark annotated bodies and record the corresponding external modules."""
        words = self.words
        scopes = bytearray(len(words))
        base = module_base(path)
        inline: list[tuple[int, str]] = []
        index = 0
        while index < len(words):
            while inline and index >= inline[-1][0]:
                inline.pop()
            start = index
            scope = PRODUCTION
            override = None
            while index < len(words) and words[index] == "#":
                inner = words[index + 1:index + 2] == ["!"]
                opening = index + 1 + inner
                if opening not in self.close or words[opening] != "[":
                    break
                end = self.close[opening]
                attr = opening + 1
                if words[attr:end] == ["test"] or words[end - 2:end] == ["::", "test"]:
                    scope = TEST_ONLY
                elif words[attr:attr + 2] == ["cfg", "("]:
                    scope = max(scope, self.cfg_scope(attr + 2, end - 1))
                elif words[attr:attr + 2] == ["path", "="] and attr + 2 < end:
                    override = self.string(attr + 2)
                index = end + 1
                if inner and scope:
                    stop = inline[-1][0] if inline else len(words)
                    scopes[start:stop] = bytes([max(scopes[start], scope)]) * (stop - start)
                    scope = PRODUCTION
            if index >= len(words):
                break
            if scope > scopes[index]:
                stop = self.item_end(index)
                scopes[start:stop] = bytes([scope]) * (stop - start)
            if words[index] == "pub":
                index += 1
                if words[index:index + 1] == ["("]:
                    index = self.close.get(index, index) + 1
                if words[index:index + 1] == ["use"]:
                    self.public_imports.add(index)
            if index + 2 < len(words) and words[index] == "mod":
                name = words[index + 1]
                if words[index + 2] == "{" and index + 2 in self.close:
                    inline.append((self.close[index + 2], name))
                    self.inline_modules[index + 2] = name
                elif words[index + 2] == ";" and scopes[index]:
                    parent = base.joinpath(*(part for _, part in inline))
                    if override is not None:
                        file = (parent if inline else path.parent) / override
                        directory = file.parent if file.name == "mod.rs" else file.with_suffix("")
                    else:
                        directory = parent / name
                        file = directory.with_suffix(".rs")
                    modules[file] = scopes[index]
                    modules[directory] = scopes[index]
            index += 1
        return scopes

    def use_paths(
        self, start: int, end: int, prefix: tuple[str, ...] = ()
    ) -> Iterator[tuple[tuple[str, ...], str]]:
        """Expand Rust use trees into imported paths and local spellings."""
        words = self.words
        for first, stop in self.arguments(start, end):
            parts = list(prefix)
            for index in range(first, stop):
                word = words[index]
                if word == "{" and index in self.close:
                    yield from self.use_paths(index + 1, self.close[index], tuple(parts))
                    break
                if word == "as" and index + 1 < stop:
                    yield tuple(parts), words[index + 1]
                    break
                if word not in {"::", "self"}:
                    parts.append(word)
            else:
                if parts:
                    yield tuple(parts), parts[-1]

    @staticmethod
    def resolve(path: tuple[str, ...], aliases: Aliases) -> str | Aliases | None:
        name: str | Aliases | None = aliases
        for component in path:
            if not isinstance(name, dict):
                return None
            if component == "*":
                return name if len(path) > 1 else None
            name = name.get(component)
        return name

    def gpu_read(self, function: int) -> bool:
        opening = function + 1
        if self.words[opening:opening + 2] == ["::", "<"]:
            # Explicit type arguments don't make a direct call indirect.
            depth = 1
            opening += 2
            while opening < len(self.words) and depth:
                word = self.words[opening]
                if word == ";":
                    return False
                depth += (word == "<") - (word == ">")
                opening = self.close.get(opening, opening) + 1
        if opening not in self.close or self.words[opening] != "(":
            return False  # Function value, not a direct call.
        end = self.close[opening]
        if self.words[end - 1] == ",":
            end -= 1
        return end == opening + 2 and self.string(opening + 1) == "MINIFIELD_REQUIRE_GPU"

    def environment_uses(
        self, start: int, end: int, inherited: Aliases, module: Path | None,
        exports: dict[Path, Aliases], private: dict[Path, Aliases],
    ) -> Iterator[tuple[int, bool]]:
        """Yield token index and whether this use is permitted in a test."""
        words = self.words
        # Imports have block scope and can appear after the code that uses them.
        imports = {}
        pending = []
        index = start
        while index < end:
            if words[index] == "{" and index in self.close:
                index = self.close[index] + 1
            elif words[index] == "use" and words[index + 1:index + 2] != ["<"]:
                stop = index + 1
                while stop < end and words[stop] != ";":
                    stop += 1
                imports[index] = stop
                for path, alias in self.use_paths(index + 1, stop):
                    pending.append((index, path, alias))
                index = stop + 1
            else:
                index += 1

        aliases = inherited.copy() if pending else inherited
        while pending:
            unresolved = []
            for index, path, alias in pending:
                name = self.resolve(path, aliases)
                if not name:
                    unresolved.append((index, path, alias))
                    continue
                if isinstance(name, str):
                    yield index, True  # The core ban also covers named imports.
                if alias != "_":
                    if alias == "*":
                        bindings = {
                            key: value for key, value in name.items()
                            if key not in {"super", "crate"}
                        }
                    else:
                        bindings = {alias: name}
                    aliases.update(bindings)
                    # Module imports are visible to descendants, but a use
                    # inside a function or other block stays in that block.
                    if module is not None:
                        table = exports if index in self.public_imports else private
                        table.setdefault(module, {}).update(bindings)
            if len(unresolved) == len(pending):
                break
            pending = unresolved

        index = start
        while index < end:
            word = words[index]
            if index in imports:
                index = imports[index]
            elif word == "{" and index in self.close:
                child = aliases
                child_module = None
                if index in self.inline_modules:
                    # Blocks inherit bindings; an inline module instead moves
                    # one level down and sees its parent through `super`.
                    name = self.inline_modules[index]
                    if module is not None:
                        child_module = module / name
                    namespace = aliases.get(name)
                    child = BUILTINS | {
                        "super": aliases, "crate": aliases.get("crate", aliases)
                    }
                    if isinstance(namespace, dict):
                        child.update(namespace)
                yield from self.environment_uses(
                    index + 1, self.close[index], child, child_module, exports, private
                )
                index = self.close[index]
            elif word in aliases and (index == start or words[index - 1] != "."):
                # A local alias doesn't name the final component of another
                # module's path, e.g. `use helper::read; file::read(...)`.
                if (
                    index >= start + 2 and words[index - 1] == "::"
                    and words[index - 2].isidentifier()
                    and words[index - 2] != "self" and word != "std"
                ):
                    index += 1
                    continue
                first = index
                name = aliases[word]
                while (
                    isinstance(name, dict) and index + 2 < end
                    and words[index + 1] == "::" and words[index + 2] in name
                ):
                    name = name[words[index + 2]]
                    index += 2
                if isinstance(name, str):
                    yield first, name in {"var", "var_os"} and self.gpu_read(index)
            index += 1


def module_ancestors(module: Path) -> Iterator[Path]:
    # A nested src/tests/ directory is a module, not an integration-test root.
    roots = {"src", "tests", "examples", "bin", "benches"}
    depth = next((i for i, part in enumerate(module.parts, 1) if part in roots), 0)
    while len(module.parts) > depth:
        module = module.parent
        yield module


def module_tree(exports: dict[Path, Aliases]) -> dict[Path, Aliases]:
    """Index public environment names under their declaring module, not the caller."""
    modules = {module: names.copy() for module, names in exports.items()}
    for module in exports:
        for parent in module_ancestors(module):
            modules.setdefault(parent, {})[module.name] = modules[module]
            module = parent
    return modules


def module_aliases(
    path: Path, text: str, modules: dict[Path, Aliases], private: dict[Path, Aliases]
) -> Aliases:
    base = module_base(path)
    chain = [base, *module_ancestors(base)]
    root_path = chain[-1]
    # Overlay private names only along this caller's ancestor chain. Both
    # `crate::parent::read` and `super::read` must see the same bindings,
    # without changing the public tree shared with unrelated callers.
    visible = {}
    child = None
    for module in chain:
        names = modules.get(module, {})
        if module in private or child is not None:
            names = names | private.get(module, {})
            if child is not None:
                names[child.name] = visible[child]
            child = module
        visible[module] = names
    root = visible[root_path]
    if not root:
        return {}
    scope = root
    for module in reversed(chain[:-1]):
        scope = {"super": scope, **visible[module]}
    # Cargo also compiles top-level integration tests as crate roots, where
    # `mod helper;` loads tests/helper.rs or tests/helper/mod.rs.
    if root_path.name == "tests" and path.parent == root_path:
        scope = root | scope
    if "crate" not in text and not any(name in text for name in scope):
        return {}
    return {"crate": root, **scope}


def markdown_prose(source: str) -> str:
    source = re.sub(
        r"(?ms)^ {0,3}(`{3,}|~{3,})[^\n]*\n.*?^ {0,3}\1[^\n]*$",
        lambda match: blank(match[0]),
        source,
    )
    return re.sub(r"(`+)(?:(?!\1)[\s\S])*?\1", lambda match: blank(match[0]), source)


def audit(root: Path, files: list[Path]) -> list[str]:
    errors = []
    test_modules: dict[Path, int] = {}
    environment: dict[Path, list[tuple[int, int, bool]]] = {}
    exports: dict[Path, Aliases] = {}
    private: dict[Path, Aliases] = {}
    qualified_sources: dict[Path, str] = {}

    def scan_rust(path: Path, text: str, aliases: Aliases) -> None:
        rust = RustSource(text)
        scopes = rust.test_items(path, test_modules)
        environment[path] = [
            (text.count("\n", 0, rust.offsets[index]) + 1, scopes[index], allowed)
            for index, allowed in rust.environment_uses(
                0, len(rust.words), aliases, module_base(path), exports, private
            )
        ]

    def report(path: Path, text: str, position: int, message: str) -> None:
        line = text.count("\n", 0, position) + 1
        errors.append(f"{path.relative_to(root)}:{line}: {message}")

    def cargo_paths(
        path: Path, text: str, value: dict, trail: tuple[str, ...] = ()
    ) -> None:
        dependency = any(
            part in {"dependencies", "dev-dependencies", "build-dependencies"}
            for part in trail
        ) or (trail and trail[0] in {"patch", "replace"})
        if dependency and isinstance(value.get("path"), str):
            target = (path.parent / value["path"]).resolve()
            literal = re.search(
                r"\bpath\s*=\s*['\"]" + re.escape(value["path"]) + r"['\"]", text
            )
            position = literal.start() if literal else 0
            if not target.is_relative_to(root) or not (
                target / "Cargo.toml"
            ).resolve().is_relative_to(root):
                report(
                    path,
                    text,
                    position,
                    f"Cargo dependency {'.'.join(trail)} leaves repository: {value['path']}",
                )
            elif not (target / "Cargo.toml").is_file():
                report(
                    path,
                    text,
                    position,
                    f"Cargo dependency {'.'.join(trail)} has no Cargo.toml: {value['path']}",
                )
        for name, child in value.items():
            if isinstance(child, dict):
                cargo_paths(path, text, child, (*trail, name))

    def names(path: Path, text: str) -> None:
        for match in PROHIBITED_NAME.finditer(text):
            report(
                path, text, match.start(),
                f"prohibited model, vendor or product name: {match[0]}",
            )

    for path in sorted(files):
        relative = path.relative_to(root)
        check_names = relative not in NAME_EXEMPT_FILES and not any(
            directory in relative.parents for directory in NAME_EXEMPT_DIRS
        )
        if check_names:
            names(path, relative.as_posix())
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if "\0" in text:
            continue
        if check_names:
            names(path, text)
        if path.name == "Cargo.toml":
            try:
                cargo_paths(path, text, tomllib.loads(text))
            except tomllib.TOMLDecodeError as error:
                report(path, text, 0, f"invalid Cargo TOML: {error}")
        if path.suffix == ".rs":
            if "env" in text or ("test" in text and "mod" in text):
                scan_rust(relative, text, BUILTINS)
            if "::" in text or "use" in text:
                qualified_sources[relative] = text
        if path.suffix.lower() == ".md":
            prose = markdown_prose(text)
            for expression in (INLINE_LINK, REFERENCE_LINK):
                for match in expression.finditer(prose):
                    target = html.unescape(
                        match["target"].removeprefix("<").removesuffix(">")
                    )
                    target = re.sub(r"\\([\\`*{}\[\]()#+.!_<> -])", r"\1", target)
                    parsed = urlsplit(target)
                    if (
                        parsed.scheme
                        or parsed.netloc
                        or not parsed.path
                        or parsed.path.startswith("/")
                    ):
                        continue
                    destination = (path.parent / unquote(parsed.path)).resolve()
                    if (
                        not destination.is_relative_to(root)
                        or not destination.is_file()
                    ):
                        report(
                            path,
                            text,
                            match.start(),
                            f"Markdown target isn't a repository file: {target}",
                        )
        if relative.parts[:2] != ("docs", "research"):
            for match in PERSONAL_PATH.finditer(text):
                report(
                    path,
                    text,
                    match.start(),
                    "personal absolute path in active repository content",
                )
    # Re-exports and imports from ancestors may form chains across files.
    known = 0
    while (count := sum(map(len, exports.values())) + sum(map(len, private.values()))) > known:
        known = count
        modules = module_tree(exports)
        for path, text in qualified_sources.items():
            if aliases := module_aliases(path, text, modules, private):
                scan_rust(path, text, BUILTINS | aliases)

    for path, uses in environment.items():
        if "tests" in path.parts or path.name in {"test.rs", "tests.rs"}:
            file_scope = TEST_ONLY
        else:
            file_scope = test_modules.get(path, PRODUCTION)
            for parent in path.parents:
                file_scope = max(file_scope, test_modules.get(parent, PRODUCTION))
        for line, scope, allowed in uses:
            scope = max(scope, file_scope)
            if scope != PRODUCTION and not allowed:
                errors.append(
                    f"{path}:{line}: runtime environment configuration in Rust test; "
                    "only literal MINIFIELD_REQUIRE_GPU reads are allowed"
                )
            elif (
                scope != TEST_ONLY
                and path.parts[0] == "crates"
                and "src" in path.parts
                and path.parts[1] != "infer-cli"
            ):
                errors.append(f"{path}:{line}: runtime environment configuration in core source")
    return errors


def repository_files(root: Path) -> list[Path]:
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=root,
        check=True,
        capture_output=True,
    )
    return [
        root / name.decode("utf-8")
        for name in sorted(set(result.stdout.split(b"\0")))
        if name and (root / name.decode("utf-8")).is_file()
    ]


def self_test() -> None:
    with tempfile.TemporaryDirectory(prefix="minifield-repository-check-") as temporary:
        root = Path(temporary).resolve()

        def check(
            sources: dict[str, str | bytes], *expected: tuple[str, int, str]
        ) -> None:
            files = []
            for name, source in sources.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(source if isinstance(source, bytes) else source.encode())
                files.append(path)
            errors = audit(root, files)
            for name, line, message in expected:
                prefix = f"{name}:{line}: {message}"
                match = next((e for e in errors if e.startswith(prefix)), None)
                assert match is not None, (prefix, errors)
                errors.remove(match)
            assert not errors, errors

        core = "crates/core/src/lib.rs"
        cli = "crates/infer-cli/src/main.rs"
        integration = "crates/core/tests/common/mod.rs"
        core_env = "runtime environment configuration in core source"
        test_env = "runtime environment configuration in Rust test"
        retired = "prohibited model, vendor or product name"
        check({
            "Cargo.toml": '[dependencies]\nlocal = { path = "crates/core" }\n',
            "crates/core/Cargo.toml": '[package]\nname = "core"\nversion = "0.1.0"\n',
            "README.md": "[core](crates/core/Cargo.toml)\n"
                         "[external](https://example.com)\n[fragment](#example)\n",
            "docs/model-325.md": "A detector example, codec or voice model. D1, LFM4, xlfm, 2.5.",
            "data/raw": b"\xfflfm2",
            "data/binary": b"\0lfm3",
            "contracts/nested/Lfm2.json": "LiquidAI",
            "docs/research/Lfm2.md": "turn_detector",
            "THIRD_PARTY.md": "LiquidAI",
            "crates/decoding-protocol/fixtures/nested/Lfm2.json": "magicbox",
            "scripts/check_repository.py": "LFM3",
        })
        personal = "/" + "Users/developer/private/model\n"
        check(
            {
                "Cargo.toml": '[dependencies]\nmissing = { path = "absent" }\n'
                              'outside = { path = ".." }\n',
                "README.md": "[missing](absent.md)\n[ref]: absent-ref.md\n" + personal,
                "THIRD_PARTY.md": "LiquidAI\n" + personal,
                "docs/research/history.md": "LFM2\n[broken](absent.md)\n",
                core: 'fn live() { std::env::var("LIVE"); }\n',
            },
            ("Cargo.toml", 2, "Cargo dependency dependencies.missing has no Cargo.toml"),
            ("Cargo.toml", 3, "Cargo dependency dependencies.outside leaves repository"),
            ("README.md", 1, "Markdown target"),
            ("README.md", 2, "Markdown target"),
            ("README.md", 3, "personal absolute"),
            ("THIRD_PARTY.md", 2, "personal absolute"),
            ("docs/research/history.md", 2, "Markdown target"),
            (core, 1, core_env),
        )
        for spelling in (
            "LfM2", "lFM25", "LFM2.5", "lFm-2", "LfM3", "LfM3a", "LFM_3",
            "d1-OmNi", "D1Omni", "DeTecTor.E", "DetectorE", "Liquid_Codec",
            "LiquidCodec", "DePtHfOrMeR", "Depth-Former", "TurN_Detector",
            "TurnDetector", "Trained.TINY", "TrainedTiny", "Voice_Bench",
            "VoiceBench", "LiQuIdAI", "Liquid-AI", "MaGicBox", "magic.box",
        ):
            check(
                {core: f"// header\nstruct Pre{spelling}Adapter;\n"},
                (core, 2, retired),
            )
        hits = {
            "docs/guide.md": "```text\nDetector E\n```",
            "data/weights.json": '{\n  "architecture": "liQuid codec"\n}',
            "Cargo.lock": '# Metadata\nname = "voice-bench"',
            ".github/workflows/quality.yml": "# CI\n# (d1_omni)",
            ".gitignore": "# fixtures\nnumerical-lfm-001*",
            "crates/core/tests/input.rs": 'fn test() {}\n// [trained tiny]',
            "contracts-old/legacy": "\nlfm",
            "nested/contracts/fixture.json": "\nlfm2",
            "docs/research-notes/plan.md": "\nlfm3",
            "src/THIRD_PARTY.md": "\nMagic Box",
            "crates/decoding-protocol/fixtures-old/example": "\nDepth Former",
            "other/check_repository.py": "\nTurn.Detector",
        }
        check(hits, *((name, 2, retired) for name in hits))
        for name in ("tests/oracle_lfm.rs", "files/LFM3a.bin", "data/VoiceBench/x"):
            check({name: b"\xff"}, (name, 1, retired))

        check({
            core: r'''const DOC: &str = r##"#[test] fn x(){std::env::var("OTHER");}"##;
const TEXT: &str = "escaped \"std::env::var_os(\"OTHER\")\"";
const BRACE: char = '}';
/* nested /* std::env::var */ comment */
fn local() { env::temp_dir(); let _ = std::env::consts::OS; }
#[cfg(test)]
mod arbitrary {
    use std::{env as process};
    fn helper() {
        process /* outer /* nested */ */ ::var_os(
            // only the actual token counts
            r##"MINIFIELD_REQUIRE_GPU"##, /* trailing */
        );
    }
}''',
            cli: '''fn production(key: &str) { ::std::env::var(key); }
#[test] fn smoke() { std::env::var("MINIFIELD_REQUIRE_GPU"); }
fn next() { env::var_os("HOST"); }''',
            integration: '''use std::env::{self as p, var, var_os as read};
fn helper() {
    var(/* key */ "MINIFIELD_REQUIRE_GPU");
    p::var_os(r"MINIFIELD_REQUIRE_GPU",);
    read("MINIFIELD_REQUIRE_GPU");
    p::var::<&str>("MINIFIELD_REQUIRE_GPU");
    env!("CARGO_MANIFEST_DIR");
    std::env::temp_dir();
}''',
            "crates/core/build.rs": 'fn main() { env::var("TARGET"); }',
            "web/examples/probe.rs": 'fn main() { env::var("HOST"); }',
            "crates/core/src/tests.rs": 'fn helper() { env::var("MINIFIELD_REQUIRE_GPU"); }',
            "crates/core/src/test.rs": 'use std::env::*; fn helper() { var_os("MINIFIELD_REQUIRE_GPU"); }',
        })
        check(
            {
                core: '''#[cfg(all(unix, test, not(feature = "disabled")))]
#[allow(dead_code)]
pub(crate) mod arbitrary {
    use std::{env::{self as process, var_os as fetch}};
    fn helper() { process::var(
        /* "MINIFIELD_REQUIRE_GPU" */ "OTHER",
    ); }
    mod nested { use super::*; fn read() { fetch(KEY); } }
}
#[cfg(not(test))]
fn live() { ::std::env::var("MINIFIELD_REQUIRE_GPU"); }
fn next() { env::remove_var("KEY"); }''',
                cli: '''use std::env::var as get;
fn production(key: &str) { get(key); }
#[test]
#[ignore = "{"]
fn invalid() { get("OTHER"); }
fn next() { get("LIVE"); }''',
                "web/examples/probe.rs": '''fn main() { env::var("HOST"); }
#[cfg(test)] fn helper() { ::std::env::var_os("DATA"); }''',
            },
            (core, 5, test_env), (core, 8, test_env),
            (core, 11, core_env), (core, 12, core_env),
            (cli, 5, test_env), ("web/examples/probe.rs", 2, test_env),
        )
        for name in (
            integration, "tests/support/io.rs", "web/src/tests.rs",
            "crates/infer-cli/src/test.rs", "crates/core/tests/probe.rs",
        ):
            check(
                {name: 'use std::env as e;\nfn hidden() { e::var("OTHER"); }'},
                (name, 2, test_env),
            )
        check(
            {
                core: "#[cfg(test)] mod hidden;\n#[cfg(test)] mod tools;",
                "crates/core/src/hidden.rs": 'fn read() { env::var("MINIFIELD_REQUIRE_GPU"); }',
                "crates/core/src/tools/mod.rs": "mod nested;",
                "crates/core/src/tools/nested.rs": 'fn read() { env::var("OTHER"); }',
                "crates/core/src/tools_live.rs": 'fn read() { env::var("OTHER"); }',
                cli: "#[cfg(all(test, unix))] mod helpers;",
                "crates/infer-cli/src/helpers.rs": 'fn read() { env::var_os("OTHER"); }',
            },
            ("crates/core/src/tools/nested.rs", 1, test_env),
            ("crates/core/src/tools_live.rs", 1, core_env),
            ("crates/infer-cli/src/helpers.rs", 1, test_env),
        )
        check(
            {
                cli: '''#[cfg(test,)]
#[path = "cases/mod.rs"]
mod checks;
mod helper {
    #[cfg(test)] pub(super) mod validators;
}''',
                "crates/infer-cli/src/cases/mod.rs": "mod inside;",
                "crates/infer-cli/src/cases/inside.rs": 'fn run() { env::var("KEY"); }',
                "crates/infer-cli/src/helper/validators.rs":
                    'fn run() { env::var("KEY"); }',
                core: '''#[cfg(any(test, feature = "live"))]
fn shared() { env::var("MINIFIELD_REQUIRE_GPU"); }
#[cfg(test)] fn probe() -> [u8; 1] { env::var("OTHER"); [0] }
fn live() { std::env::vars_os(); }''',
            },
            ("crates/infer-cli/src/cases/inside.rs", 1, test_env),
            ("crates/infer-cli/src/helper/validators.rs", 1, test_env),
            (core, 2, core_env), (core, 3, test_env), (core, 4, core_env),
        )
        probe = "crates/core/tests/cases.rs"
        check(
            {
                probe: '''mod helper; mod unrelated;
use helper::read as fetch;
#[test] fn probe() {
    helper::read("PRIVATE_WEIGHTS");
    helper::read("MINIFIELD_REQUIRE_GPU");
    fetch(key);
    fetch(r#"MINIFIELD_REQUIRE_GPU"#);
    helper::process::var_os("DATA");
    let _ = helper::read::<&str>;
    unrelated::read("file");
}''',
                "crates/core/tests/helper.rs":
                    "pub use std::env::{self as process, var as read};",
                "crates/core/tests/unrelated.rs": "pub fn read(_: &str) {}",
                "crates/other/tests/cases.rs":
                    'mod helper; #[test] fn probe() { helper::read("file"); }',
                "crates/other/tests/helper.rs": "pub fn read(_: &str) {}",
            },
            (probe, 4, test_env), (probe, 6, test_env),
            (probe, 8, test_env), (probe, 9, test_env),
        )
        check(
            {
                core: "#[cfg(test)] mod suite;",
                "crates/core/src/suite/mod.rs": "mod helper; mod cases;",
                "crates/core/src/suite/helper.rs":
                    "pub(super) use std::env::var_os as read;",
                "crates/core/src/suite/cases.rs": '''use super::helper::read;
fn probe() {
    read("MINIFIELD_REQUIRE_GPU");
    read("PRIVATE_WEIGHTS");
    std::fs::read("file");
}''',
            },
            ("crates/core/src/suite/cases.rs", 4, test_env),
        )
        check(
            {
                probe: '''mod common;
use common::*;
fn probe() {
    fetch("PRIVATE_WEIGHTS");
    fetch("MINIFIELD_REQUIRE_GPU");
}''',
                integration: "mod helper; pub use helper::read as fetch;",
                "crates/core/tests/common/helper.rs": "pub use std::env::var as read;",
            },
            (probe, 4, test_env),
        )
        child = "crates/core/tests/common/checks.rs"
        check(
            {
                integration: "pub use std::env::var as read; mod checks;",
                child: '''use super::read;
fn probe() {
    read("PRIVATE_WEIGHTS");
    read("MINIFIELD_REQUIRE_GPU");
    super::read("PRIVATE_WEIGHTS");
    self::read("MINIFIELD_REQUIRE_GPU");
    crate::common::read("PRIVATE_WEIGHTS");
}''',
            },
            (child, 3, test_env), (child, 5, test_env), (child, 7, test_env),
        )
        grandchild = "crates/core/tests/common/checks/nested.rs"
        check(
            {
                integration: '''use std::env::{var as read, var_os as lookup};
mod checks;
fn local() { use std::env::var as open; open("MINIFIELD_REQUIRE_GPU"); }''',
                child: '''use super::read;
mod nested;
fn probe() {
    read("PRIVATE_WEIGHTS");
    read("MINIFIELD_REQUIRE_GPU");
    super::lookup("PRIVATE_WEIGHTS");
    crate::common::lookup("MINIFIELD_REQUIRE_GPU");
    std::fs::read("file");
}''',
                grandchild: '''use super::*;
use super::super::lookup as fetch;
fn probe() {
    read("PRIVATE_WEIGHTS");
    read("MINIFIELD_REQUIRE_GPU");
    fetch("PRIVATE_WEIGHTS");
    fetch(r#"MINIFIELD_REQUIRE_GPU"#);
    crate::common::lookup("PRIVATE_WEIGHTS");
}
mod inner {
    use super::super::super::*;
    fn probe() {
        lookup("MINIFIELD_REQUIRE_GPU");
        lookup("PRIVATE_WEIGHTS");
    }
}''',
                probe: '''mod common;
use common::*;
fn read(_: &str) {}
fn probe() { read("file"); }''',
            },
            (child, 4, test_env), (child, 6, test_env),
            (grandchild, 4, test_env), (grandchild, 6, test_env),
            (grandchild, 8, test_env), (grandchild, 14, test_env),
        )
        check(
            {
                integration: '''mod parent {
    use std::env::*;
    pub fn open(_: &str) {}
    fn local() { use std::env::var as open; open("MINIFIELD_REQUIRE_GPU"); }
    mod child;
}''',
                "crates/core/tests/common/parent/child.rs": '''use super::*;
fn probe() {
    var_os("MINIFIELD_REQUIRE_GPU");
    var_os("PRIVATE_WEIGHTS");
    open("file");
}''',
            },
            ("crates/core/tests/common/parent/child.rs", 4, test_env),
        )
        unit = "crates/core/src/tests/child.rs"
        check(
            {
                core: "#[cfg(test)] mod tests;",
                "crates/core/src/tests/mod.rs":
                    "pub use std::env::var as read; mod child;",
                unit: '''use crate::tests::read;
fn probe() {
    read("PRIVATE_WEIGHTS");
    read("MINIFIELD_REQUIRE_GPU");
    crate::tests::read("OTHER");
}''',
            },
            (unit, 3, test_env), (unit, 5, test_env),
        )
        nested = "crates/core/src/suite/cases/nested.rs"
        check(
            {
                core: "#[cfg(test)] mod suite;",
                "crates/core/src/suite/mod.rs":
                    "pub use std::env::var_os as read; mod cases;",
                "crates/core/src/suite/cases.rs":
                    "mod nested; pub fn read(_: &str) {}",
                nested: '''use super::super::read as fetch;
use crate::suite::read as key;
fn read(_: &str) {}
fn probe() {
    fetch("PRIVATE_WEIGHTS");
    key("MINIFIELD_REQUIRE_GPU");
    self::fetch("PRIVATE_WEIGHTS");
    super::read("file");
    self::read("file");
    crate::suite::cases::read("file");
}
mod inner {
    use super::super::super::read;
    fn probe() {
        read("MINIFIELD_REQUIRE_GPU");
        read("PRIVATE_WEIGHTS");
        super::super::read("file");
    }
}''',
            },
            (nested, 5, test_env), (nested, 7, test_env), (nested, 16, test_env),
        )
        for call in (
            'var("MINIFIELD_REQUIRE_GPU_EXTRA")', 'var("minifield_require_gpu")',
            'var_os(r#"MINIFIELD_REQUIRE_GPU "#)', r'var("MINIFIELD_REQUIRE_GPU\"")',
            'var(concat!("MINIFIELD_", "REQUIRE_GPU"))', "var(key)", "var_os(KEY)",
            'var("MINIFIELD_REQUIRE_GPU", other)', 'var("MINIFIELD_REQUIRE_GPU".trim())',
            'var(/* "MINIFIELD_REQUIRE_GPU" */ external())', 'vars()', 'vars_os()',
            'std::env::set_var("NAME", "value")', '::std::env::remove_var("KEY")',
            'let get = var_os', 'let get = std::env::var::<&str>',
            '(std::env::var)("OTHER")', 'callback(var)',
        ):
            check(
                {integration: f"use ::std::env::*;\nfn helper() {{ {call}; }}"},
                (integration, 2, test_env),
            )
    print("repository checker self-test passed")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--self-test", action="store_true")
    arguments = parser.parse_args()
    if arguments.self_test:
        self_test()
        return 0
    root = arguments.repo_root.resolve(strict=True)
    try:
        files = repository_files(root)
        errors = audit(root, files)
    except (OSError, subprocess.CalledProcessError) as error:
        print(f"repository check couldn't run: {error}", file=sys.stderr)
        return 2
    if errors:
        print("\n".join(errors), file=sys.stderr)
        print(f"repository check failed: {len(errors)} violation(s)", file=sys.stderr)
        return 1
    print(f"repository check passed ({len(files)} non-ignored files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
