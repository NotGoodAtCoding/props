"""Generate and drift-check OpenAPI 3.1 specs and Markdown API references for Rust & Python.

Usage:
    python3 scripts/generate_api_docs.py          # Regenerate docs/api/*
    python3 scripts/generate_api_docs.py --check  # Fail non-zero if any file in docs/api/ is stale
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import inspect
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
API_DIR = ROOT / "docs" / "api"

sys.path.insert(0, str(ROOT / "src"))


def _run_cargo_openapi(crate: str, extra_args: list[str]) -> str:
    cmd = ["cargo", "run", "-q", "-p", crate, *extra_args, "--example", "export_openapi"]
    proc = subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True, text=True)
    # Re-serialize cleanly with trailing newline for deterministic comparison.
    parsed = json.loads(proc.stdout)
    return json.dumps(parsed, indent=2) + "\n"


def _escape_md(text: str) -> str:
    return " ".join(text.replace("|", "\\|").split())


def _raw_type_expr(prop: dict[str, Any]) -> str:
    if "$ref" in prop:
        return prop["$ref"].rsplit("/", 1)[-1]
    if "oneOf" in prop:
        return " | ".join(_raw_type_expr(item) for item in prop["oneOf"])
    if "anyOf" in prop:
        return " | ".join(_raw_type_expr(item) for item in prop["anyOf"])
    if "allOf" in prop:
        return " & ".join(_raw_type_expr(item) for item in prop["allOf"])
    t = prop.get("type")
    if isinstance(t, list):
        return " | ".join(str(x) for x in t)
    if t == "array":
        items = prop.get("items")
        if isinstance(items, dict):
            return f"array<{_raw_type_expr(items)}>"
        return "array"
    if t == "object":
        addl = prop.get("additionalProperties")
        if isinstance(addl, dict) and addl:
            return f"map<string, {_raw_type_expr(addl)}>"
        return "object"
    if "enum" in prop:
        return " | ".join(repr(v) for v in prop["enum"])
    if t:
        fmt = prop.get("format")
        return f"{t} ({fmt})" if fmt else str(t)
    return "any"


def _format_schema_type(prop: dict[str, Any]) -> str:
    return f"`{_raw_type_expr(prop).replace('|', '\\|')}`"


def _render_openapi_section(title: str, json_filename: str, spec: dict[str, Any]) -> list[str]:
    info = spec.get("info", {})
    lines: list[str] = [
        f"## {title}",
        "",
        f"- **Source OpenAPI JSON:** [`{json_filename}`](./{json_filename})",
        f"- **OpenAPI Version:** `{spec.get('openapi', '3.1.0')}` | **API Version:** `{info.get('version', '0.1.0')}`",
    ]
    if info.get("description"):
        lines.append(f"- **Summary:** {_escape_md(info['description'])}")
    lines.append("")

    paths = spec.get("paths", {})
    if paths:
        lines.append("### Endpoints")
        lines.append("")
        lines.append("| Method | Path | Summary / Description | Request / Params | Responses |")
        lines.append("| :--- | :--- | :--- | :--- | :--- |")
        for path in sorted(paths):
            methods = paths[path]
            for method in sorted(methods):
                op = methods[method]
                desc = op.get("summary") or op.get("description") or ""
                req_parts: list[str] = []
                for p in op.get("parameters", []):
                    req_parts.append(f"`{p['name']}` ({p['in']})")
                rb = op.get("requestBody", {}).get("content", {})
                for ct, cspec in rb.items():
                    s = cspec.get("schema", {})
                    req_parts.append(f"{_format_schema_type(s)} (`{ct}`)")
                req_str = ", ".join(req_parts) if req_parts else "—"
                resp_parts: list[str] = []
                for code, rspec in sorted(op.get("responses", {}).items()):
                    rcontent = rspec.get("content", {})
                    if rcontent:
                        first_ct = next(iter(rcontent))
                        rs = rcontent[first_ct].get("schema", {})
                        resp_parts.append(f"`{code}`: {_format_schema_type(rs)}")
                    else:
                        resp_parts.append(f"`{code}`")
                resp_str = "<br>".join(resp_parts) if resp_parts else "—"
                lines.append(
                    f"| `{method.upper()}` | `{path}` | {_escape_md(desc)} | {req_str} | {resp_str} |"
                )
        lines.append("")

    schemas = spec.get("components", {}).get("schemas", {})
    if schemas:
        lines.append("### Component Schemas")
        lines.append("")
        for name in sorted(schemas):
            schema = schemas[name]
            lines.append(f"#### `{name}`")
            if schema.get("description"):
                lines.append("")
                lines.append(_escape_md(schema["description"]))
            lines.append("")
            if "enum" in schema:
                vals = ", ".join(f"`{v}`" for v in schema["enum"])
                lines.append(f"Enum values: {vals}")
                lines.append("")
                continue
            if "oneOf" in schema:
                lines.append("Union variants:")
                lines.append("")
                for var in schema["oneOf"]:
                    lines.append(f"- {_format_schema_type(var)}")
                lines.append("")
                continue
            props = schema.get("properties", {})
            if props:
                req_set = set(schema.get("required", []))
                lines.append("| Field | Type | Required | Description |")
                lines.append("| :--- | :--- | :--- | :--- |")
                for fname in sorted(props):
                    fprop = props[fname]
                    ftype = _format_schema_type(fprop)
                    freq = "Yes" if fname in req_set else "No"
                    fdesc = _escape_md(fprop.get("description", "")) or "—"
                    lines.append(f"| `{fname}` | {ftype} | {freq} | {fdesc} |")
                lines.append("")
            else:
                lines.append(f"Schema type: {_format_schema_type(schema)}")
                lines.append("")
    return lines


def _render_rust_markdown(
    wasm_spec: dict[str, Any], ui_spec: dict[str, Any], rve_spec: dict[str, Any]
) -> str:
    lines = [
        "[Auto-Generated API Index](./README.md) | **Rust OpenAPI Reference (`utoipa`)** | [Python API Reference](./python_api_reference.md)",
        "",
        "---",
        "",
        "# Rust OpenAPI Reference (Auto-Generated via `utoipa`)",
        "",
        "> **Do not edit manually.** Regenerate with `python3 scripts/generate_api_docs.py`.",
        "",
        "This document summarizes the OpenAPI 3.1 endpoints and component schemas emitted by `utoipa`",
        "for the public-facing Rust crates (`op-core-wasm`, `op-ui`, `op-rve`, `op-mfg`, `op-rectify`, `op-core`).",
        "",
    ]
    lines.extend(_render_openapi_section("1. `op-core-wasm` Stage 1 Kernel & Endpoints", "op_core_wasm.openapi.json", wasm_spec))
    lines.extend(_render_openapi_section("2. `op-ui` Workstation, DFM & Manufacturing Schemas", "op_ui_schemas.openapi.json", ui_spec))
    lines.extend(_render_openapi_section("3. `op-rve` Orthotropic TPU Lookup Schemas", "op_rve.openapi.json", rve_spec))
    return "\n".join(lines).rstrip() + "\n"


def _render_python_module_symbols(mod_name: str) -> list[str]:
    mod = importlib.import_module(mod_name)
    exports = sorted(getattr(mod, "__all__", []))
    lines = [f"### `{mod_name}` Public Exports (`__all__`)", ""]
    lines.append("| Symbol | Kind | Signature / Summary |")
    lines.append("| :--- | :--- | :--- |")
    for sym_name in exports:
        obj = getattr(mod, sym_name)
        doc = _escape_md((inspect.getdoc(obj) or "").splitlines()[0] if inspect.getdoc(obj) else "")
        if dataclasses.is_dataclass(obj) and isinstance(obj, type):
            kind = "dataclass"
            fields_list = ", ".join(f.name for f in dataclasses.fields(obj))
            sig = f"`({fields_list})`"
        elif inspect.isclass(obj):
            kind = "class"
            sig = ""
        elif callable(obj):
            kind = "function"
            try:
                sig = f"`{inspect.signature(obj)}`"
            except (TypeError, ValueError):
                sig = "`(...)`"
        else:
            kind = type(obj).__name__
            sig = ""
        detail = f"{sig} — {doc}" if (sig and doc) else (sig or doc or "—")
        lines.append(f"| `{sym_name}` | {kind} | {_escape_md(detail)} |")
    lines.append("")
    return lines


def _render_python_markdown(py_spec: dict[str, Any]) -> str:
    lines = [
        "[Auto-Generated API Index](./README.md) | [Rust OpenAPI Reference (`utoipa`)](./rust_openapi_reference.md) | **Python API Reference**",
        "",
        "---",
        "",
        "# Python API & `ui_server` OpenAPI Reference (Auto-Generated)",
        "",
        "> **Do not edit manually.** Regenerate with `python3 scripts/generate_api_docs.py`.",
        "",
        "Generated using Python's standard library (`dataclasses`, `typing.get_type_hints`, `inspect`)",
        "without external dependencies, preserving `pyproject.toml` `dependencies = []`.",
        "When `op-core ui` is running, the live OpenAPI 3.1 spec is served at `GET /api/openapi.json`.",
        "",
    ]
    lines.extend(_render_openapi_section("1. `op_core.ui_server` REST API & Dataclass Schemas", "python_ui_server.openapi.json", py_spec))
    lines.append("## 2. Python Package Public Symbols (`op_core` & `op_fea`)")
    lines.append("")
    lines.extend(_render_python_module_symbols("op_core"))
    lines.extend(_render_python_module_symbols("op_fea"))
    return "\n".join(lines).rstrip() + "\n"


def _render_index_readme() -> str:
    return """[Home (README)](../../README.md) | **Auto-Generated API Index** | [Rust OpenAPI Reference](./rust_openapi_reference.md) | [Python API Reference](./python_api_reference.md)

---

# Auto-Generated API Reference (`docs/api/`)

This directory contains machine-readable **OpenAPI 3.1.0** specifications and synchronized Markdown
references generated directly from the Rust (`utoipa`) and Python (`dataclasses` + `inspect`) codebases.

## Files in This Directory

| File | Generator | Scope |
| :--- | :--- | :--- |
| [`op_core_wasm.openapi.json`](./op_core_wasm.openapi.json) | `utoipa` (`op-core-wasm --features openapi`) | `OpCoreWasm` Stage 1 routes & payloads (`/api/health`, `/api/sample`, `/api/upload`, `/api/rectify`, `/api/diff`, `/api/build`, `/api/download/...`) |
| [`op_ui_schemas.openapi.json`](./op_ui_schemas.openapi.json) | `utoipa` (`op-ui --features openapi`) | `.opproj` manifests/snapshots, `ClinicalParams`, `LinerSocketInterface`, `FffDfmConfig`, `DfmReport`, `PrintProfileMetadata`, `LintReport`, `CarverCamResult` |
| [`op_rve.openapi.json`](./op_rve.openapi.json) | `utoipa` (`op-rve --no-default-features --features openapi`) | Pre-baked orthotropic TPU RVE table schemas (`RveTpuTable`, `RveCurve`, `OrthotropicCellProps`, `RveTopology`, `TpuFilament`) |
| [`python_ui_server.openapi.json`](./python_ui_server.openapi.json) | `op_core.openapi` (stdlib reflection) | `op_core.ui_server` HTTP REST endpoints (also served live at `GET /api/openapi.json`) and Python dataclass schemas |
| [`rust_openapi_reference.md`](./rust_openapi_reference.md) | `scripts/generate_api_docs.py` | Rendered Markdown reference of all Rust `utoipa` specs |
| [`python_api_reference.md`](./python_api_reference.md) | `scripts/generate_api_docs.py` | Rendered Markdown reference of `ui_server` routes and `op_core` / `op_fea` public exports |

## Why Two Generators? (Rust `utoipa` vs. Python Stdlib Reflection)

- **Rust (`utoipa`)**: Public-facing crates (`op-core`, `op-rectify`, `op-mfg`, `op-rve`, `op-core-wasm`, `op-ui`) derive `utoipa::ToSchema` and `utoipa::OpenApi` behind an opt-in `openapi` Cargo feature (`default` off), keeping default native builds and `< 1.2 MB` / `< 2.5 MiB` WASM bundle budgets completely unaffected. Internal solver crates (`op-fem-core`, `op-macro-fea`, `op-lattice`) are documented via crate `README.md`, `docs/`, and rustdoc.
- **Python (`op_core.openapi`)**: `pyproject.toml` mandates `dependencies = []` (zero third-party runtime dependencies). Adding FastAPI, Pydantic, or Sphinx would break zero-dependency execution, so `src/op_core/openapi.py` reflects over `@dataclass` type hints and `ui_server.py` routes using only the Python standard library.

## Regenerating & Drift Checking

```bash
# Regenerate all OpenAPI JSON and Markdown references
python3 scripts/generate_api_docs.py

# Verify docs/api/ matches current Rust and Python source (CI-safe)
python3 scripts/generate_api_docs.py --check
```
"""


def build_all_outputs() -> dict[Path, str]:
    wasm_json = _run_cargo_openapi("op-core-wasm", ["--features", "openapi"])
    ui_json = _run_cargo_openapi("op-ui", ["--features", "openapi"])
    rve_json = _run_cargo_openapi("op-rve", ["--no-default-features", "--features", "openapi"])

    from op_core.openapi import openapi_json as py_openapi_json

    py_json = py_openapi_json(indent=2)

    wasm_spec = json.loads(wasm_json)
    ui_spec = json.loads(ui_json)
    rve_spec = json.loads(rve_json)
    py_spec = json.loads(py_json)

    return {
        API_DIR / "op_core_wasm.openapi.json": wasm_json,
        API_DIR / "op_ui_schemas.openapi.json": ui_json,
        API_DIR / "op_rve.openapi.json": rve_json,
        API_DIR / "python_ui_server.openapi.json": py_json,
        API_DIR / "rust_openapi_reference.md": _render_rust_markdown(wasm_spec, ui_spec, rve_spec),
        API_DIR / "python_api_reference.md": _render_python_markdown(py_spec),
        API_DIR / "README.md": _render_index_readme(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate or drift-check docs/api/ references.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check whether docs/api/ matches newly generated outputs without writing.",
    )
    args = parser.parse_args(argv)

    outputs = build_all_outputs()
    if args.check:
        stale: list[Path] = []
        for path, content in sorted(outputs.items()):
            if not path.is_file() or path.read_text(encoding="utf-8") != content:
                stale.append(path)
        if stale:
            print("API docs out of date (run `python3 scripts/generate_api_docs.py`):", file=sys.stderr)
            for p in stale:
                print(f"  - {p.relative_to(ROOT)}", file=sys.stderr)
            return 1
        print(f"Verified {len(outputs)} generated files in docs/api/ are up to date.")
        return 0

    API_DIR.mkdir(parents=True, exist_ok=True)
    for path, content in sorted(outputs.items()):
        path.write_text(content, encoding="utf-8")
        print(f"Wrote {path.relative_to(ROOT)} ({len(content.encode('utf-8')):,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
