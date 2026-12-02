"""Generate and drift-check OpenAPI 3.1 specs and Markdown API references from Rust (`utoipa`).

Usage:
    python3 scripts/generate_api_docs.py          # Regenerate docs/api/*
    python3 scripts/generate_api_docs.py --check  # Fail non-zero if any file in docs/api/ is stale
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
API_DIR = ROOT / "docs" / "api"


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
        "[Auto-Generated API Index](./README.md) | **Rust OpenAPI Reference (`utoipa`)**",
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


def _render_index_readme() -> str:
    return """[Home (README)](../../README.md) | **Auto-Generated API Index** | [Rust OpenAPI Reference](./rust_openapi_reference.md)

---

# Auto-Generated API Reference (`docs/api/`)

This directory contains machine-readable **OpenAPI 3.1.0** specifications and a synchronized Markdown
reference generated directly from the Rust crates via `utoipa`.

## Files in This Directory

| File | Generator | Scope |
| :--- | :--- | :--- |
| [`op_core_wasm.openapi.json`](./op_core_wasm.openapi.json) | `utoipa` (`op-core-wasm --features openapi`) | `OpCoreWasm` Stage 1 routes & payloads (`/api/health`, `/api/sample`, `/api/upload`, `/api/rectify`, `/api/diff`, `/api/build`, `/api/download/...`) |
| [`op_ui_schemas.openapi.json`](./op_ui_schemas.openapi.json) | `utoipa` (`op-ui --features openapi`) | `.opproj` manifests/snapshots, `ClinicalParams`, `LinerSocketInterface`, `FffDfmConfig`, `DfmReport`, `PrintProfileMetadata`, `LintReport`, `CarverCamResult` |
| [`op_rve.openapi.json`](./op_rve.openapi.json) | `utoipa` (`op-rve --no-default-features --features openapi`) | Pre-baked orthotropic TPU RVE table schemas (`RveTpuTable`, `RveCurve`, `OrthotropicCellProps`, `RveTopology`, `TpuFilament`) |
| [`rust_openapi_reference.md`](./rust_openapi_reference.md) | `scripts/generate_api_docs.py` | Rendered Markdown reference of all Rust `utoipa` specs |

## Architecture Note (`utoipa` Feature Gate)

Public-facing crates (`op-core`, `op-rectify`, `op-mfg`, `op-rve`, `op-core-wasm`, `op-ui`) derive
`utoipa::ToSchema` and `utoipa::OpenApi` behind an opt-in `openapi` Cargo feature (`default` off),
keeping default native builds and `< 1.2 MB` / `< 2.5 MiB` WASM bundle budgets completely unaffected.
Internal solver crates (`op-fem-core`, `op-macro-fea`, `op-lattice`) and the headless CLI (`op-cli`)
are documented via crate `README.md`, `docs/`, and rustdoc.

## Regenerating & Drift Checking

```bash
# Regenerate all OpenAPI JSON and Markdown references
python3 scripts/generate_api_docs.py

# Verify docs/api/ matches current Rust source (CI-safe)
python3 scripts/generate_api_docs.py --check
```
"""


def build_all_outputs() -> dict[Path, str]:
    wasm_json = _run_cargo_openapi("op-core-wasm", ["--features", "openapi"])
    ui_json = _run_cargo_openapi("op-ui", ["--features", "openapi"])
    rve_json = _run_cargo_openapi("op-rve", ["--no-default-features", "--features", "openapi"])

    wasm_spec = json.loads(wasm_json)
    ui_spec = json.loads(ui_json)
    rve_spec = json.loads(rve_json)

    return {
        API_DIR / "op_core_wasm.openapi.json": wasm_json,
        API_DIR / "op_ui_schemas.openapi.json": ui_json,
        API_DIR / "op_rve.openapi.json": rve_json,
        API_DIR / "rust_openapi_reference.md": _render_rust_markdown(wasm_spec, ui_spec, rve_spec),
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
        print(f"Wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
