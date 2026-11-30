"""Build the Rust WebAssembly crate and assemble a static GitHub Pages bundle in dist/op-core-wasm-pages/."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CRATE_DIR = ROOT / "crates" / "op-core-wasm"
OUT_DIR = ROOT / "dist" / "op-core-wasm-pages"
PKG_DIR = OUT_DIR / "pkg"

# Make local src/ importable so we extract the exact latest WebGL1 UI template from ui_server.py
sys.path.insert(0, str(ROOT / "src"))
from op_core.ui_server import _HTML_PAGE  # noqa: E402


_WASM_API_REPLACEMENT = """let wasmKernel = null;
const _activeBlobUrls = [];

async function initWasmKernel() {
  if (wasmKernel) return wasmKernel;
  const mod = await import('./pkg/op_core_wasm.js');
  await mod.default();
  wasmKernel = new mod.OpCoreWasm();
  return wasmKernel;
}

async function apiJson(url, payload) {
  const kernel = await initWasmKernel();
  if (url.startsWith('/api/sample')) {
    const q = new URLSearchParams(url.split('?')[1] || '');
    const dev = q.get('device') || 'tt';
    return JSON.parse(kernel.load_sample(dev));
  }
  if (url === '/api/rectify') {
    return JSON.parse(kernel.rectify(JSON.stringify(payload.recipe)));
  }
  if (url === '/api/diff') {
    return JSON.parse(kernel.diff_recipe(JSON.stringify(payload.recipe)));
  }
  if (url === '/api/build') {
    return JSON.parse(kernel.build(JSON.stringify(payload.recipe), payload.target || 'orcaslicer'));
  }
  throw new Error('Unsupported WASM route: ' + url);
}

async function loadSample(device) {
  const data = await apiJson('/api/sample?device=' + encodeURIComponent(device));
  hydrateSession(data);
}

async function uploadSTL(file) {
  if (!file) return;
  const kernel = await initWasmKernel();
  const bytes = new Uint8Array(await file.arrayBuffer());
  const data = JSON.parse(kernel.upload_stl(bytes));
  hydrateSession(data);
}"""

_ORIG_API_BLOCK = """async function apiJson(url, payload) {
  const res = await fetch(url, {
    method: payload ? 'POST' : 'GET',
    headers: payload ? { 'Content-Type': 'application/json' } : {},
    body: payload ? JSON.stringify(payload) : undefined
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || 'Request failed');
  return data;
}

async function loadSample(device) {
  const data = await apiJson('/api/sample?device=' + encodeURIComponent(device));
  hydrateSession(data);
}

async function uploadSTL(file) {
  if (!file) return;
  const buf = await file.arrayBuffer();
  const bytes = new Uint8Array(buf);
  let bin = '';
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  const data = await apiJson('/api/upload', { filename: file.name, stl_base64: btoa(bin) });
  hydrateSession(data);
}"""

_ORIG_RENDER_DOWNLOADS = """function renderDownloads() {
  const el = document.getElementById('downloadList');
  if (!state.downloads) {
    el.textContent = 'Run Step 4 ("Compile Shell, .3MF & Carver") first.';
    return;
  }
  el.innerHTML = Object.entries(state.downloads).map(([label, url]) =>
    `<a class="dl-link" href="${url}" download>${label}</a>`
  ).join('');
}"""

_WASM_RENDER_DOWNLOADS = """function renderDownloads() {
  const el = document.getElementById('downloadList');
  while (_activeBlobUrls.length) URL.revokeObjectURL(_activeBlobUrls.pop());
  if (!state.downloads || !wasmKernel) {
    el.textContent = 'Run Step 4 ("Compile Shell, .3MF & Carver") first.';
    return;
  }
  el.innerHTML = Object.entries(state.downloads).map(([label, fname]) => {
    const bytes = wasmKernel.get_artifact_bytes(fname);
    if (!bytes) return '';
    const url = URL.createObjectURL(new Blob([bytes], { type: 'application/octet-stream' }));
    _activeBlobUrls.push(url);
    return `<a class="dl-link" href="${url}" download="${fname}">${label}</a>`;
  }).join('');
}"""


def build_static_html() -> str:
    html = _HTML_PAGE
    if _ORIG_API_BLOCK not in html:
        raise RuntimeError("Could not locate apiJson/uploadSTL block in ui_server._HTML_PAGE")
    if _ORIG_RENDER_DOWNLOADS not in html:
        raise RuntimeError("Could not locate renderDownloads block in ui_server._HTML_PAGE")

    html = html.replace(
        "Zero-dependency local browser UI · .oprecipe.json v0.1",
        "100% Client-Side Rust + WebAssembly + WebGL1 · .oprecipe.json v0.1",
    )
    html = html.replace(_ORIG_API_BLOCK, _WASM_API_REPLACEMENT)
    html = html.replace(_ORIG_RENDER_DOWNLOADS, _WASM_RENDER_DOWNLOADS)
    html = html.replace(
        "initGL();\nloadSample('tt');",
        "initGL();\ninitWasmKernel().then(() => loadSample('tt')).catch(err => {\n"
        "  const qaEl = document.getElementById('qaSummary');\n"
        "  if (qaEl) qaEl.textContent = 'WASM init error: ' + err;\n"
        "});",
    )
    return html


def resolve_target_dir(offline: bool) -> Path:
    cmd = [
        "cargo",
        "metadata",
        "--format-version",
        "1",
        "--no-deps",
        "--manifest-path",
        str(CRATE_DIR / "Cargo.toml"),
    ]
    if offline:
        cmd.append("--offline")
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    meta = json.loads(res.stdout)
    return Path(meta["target_directory"])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the op-core-wasm WebAssembly crate and assemble dist/op-core-wasm-pages/."
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Pass --offline to cargo commands (uses only locally cached crates).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    wasm_bindgen = shutil.which("wasm-bindgen")
    if not wasm_bindgen:
        raise SystemExit("wasm-bindgen CLI not found on PATH")

    target_dir = resolve_target_dir(offline=args.offline)

    build_cmd = [
        "cargo",
        "build",
        "--manifest-path",
        str(CRATE_DIR / "Cargo.toml"),
        "--release",
        "--target",
        "wasm32-unknown-unknown",
    ]
    if args.offline:
        build_cmd.append("--offline")

    subprocess.run(build_cmd, check=True)

    wasm_artifact = (
        target_dir / "wasm32-unknown-unknown" / "release" / "op_core_wasm.wasm"
    )
    if not wasm_artifact.exists():
        raise SystemExit(f"Expected compiled WASM artifact at {wasm_artifact}")

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    PKG_DIR.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        [
            wasm_bindgen,
            "--target",
            "web",
            "--out-dir",
            str(PKG_DIR),
            str(wasm_artifact),
        ],
        check=True,
    )

    (PKG_DIR / "package.json").write_text(
        '{\n'
        '  "name": "op-core-wasm",\n'
        '  "version": "0.1.0",\n'
        '  "type": "module",\n'
        '  "module": "op_core_wasm.js",\n'
        '  "types": "op_core_wasm.d.ts",\n'
        '  "sideEffects": false\n'
        '}\n',
        encoding="utf-8",
    )
    (OUT_DIR / "index.html").write_text(build_static_html(), encoding="utf-8")
    (OUT_DIR / ".nojekyll").write_text("", encoding="utf-8")
    (OUT_DIR / "README.md").write_text(
        "# op-core Rust + WebAssembly + WebGL1 Static Bundle\n\n"
        "Copy this entire directory into your GitHub Pages repository (e.g., `op-core/` or repo root).\n\n"
        "## Contents\n"
        "- `index.html` — Standalone WebGL1 clinical workstation UI (zero CDN dependencies).\n"
        "- `pkg/op_core_wasm.js` — ES module loader generated by `wasm-bindgen --target web`.\n"
        "- `pkg/op_core_wasm_bg.wasm` — Compiled Rust O&P CAD/CAM kernel.\n"
        "- `pkg/op_core_wasm.d.ts` — TypeScript bindings if integrating directly into an existing Rust/WebGL page.\n"
        "- `.nojekyll` — Prevents GitHub Pages Jekyll processing.\n\n"
        "## Local Preview\n"
        "```bash\n"
        "python3 -m http.server 8080 -d dist/op-core-wasm-pages\n"
        "# Open http://127.0.0.1:8080/\n"
        "```\n",
        encoding="utf-8",
    )

    wasm_size_kb = (PKG_DIR / "op_core_wasm_bg.wasm").stat().st_size / 1024.0
    print(f"Built static GitHub Pages WASM bundle at: {OUT_DIR}")
    print(f"  WASM binary size: {wasm_size_kb:.1f} KiB")
    for p in sorted(OUT_DIR.rglob("*")):
        if p.is_file():
            print(f"  - {p.relative_to(OUT_DIR)} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
