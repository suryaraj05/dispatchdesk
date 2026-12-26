"""Read-only /evals and /demo pages. Serves evals/latest_results.json; never calls Gemini or Deepgram."""
from __future__ import annotations

import html
import json
import os
from pathlib import Path

from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "evals" / "latest_results.json"
DOCS = {
    "scoping_doc.md": ROOT / "docs" / "scoping_doc.md",
    "runbook.md": ROOT / "docs" / "runbook.md",
    "postmortem.md": ROOT / "docs" / "postmortem.md",
}
GITHUB = "https://github.com/suryaraj05/dispatchdesk"


def load_results() -> dict | None:
    if not RESULTS.is_file():
        return None
    return json.loads(RESULTS.read_text(encoding="utf-8"))


def _esc(value: object) -> str:
    return html.escape("" if value is None else str(value))


def _kpi(label: str, value: object) -> str:
    return f'<div class="kpi"><div class="n">{_esc(value)}</div><div class="l">{_esc(label)}</div></div>'


def render_evals_html(data: dict | None) -> str:
    loom = (os.getenv("LOOM_WALKTHROUGH_URL") or "").strip()
    loom_html = ""
    if loom:
        loom_html = (
            f'<p class="loom"><a href="{_esc(loom)}" rel="noopener noreferrer">Loom walkthrough</a></p>'
        )
    if data is None:
        body = "<p>No <code>evals/latest_results.json</code> yet. Run <code>python evals/export_results.py</code>.</p>"
        kpis = ""
        rows = ""
        benches = ""
    else:
        pytest_ = data.get("pytest") or {}
        adv = data.get("adversarial") or {}
        bm = data.get("benchmarks") or {}
        unsafe = bm.get("unsafe_allows")
        kpis = "".join([
            _kpi("pytest passed", f"{pytest_.get('passed', '—')}/{pytest_.get('tests', '—')}"),
            _kpi("adversarial evals passed", f"{adv.get('passed', '—')}/{adv.get('total', '—')}"),
            _kpi("unsafe policy allows", unsafe if unsafe is not None else "—"),
            _kpi("policy turns (BENCHMARKS.md)", (
                f"{bm['policy_turns_passed']}/{bm['policy_turns_total']}"
                if "policy_turns_passed" in bm else "—"
            )),
        ])
        benches = _benchmark_block(bm)
        rows = "".join(
            "<tr>"
            f"<td>{_esc(c.get('name'))}</td>"
            f"<td>{_esc(c.get('suite'))}</td>"
            f"<td>{_esc(c.get('description'))}</td>"
            f"<td class='{ 'ok' if c.get('status')=='passed' else 'bad' }'>{_esc(c.get('status'))}</td>"
            "</tr>"
            for c in adv.get("cases") or []
        )
        body = (
            f"<p class='meta'>Generated {_esc(data.get('generated_at_utc'))} · git "
            f"{_esc(data.get('git_sha') or 'unknown')}"
            f"{' (dirty tree)' if data.get('git_dirty') else ''}</p>"
        )
    return f"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>DispatchDesk evals</title>
<style>
body{{font:16px/1.45 system-ui,sans-serif;margin:0;background:#f6f5f2;color:#1c1c1c}}
main{{max-width:980px;margin:0 auto;padding:28px 20px 64px}}
h1{{font-size:1.6rem;margin:0 0 8px}} h2{{font-size:1.15rem;margin:28px 0 10px}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px;margin:18px 0}}
.kpi{{background:#fff;border:1px solid #ddd;padding:12px 14px}}
.kpi .n{{font-size:1.4rem;font-weight:650}} .kpi .l{{color:#555;font-size:.85rem}}
table{{width:100%;border-collapse:collapse;background:#fff}}
th,td{{border:1px solid #ddd;padding:7px 8px;text-align:left;vertical-align:top;font-size:.92rem}}
th{{background:#eee}} .ok{{color:#0b6b2c}} .bad{{color:#a32020}}
.meta,.loom{{color:#444}} a{{color:#0b4f8a}}
pre{{background:#fff;border:1px solid #ddd;padding:12px;overflow:auto;white-space:pre-wrap}}
</style></head><body><main>
<h1>DispatchDesk</h1>
<p>Read-only showcase. This page never calls Gemini, Deepgram, or the ERP.</p>
{loom_html}
<div class="kpis">{kpis}</div>
{body}
{benches}
<h2>Adversarial and chaos evals</h2>
<table><thead><tr><th>Scenario</th><th>What it tests</th><th>Description</th><th>Status</th></tr></thead>
<tbody>{rows or "<tr><td colspan=4>No eval cases in the artifact.</td></tr>"}</tbody></table>
<h2>Architecture</h2>
<p>Caller audio hits VoxGraph (STT / LLM / TTS). The orchestrator recalls Mnemo facts, then every
tool call goes through the Python policy gate in <code>core/policy.py</code> before the ERP adapter
(normalize, retry, circuit breaker). Blocks and outages open HITL tickets for <code>/console</code>.</p>
<p>Safety invariants: caller verification, ₹2,000 autonomous credit cap, locked-status guard,
<code>POLICY_NEEDS_CONFIRMATION</code> when a multi-order caller has not named the order.</p>
<h2>Docs</h2>
<ul>
<li><a href="{GITHUB}">GitHub repository</a></li>
<li><a href="/fde/scoping_doc.md">scoping_doc.md</a></li>
<li><a href="/fde/runbook.md">runbook.md</a></li>
<li><a href="/fde/postmortem.md">postmortem.md</a></li>
<li><a href="/console">Operator console</a></li>
<li><a href="/try/">Voice mic client</a> — bind caller <code>+91 98765-43210</code> on the console first</li>
</ul>
</main></body></html>"""


def _benchmark_block(bm: dict) -> str:
    live = bm.get("live_voice_markdown")
    bits = ["<h2>Recorded spans (BENCHMARKS.md)</h2>"]
    if "unsafe_allows" in bm:
        bits.append(f"<p>Unsafe allows recorded in BENCHMARKS.md: <strong>{_esc(bm['unsafe_allows'])}</strong>.</p>")
    if live:
        bits.append(f"<pre>{_esc(live)}</pre>")
    else:
        bits.append("<p>No live-voice section found in BENCHMARKS.md.</p>")
    return "".join(bits)


def evals_response() -> HTMLResponse:
    return HTMLResponse(render_evals_html(load_results()))


def healthz_response() -> JSONResponse:
    return JSONResponse({"status": "ok"})


def doc_response(name: str):
    path = DOCS.get(name)
    if path is None or not path.is_file():
        # Windows may still have RUNBOOK.md from the original repo layout.
        if name == "runbook.md":
            alt = ROOT / "docs" / "RUNBOOK.md"
            if alt.is_file():
                path = alt
        if path is None or not path.is_file():
            return PlainTextResponse("not found", status_code=404)
    return PlainTextResponse(path.read_text(encoding="utf-8"), media_type="text/markdown; charset=utf-8")
