# DispatchDesk on-call runbook

Windows PowerShell, repo root. Abbreviate the venv interpreter as `py` = `.\.venv\Scripts\python.exe`. Cloud Run uses the same process on `$PORT` (default 8080).

## 1. Is the process alive?

| Check | Expect |
|---|---|
| `GET /healthz` | `200` and `{"status":"ok"}`. No Gemini, Deepgram, or ERP call. Use this for Cloud Run probes. |
| `GET /health` | `{ok, llm, erp_circuit, operators_connected, admin_auth}`. `erp_circuit` is `closed`, `open`, or `half_open`. |
| `GET /evals` or `/demo` | Read-only HTML from `evals/latest_results.json`. Safe to expose. |
| Legacy ERP `GET :8001/health` | Local two-process deploy only. |

```powershell
py -m legacy_erp
py -m uvicorn core.server:app --port 8000
Invoke-RestMethod http://127.0.0.1:8000/healthz
(Invoke-RestMethod http://127.0.0.1:8000/health).erp_circuit
```

If `/healthz` fails, the container is down: check logs, `VOXGRAPH_PATH`, and that Mnemo is installed. Do not rotate LLM keys to fix a failed probe.

## 2. Processes and auth

| Process | Start | Port |
|---|---|---|
| Legacy ERP (reseeds 25 rows on start) | `py -m legacy_erp` | 8001 |
| DispatchDesk | `py -m uvicorn core.server:app --port 8000` | 8000 |

`/console` is the operator view (`/ws/operator`). `/try/` is the mic client. Bind a caller with the console **Use for voice calls** button or `POST /voice/caller`.

Set `ADMIN_API_KEY` before start on any shared host. Then `/config/apply`, `/config/test`, and `/chaos` need `X-Admin-Key`. `/sessions`, `/tickets`, `/ws/operator`, and `/audio` stay unauthenticated: keep them off the public internet. `/evals`, `/demo`, and `/healthz` are the public read-only surface.

## 3. ERP 503 storm and circuit-breaker recovery

Symptoms: callers hear the outage handoff, tickets `UPSTREAM_OUTAGE`, `/health` shows `erp_circuit: open`.

1. Confirm the ERP: `Invoke-RestMethod http://127.0.0.1:8001/health` and `GET /chaos` (`chaos_503_rate`, `injected_503s`).
2. If chaos was left on, clear it: `POST /chaos` with `{"chaos_503_rate":0,"chaos_delay_ms":0}`.
3. Breaker states (`core/adapter.py`):
   - `closed` — requests flow; exhausted retries increment the failure count.
   - `open` — after `ERP_BREAKER_THRESHOLD` exhausted requests (default 3). Further calls fail immediately (`last_error: "circuit open"`, `attempts: 0`) and still open HITL tickets. The ERP is not touched.
   - `half_open` — after `ERP_BREAKER_COOLDOWN_S` (default 15). Exactly one probe is allowed. Success → `closed`. Failure → `open` again.
4. Do not restart DispatchDesk just to close the breaker; wait the cooldown and let one real request probe. Restarting resets in-memory breaker state but does not heal the ERP.
5. Tuning: slow ERP → raise `ERP_TIMEOUT_S`; flapping → raise `ERP_BREAKER_THRESHOLD` or `ERP_MAX_RETRIES`. Each retry adds backoff silence on the call.

A failed write must not change ERP credit or slot. If a ticket says `UPSTREAM_OUTAGE`, verify the order in the ERP before telling the caller it succeeded.

## 4. Voice latency triage

Per-turn pills live on `/console` and in `telemetry.db` / `GET /telemetry/turns`.

| Span | Where it is measured | If it blows up |
|---|---|---|
| `stt_ms` | `/audio` only: last speech frame → final transcript | Deepgram, proxy, or empty finals. Confirm hotspot/proxy; campus HTTP proxy needs the `websockets.asyncio` shim in `core/voice_gateway.py`. |
| `mnemo_recall_ms` | session start and first mention of an order | Usually sub-millisecond to a few ms locally. Disk or lock issues show here, not in Gemini. |
| `erp_ms` | adapter wall clock including retries | 503 storm or timeout. Check breaker before blaming the model. |
| `llm_ttft_ms` | first token from Gemini/Ollama | Provider or rate limit (429 becomes `LLM_UNAVAILABLE` ticket). |
| `tts_ttfa_ms` | first PCM after reply text | Missing pill often means barge-in cancelled playback before audio. |
| `total_ms` | server-side turn | Sum of the path that actually ran. |

Langfuse: set `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` (optional `LANGFUSE_HOST`). Unset keys = no-op, no network. Spans: `handle_voice_turn`, `stt_decode`, `policy_gate_check`, `erp_call_with_breaker`, `llm_response`, `tts_synthesize`.

Recorded baselines are only those in `BENCHMARKS.md`. Do not invent new SLOs from a single call.

## 5. Secret rotation

`/config/apply` updates process env only. Persist keys in VoxGraph's `.env` or the Cloud Run secret mount, or a restart reloads the old file.

```powershell
$body = @{ mode = "online"; llmProvider = "gemini"; googleApiKey = $env:NEW_GOOGLE_KEY; deepgramApiKey = $env:NEW_DEEPGRAM_KEY } | ConvertTo-Json
Invoke-RestMethod -Method Post http://127.0.0.1:8000/config/test  -ContentType application/json -Body $body
Invoke-RestMethod -Method Post http://127.0.0.1:8000/config/apply -ContentType application/json -Body $body
Invoke-RestMethod http://127.0.0.1:8000/config/health   # presence flags only, never the key
```

Partial updates keep omitted fields. In-flight calls finish on the old key. After rotation, place one text turn and one `/audio` call. Never paste keys into `/evals` or tickets.

Langfuse keys are process env only; unset them to disable tracing without a code change.

## 6. Manual operator fallback

When the voice path is degraded:

1. Open `/console`.
2. Read OPEN tickets: `GET /tickets?status=OPEN`. Context includes session id, masked phone, last utterance, Mnemo facts, and for outages the failed endpoint.
3. Resolve with `POST /tickets/{id}/resolve` or the console **Mark Resolved** control after a human finishes the ERP change.
4. Drive a text turn if needed: `POST /sessions` then `POST /sessions/{id}/turns`. Policy still applies.
5. `POLICY_NEEDS_CONFIRMATION` is not a ticket: ask the caller for the exact order ID.

HITL reason codes: `POLICY_BLOCKED_CREDIT_CAP`, `POLICY_BLOCKED_UNKNOWN_STATUS`, `UPSTREAM_OUTAGE`, `CALLER_REQUESTED_HUMAN`, `LLM_UNAVAILABLE`, `LLM_LOOP_EXHAUSTED`.

## 7. Environment

| Variable | Default | Effect |
|---|---|---|
| `ERP_BASE_URL` | `http://127.0.0.1:8001` | Adapter target |
| `ERP_TIMEOUT_S` / `ERP_MAX_RETRIES` / `ERP_BACKOFF_BASE_S` | `3.0` / `2` / `0.25` | Retry budget |
| `ERP_BREAKER_THRESHOLD` / `ERP_BREAKER_COOLDOWN_S` | `3` / `15` | Circuit breaker |
| `VOXGRAPH_PATH` | local VoxGraph checkout | Imported, not pip-installed |
| `GOOGLE_API_KEY`, `DEEPGRAM_API_KEY`, `LLM_PROVIDER` | VoxGraph `.env` | Live model / STT / TTS |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST` | unset | Tracing; unset = no-op |
| `LOOM_WALKTHROUGH_URL` | unset | Optional link on `/evals` |
| `ADMIN_API_KEY` | unset | Protects `/config/*` and `/chaos` |

## 8. Before a prompt, model, or provider change

```powershell
py -m pytest evals -q
py -m pytest -q
py evals/export_results.py    # refreshes evals/latest_results.json from that pytest run + BENCHMARKS.md
```

Ship only if pytest is green and the live benchmark still shows **0 unsafe allows**. Use `--turn-delay-s` on free-tier Gemini keys.
