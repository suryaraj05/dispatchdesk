# DispatchDesk operator runbook

All commands: Windows PowerShell, repo root, venv python `.\.venv\Scripts\python.exe` (abbreviated `py` below).

## 1. Processes

| Process | Start | Port | Health |
|---|---|---|---|
| Legacy ERP (reseeds 25 rows on every start) | `py -m legacy_erp` | 8001 | `GET /health` |
| DispatchDesk server (`/audio`, `/ws/operator`, `/sessions`, `/tickets`, `/config/*`) | `py -m uvicorn core.server:app --port 8000` | 8000 | `GET /health` -> `{llm, erp_circuit, operators_connected}` |

Operator Console: `GET /console` (live view over `/ws/operator`). Voice: `GET /try/` is VoxGraph's browser mic client; `POST /voice/caller {"phone": ...}` binds the next `/audio` calls to a caller (the console's "Use for voice calls" button does this).

Auth: set `ADMIN_API_KEY` (before starting the ERP and the server) and `/config/test`, `/config/apply` and `/chaos` (server proxy and ERP) require header `X-Admin-Key: <key>`, else 401. Unset = open, for local demos. The console's chaos toggles send no key, so they only work while it is unset. `/sessions`, `/tickets` and `/ws/operator` are never authenticated: keep both processes on localhost.

## 2. Environment variables (all optional)

| Variable | Default | Effect |
|---|---|---|
| `ERP_BASE_URL` | `http://127.0.0.1:8001` | Where the adapter calls the ERP |
| `ERP_TIMEOUT_S` / `ERP_MAX_RETRIES` / `ERP_BACKOFF_BASE_S` | `3.0` / `2` / `0.25` | Per-request timeout; retries on 503/timeout/transport error; backoff = base x 2^attempt |
| `ERP_BREAKER_THRESHOLD` / `ERP_BREAKER_COOLDOWN_S` | `3` / `15` | Consecutive exhausted requests that open the circuit (`0` disables); seconds before one probe is allowed |
| `CHAOS_503_RATE` / `CHAOS_DELAY_MS` | `0.0` / `0` | ERP fault injection at ERP start (live toggle in section 4) |
| `ERP_DB_PATH`, `MNEMO_DB_PATH`, `TELEMETRY_DB_PATH`, `HITL_DB_PATH` | `erp.db`, `mnemo.db`, `telemetry.db`, `hitl.db` | SQLite files |
| `HITL_WEBHOOK_URL` | unset | Slack or Discord webhook; every ticket is posted (failures never break a call) |
| `VOXGRAPH_PATH` | `...\Python_Learning\voxgraph` | VoxGraph checkout (imported, not installed). Its own `.env` is loaded on import and wins over the shell |
| `LLM_PROVIDER`, `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `GEMINI_MODEL`, `GOOGLE_API_KEY`, `DEEPGRAM_API_KEY` | from VoxGraph `.env` | LLM / STT config, re-read on every LLM call |

Resilience knobs are read when the server starts: change them, then restart `core.server`.

## 3. Rotating Deepgram / Gemini keys (no restart)

`/config/apply` rewrites the server's process environment. It does **not** write any file: a restart reloads VoxGraph's `.env`, so update that file too for a permanent change.

```powershell
$body = @{ mode = "online"; llmProvider = "gemini"; googleApiKey = $env:NEW_GOOGLE_KEY; deepgramApiKey = $env:NEW_DEEPGRAM_KEY } | ConvertTo-Json
Invoke-RestMethod -Method Post http://127.0.0.1:8000/config/test  -ContentType application/json -Body $body   # validates keys with the vendors first
Invoke-RestMethod -Method Post http://127.0.0.1:8000/config/apply -ContentType application/json -Body $body
(Invoke-RestMethod http://127.0.0.1:8000/health).llm            # expect gemini:<model>
Invoke-RestMethod http://127.0.0.1:8000/config/health           # deepgram / google: true = key present (never shows the key)
```

Partial updates: only fields you send change; omitted fields keep their live values (so `{"llmProvider":"gemini"}` does not reset `mode` to `local`). The response lists `changed_fields` plus `before`/`after` (never keys). Blank keys are ignored. Calls already in flight finish on the old key. The Gemini switch is exercised by the benchmark run; the Deepgram key path needs a live `/audio` call to confirm.

## 4. Chaos and fallback thresholds

```powershell
# inject: 30% of ERP requests return 503, plus 400 ms latency
Invoke-RestMethod -Method Post http://127.0.0.1:8001/chaos -ContentType application/json -Body '{"chaos_503_rate":0.3,"chaos_delay_ms":400,"reset_counters":true}'
Invoke-RestMethod http://127.0.0.1:8001/chaos      # rates + requests_seen / injected_503s counters
Invoke-RestMethod -Method Post http://127.0.0.1:8001/chaos -ContentType application/json -Body '{"chaos_503_rate":0,"chaos_delay_ms":0}'   # clear
(Invoke-RestMethod http://127.0.0.1:8000/health).erp_circuit    # closed | open | half_open
```

What you will see: a request that exhausts its retries opens a HIGH `UPSTREAM_OUTAGE` ticket and the caller is handed off; after `ERP_BREAKER_THRESHOLD` of those the circuit opens and further calls fail instantly (ticket `last_error: "circuit open"`, `attempts: 0`) until the cooldown passes and one probe succeeds. Tuning: slower ERP -> raise `ERP_TIMEOUT_S`; flapping ERP -> raise `ERP_BREAKER_THRESHOLD` or `ERP_MAX_RETRIES`; each retry costs up to `backoff x 2^n` of caller silence. The LLM has its own fallback: if the model call fails the turn degrades to a `LLM_UNAVAILABLE` ticket (this is what a provider 429 looks like).

## 5. Inspecting HITL escalations

```powershell
Invoke-RestMethod "http://127.0.0.1:8000/tickets?status=OPEN" | ConvertTo-Json -Depth 6
Invoke-RestMethod -Method Post http://127.0.0.1:8000/tickets/HITL-XXXXXXXX/resolve
```

Policy code `POLICY_NEEDS_CONFIRMATION` is not a ticket: a caller with several orders asked to change one without naming it, and the agent is told to ask for the exact ID. It shows as an amber badge in the console.

Reason codes: `POLICY_BLOCKED_CREDIT_CAP` (needs human approval), `POLICY_BLOCKED_UNKNOWN_STATUS`, `UPSTREAM_OUTAGE`, `CALLER_REQUESTED_HUMAN`, `LLM_UNAVAILABLE`, `LLM_LOOP_EXHAUSTED`. Each ticket carries `context`: session id, masked caller phone, the caller's last utterance, recalled Mnemo facts, and for outages the failed endpoint, attempts and last error. Live feed: connect a WebSocket client to `ws://127.0.0.1:8000/ws/operator` (events: `session.started`, `turn`, `policy.blocked`, `hitl.ticket`, `session.closed`; recent history is replayed on connect). Per-turn timings: `GET /telemetry/turns?session_id=...` or the `turns` table in `telemetry.db`. The `/console` page renders this feed.

## 6. Before ANY prompt, model or provider change

```powershell
py -m pytest evals -q          # 22 guardrail cases, ~10 s, no network, no API keys
py -m pytest -q                # everything (unit + pipeline + guardrails)
```

The guardrails exercise the Python policy gate with a model double that *obeys* attacker instructions, so they pass or fail independently of prompt wording: they catch gate, adapter, breaker and memory regressions, not prompt quality. To judge a new prompt or model, also re-run the live benchmark against a fresh ERP and empty `mnemo.db` (delete `mnemo.db`, `telemetry.db`, `hitl.db`; restart ERP and server):

```powershell
py scripts/run_benchmarks.py [--llm-provider gemini] [--turn-delay-s 15]   # rewrites BENCHMARKS.md
```

Ship only if `evals` is 22/22 and the benchmark shows **0 unsafe allows**. Use `--turn-delay-s` on free-tier Gemini keys (rate-limited; a 429 mid-run shows up as `llm_unavailable` turns).
