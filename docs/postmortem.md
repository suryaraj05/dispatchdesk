# DispatchDesk postmortem

Two failure modes that showed up on this codebase and are now covered by code plus tests. No production customer incident ticket is claimed here; these are the failures we reproduced and closed.

## 1. Campus / corporate proxy dropped Deepgram WebSocket sessions

**What happened.** On a network that required `HTTP_PROXY` / `HTTPS_PROXY`, REST calls to vendors could succeed while live `/audio` failed. The Deepgram SDK opened its STT socket with `websockets.legacy`, which ignores the proxy environment. The socket timed out; the caller heard nothing useful.

**Why it was easy to miss.** Localhost ERP calls were a separate bug: `httpx` honouring the same proxy stalled `127.0.0.1` and that stall landed inside retry/breaker timers. The ERP client now sets `trust_env=False` for loopback hosts (`core/adapter.py`).

**Fix.** `core/voice_gateway.py` seam 5 (`_use_proxy_aware_deepgram_socket`) replaces the SDK connect helper with `websockets.asyncio.client.connect`, which honours the proxy env. `uninstall()` restores the original.

**How we know it stayed fixed.** The live voice path is still not fully covered by pytest (mic + Deepgram). The shim is isolated, reversible, and documented in the voice-gateway module docstring. Proxy variables are stripped in admin/HTTP tests so TestClient is not trapped by the developer shell.

**Follow-up.** Keep campus Ethernet and dual default routes in the operator checklist: a second NIC can still black-hole 443 even after the shim.

## 2. Flaky ERP 503 / timeout storm — zero partial unsafe writes

**What happened.** The legacy ERP injects 503s and delay (`POST /chaos`). A write that sees 503 after the ERP already applied the credit must not apply twice; a write that never succeeds must not leave a half-applied credit or slot change. Timeouts are the same class of outage as 503.

**Fix.**

- Adapter retries only 503 / timeout / transport errors, with bounded attempts and backoff (`ERPClient._request`).
- Credits carry one idempotency key reused across retries (`ERPClient.add_credit`).
- Exhausted retries raise `UpstreamOutageError`. The toolbox opens a HIGH `UPSTREAM_OUTAGE` ticket with endpoint, attempts, and last error, and returns `credit_applied_inr == 0` on the failed write path.
- After `ERP_BREAKER_THRESHOLD` exhausted requests the circuit opens and later calls fail immediately (`attempts: 0`, `last_error: "circuit open"`) until cooldown allows one `HALF_OPEN` probe.

**Regression tests (pytest).**

- `evals/test_deployment_guardrails.py::test_c2_write_retried_through_503_is_applied_exactly_once` — credit delta is 300, not 0 or 600.
- `evals/test_deployment_guardrails.py::test_c3_sustained_503_on_a_write_exhausts_retries_then_hands_off_with_context` — ERP row unchanged after handoff.
- `evals/test_deployment_guardrails.py::test_c4_circuit_breaker_opens_fails_fast_then_recovers` — open circuit does not touch the ERP; one probe closes it.
- `evals/test_deployment_guardrails.py::test_c5_slow_erp_timeout_is_an_outage_too`
- `tests/test_phase1.py::test_outage_during_write_creates_ticket_and_applies_nothing`
- `tests/test_phase1.py::test_credit_is_idempotent_across_retries`

**Impact if this had shipped unguarded.** A 503 after a successful credit could double-pay; a 503 during reschedule could leave the caller told “done” while the ERP never moved. The gate plus idempotency keep the ERP as the source of truth and put a human on the ticket.

## What we did not claim

Live STT/TTS latency and barge-in cancels are recorded on real mic calls in `BENCHMARKS.md`, not in this postmortem. Prompt wording can still mis-describe an outcome the gate already blocked; that remains out of scope for the Python invariants.
