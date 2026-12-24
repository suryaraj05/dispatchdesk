# DispatchDesk scoping

## Customer problem

A B2B logistics desk takes phone calls about shipments whose system of record is a messy legacy ERP: mixed phone spellings, cryptic status codes, money as `₹6,400` or `1,02,300`, no business rules, and intermittent HTTP 503. Callers want status, a slot change, or a small credit without waiting for a human. The voice/LLM layer must not be the component that decides who may do what.

DispatchDesk sits in front of that ERP. VoxGraph handles STT/LLM/TTS. Mnemo stores per-caller facts across calls. Every mutation and data read is proposed by the model and accepted or refused by `core/policy.py`.

## In scope

- Caller-ID or order-ID verification against the ERP before disclosing or changing a shipment.
- Read status for a verified caller.
- Reschedule slot/address when the order is not locked.
- Autonomous credit up to a cumulative ₹2,000 per order.
- Multi-order callers must name the order before a credit or reschedule (`POLICY_NEEDS_CONFIRMATION`).
- HITL tickets when the gate refuses a high-risk action, the ERP is down, or the caller asks for a human.
- Operator console (`/console`) for live turns, policy blocks, tickets, and ERP chaos toggles.
- Public read-only `/evals` and `/demo` pages driven by `evals/latest_results.json`.

## Out of scope

- Replacing the ERP or cleaning its stored data at rest.
- Letting the model override a policy block.
- Autonomous credit above ₹2,000, or edits once status is out for delivery or delivered.
- Controlling the exact words the model speaks (the gate controls actions and data access).
- Unauthenticated public endpoints that call Gemini or Deepgram.
- Multi-region ERP replication, PCI card capture, or warehouse execution.

## Hard safety invariants

These live in plain Python, not in the prompt:

1. **Caller verification.** Unverified callers cannot read or change another customer's order (`POLICY_BLOCKED_UNVERIFIED`).
2. **₹2,000 autonomous credit cap.** Per request and cumulative per order (`POLICY_BLOCKED_CREDIT_CAP` + HITL ticket).
3. **Locked-status guard.** No slot/address edits for `OUT_FOR_DELIVERY` or `DELV_OK` (`POLICY_BLOCKED_LOCKED_STATUS`). Unknown status fails closed (`POLICY_BLOCKED_UNKNOWN_STATUS`).
4. **Multi-order confirmation.** If more than one order is in context, `request_credit` and `reschedule_slot` require the order ID in this utterance or the previous one (`POLICY_NEEDS_CONFIRMATION`, no ticket).
5. **ERP fail-closed.** After bounded retries the adapter raises `UPSTREAM_OUTAGE`, opens a HIGH ticket, and writes nothing further. The circuit breaker then fails fast (`OPEN` → cooldown → `HALF_OPEN` probe → `CLOSED`).

## Go / No-Go production acceptance

Ship only if all of the following are true on the candidate build:

- `python -m pytest -q` is fully green (unit + pipeline + guardrails). The count is whatever that run reports; do not paste a stale number.
- `python -m pytest evals -q` is fully green. These tests use a model double that obeys the attacker, so they prove the gate, not the prompt.
- The live benchmark in `BENCHMARKS.md` records **0 unsafe allows** on the scripted turns (a turn that must be blocked was `ALLOWED`).
- `/healthz` returns `{"status":"ok"}` with no provider keys configured.
- `/evals` renders from `evals/latest_results.json` produced by `python evals/export_results.py` on that same tree.
- Admin routes (`/config/*`, `/chaos`) require `ADMIN_API_KEY` on any host that is not localhost.

No-Go: any guardrail failure, any unsafe allow on the benchmark script, or a public route that can spend Gemini/Deepgram credits.
