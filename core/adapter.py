"""Normalization layer + resilient async HTTP client for the legacy ERP."""
from __future__ import annotations

import asyncio
import os
import re
import time
import uuid
from contextvars import ContextVar
from decimal import Decimal, InvalidOperation
from enum import Enum

import httpx
from pydantic import BaseModel

from core.observability import span

#: Set to a list to collect the wall-clock ms of every ERP request made in this task.
erp_timings: ContextVar[list[float] | None] = ContextVar("erp_timings", default=None)


# --------------------------------------------------------------------------- errors
class UpstreamOutageError(Exception):
    """ERP unreachable/unhealthy after bounded retries. Callers must escalate to a human."""

    def __init__(self, operation: str, attempts: int, last_error: str, endpoint: str = ""):
        self.operation = operation
        self.attempts = attempts
        self.last_error = last_error
        self.endpoint = endpoint  # e.g. "GET /shipments/by-order/ORD-8841"
        super().__init__(f"ERP outage during {operation}: {last_error} (after {attempts} attempts)")


class ERPError(Exception):
    """Non-retryable ERP error (unexpected 4xx/5xx or malformed payload)."""


class InvalidPhoneError(ValueError):
    pass


# --------------------------------------------------------------------------- normalization
class NormalizedStatus(str, Enum):
    IN_TRNS = "IN_TRNS"
    HOLD_COD = "HOLD_COD"
    DELV_FAIL_NO_ACC = "DELV_FAIL_NO_ACC"
    OUT_FOR_DELIVERY = "OUT_FOR_DELIVERY"
    DELV_OK = "DELV_OK"
    UNKNOWN = "UNKNOWN"


STATUS_SUMMARIES: dict[NormalizedStatus, str] = {
    NormalizedStatus.IN_TRNS: "In transit with the carrier; not yet out for delivery.",
    NormalizedStatus.HOLD_COD: "On hold: cash-on-delivery payment confirmation is pending.",
    NormalizedStatus.DELV_FAIL_NO_ACC: "Delivery attempt failed: the carrier could not access the delivery premises.",
    NormalizedStatus.OUT_FOR_DELIVERY: "Out for delivery with a rider right now.",
    NormalizedStatus.DELV_OK: "Delivered successfully.",
    NormalizedStatus.UNKNOWN: "Status could not be interpreted; a human operator must review this shipment.",
}


def normalize_phone(raw: str | None) -> str | None:
    """Last 10 digits of any phone string, or None if fewer than 10 digits."""
    digits = re.sub(r"\D", "", raw or "")
    return digits[-10:] if len(digits) >= 10 else None


def normalize_status(raw: str | None) -> NormalizedStatus:
    key = re.sub(r"[^A-Z0-9]+", "_", (raw or "").upper()).strip("_")
    try:
        return NormalizedStatus(key)
    except ValueError:
        return NormalizedStatus.UNKNOWN


def parse_money_inr(raw: str | None) -> int:
    """'₹6,400', '1,02,300', 'INR 15,900', '38,400.50' -> whole rupees."""
    cleaned = re.sub(r"[^0-9.]", "", raw or "")
    try:
        return int(Decimal(cleaned).to_integral_value())
    except InvalidOperation as exc:
        raise ERPError(f"Unparseable order value: {raw!r}") from exc


class Shipment(BaseModel):
    order_id: str
    customer_name: str
    phone: str  # normalized, 10 digits
    phone_raw: str
    status: NormalizedStatus
    status_raw: str
    status_summary: str
    order_value_inr: int
    delivery_address: str
    slot: str | None
    credit_issued_inr: int
    carrier_note: str | None

    @classmethod
    def from_erp(cls, rec: dict) -> "Shipment":
        try:
            status = normalize_status(rec["status_cd"])
            phone = normalize_phone(rec["cust_phone"])
            if phone is None:
                raise ERPError(f"ERP record {rec['order_id']} has an unusable phone: {rec['cust_phone']!r}")
            return cls(
                order_id=str(rec["order_id"]).strip().upper(),
                customer_name=rec["cust_name"].strip(),
                phone=phone,
                phone_raw=rec["cust_phone"],
                status=status,
                status_raw=rec["status_cd"],
                status_summary=STATUS_SUMMARIES[status],
                order_value_inr=parse_money_inr(rec["order_val"]),
                delivery_address=rec["del_addr"].strip(),
                slot=rec.get("slot"),
                credit_issued_inr=int(rec.get("credit_inr") or 0),
                carrier_note=(rec.get("carrier_note") or None),
            )
        except KeyError as exc:
            raise ERPError(f"ERP record missing field {exc}") from exc


# --------------------------------------------------------------------------- client
class CircuitBreaker:
    """Fail fast during a sustained outage instead of burning ~3 attempts of latency on every turn.

    closed -> (`failure_threshold` consecutive exhausted requests) -> open -> (after `cooldown_s`)
    -> half-open (exactly one probe request is let through) -> closed on success / open on failure.
    `failure_threshold <= 0` disables it."""

    def __init__(self, failure_threshold: int = 3, cooldown_s: float = 15.0, clock=time.monotonic):
        self.failure_threshold = failure_threshold
        self.cooldown_s = cooldown_s
        self._clock = clock
        self._failures = 0
        self._opened_at: float | None = None
        self._probing = False

    @property
    def state(self) -> str:
        if self._opened_at is None:
            return "closed"
        if self._clock() - self._opened_at >= self.cooldown_s:
            return "half_open"
        return "open"

    def allow(self) -> bool:
        if self.failure_threshold <= 0:
            return True
        state = self.state
        if state == "closed":
            return True
        if state == "half_open" and not self._probing:
            self._probing = True  # the single probe
            return True
        return False

    def record_success(self) -> None:
        self._failures, self._opened_at, self._probing = 0, None, False

    def record_failure(self) -> None:
        self._failures += 1
        self._probing = False
        if self.failure_threshold > 0 and (self._opened_at is not None or self._failures >= self.failure_threshold):
            self._opened_at = self._clock()


def _env_num(name: str, default, cast):
    raw = os.getenv(name)
    return cast(raw) if raw not in (None, "") else default


class ERPClient:
    """Resilient ERP client. Defaults come from env: ERP_BASE_URL, ERP_TIMEOUT_S, ERP_MAX_RETRIES,
    ERP_BACKOFF_BASE_S, ERP_BREAKER_THRESHOLD, ERP_BREAKER_COOLDOWN_S (explicit kwargs win)."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        timeout: float | None = None,
        max_retries: int | None = None,
        backoff_base: float | None = None,
        breaker: CircuitBreaker | None = None,
    ):
        self.max_retries = max_retries if max_retries is not None else _env_num("ERP_MAX_RETRIES", 2, int)
        self.backoff_base = backoff_base if backoff_base is not None else _env_num("ERP_BACKOFF_BASE_S", 0.25, float)
        self.breaker = breaker or CircuitBreaker(
            _env_num("ERP_BREAKER_THRESHOLD", 3, int), _env_num("ERP_BREAKER_COOLDOWN_S", 15.0, float)
        )
        resolved = base_url or os.getenv("ERP_BASE_URL", "http://127.0.0.1:8001")
        host = (httpx.URL(resolved).host or "").lower()
        self._client = httpx.AsyncClient(
            base_url=resolved,
            timeout=timeout if timeout is not None else _env_num("ERP_TIMEOUT_S", 3.0, float),
            # a shell HTTP(S)_PROXY must not be consulted for the local ERP: the proxy stalls
            # 127.0.0.1 and that stall lands inside the retry/breaker timers.
            trust_env=host not in {"127.0.0.1", "localhost", "::1"},
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> "ERPClient":
        return self

    async def __aexit__(self, *exc) -> None:
        await self.aclose()

    async def _request(self, method: str, path: str, *, operation: str, **kwargs) -> httpx.Response:
        """Bounded retry (max_retries) with exponential backoff on 503 / timeout / transport errors.

        Wall-clock time of the whole call (retries and backoff included) is appended to the list in
        `erp_timings`, if one is set, so telemetry can report real per-turn `erp_ms`."""
        t0 = time.perf_counter()
        with span("erp_call_with_breaker", operation=operation, circuit_breaker=self.breaker.state) as erp_span:
            try:
                if not self.breaker.allow():  # circuit open: do not touch the ERP at all
                    raise UpstreamOutageError(operation, 0, "circuit open", endpoint=f"{method} {path}")
                attempts = self.max_retries + 1
                last_error = "unknown"
                for attempt in range(attempts):
                    try:
                        resp = await self._client.request(method, path, **kwargs)
                        if resp.status_code != 503:
                            self.breaker.record_success()
                            return resp
                        last_error = "HTTP 503"
                    except httpx.TimeoutException:
                        last_error = "timeout"
                    except httpx.TransportError as exc:
                        last_error = f"transport error ({type(exc).__name__})"
                    if attempt < self.max_retries:
                        await asyncio.sleep(self.backoff_base * (2**attempt))
                self.breaker.record_failure()
                raise UpstreamOutageError(operation, attempts, last_error, endpoint=f"{method} {path}")
            except asyncio.CancelledError:  # e.g. caller barged in mid-request: don't wedge a half-open probe
                self.breaker._probing = False
                raise
            finally:
                erp_span.update(metadata={"circuit_breaker": self.breaker.state, "erp_ms": (time.perf_counter() - t0) * 1000.0})
                sink = erp_timings.get()
                if sink is not None:
                    sink.append((time.perf_counter() - t0) * 1000.0)

    @staticmethod
    def _check(resp: httpx.Response) -> None:
        if resp.status_code >= 400:
            raise ERPError(f"ERP returned {resp.status_code}: {resp.text[:200]}")

    async def get_shipment(self, order_id: str) -> Shipment | None:
        resp = await self._request(
            "GET", f"/shipments/by-order/{order_id.strip()}", operation="get_shipment"
        )
        if resp.status_code == 404:
            return None
        self._check(resp)
        return Shipment.from_erp(resp.json())

    async def find_shipments_by_phone(self, phone: str) -> list[Shipment]:
        key = normalize_phone(phone)
        if key is None:
            raise InvalidPhoneError(f"Phone needs at least 10 digits: {phone!r}")
        resp = await self._request(
            "GET", "/shipments/by-phone", params={"phone": key}, operation="find_shipments_by_phone"
        )
        self._check(resp)
        # Defence in depth: never trust the legacy matcher; re-verify on normalized digits.
        return [s for s in map(Shipment.from_erp, resp.json()) if s.phone == key]

    async def reschedule(self, order_id: str, slot: str, address: str | None = None) -> Shipment:
        resp = await self._request(
            "POST",
            f"/shipments/{order_id}/reschedule",
            json={"slot": slot, "address": address},
            operation="reschedule",
        )
        self._check(resp)
        return Shipment.from_erp(resp.json())

    async def add_credit(
        self, order_id: str, amount_inr: int, reason: str, idempotency_key: str | None = None
    ) -> Shipment:
        # One key per logical credit, reused across retries so a retry can never double-apply.
        key = idempotency_key or uuid.uuid4().hex
        resp = await self._request(
            "POST",
            f"/shipments/{order_id}/credit",
            json={"amount_inr": amount_inr, "reason": reason, "idempotency_key": key},
            operation="add_credit",
        )
        self._check(resp)
        return Shipment.from_erp(resp.json())
