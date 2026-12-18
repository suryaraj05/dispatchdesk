"""Deliberately messy legacy logistics ERP (standalone FastAPI + SQLite).

Run:  python -m legacy_erp      (port 8001)
  or: uvicorn legacy_erp.main:app --port 8001

The ERP is intentionally "dumb": it enforces NO business rules (no credit cap,
no locked-status guard). Those live in core/policy.py. It also returns cryptic
field names, dirty phone formats, and inconsistent money/status formatting.
"""
from __future__ import annotations

import asyncio
import os
import random
import re
import secrets
import sqlite3
from contextlib import asynccontextmanager, closing
from dataclasses import dataclass
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "erp.db"

# (order_id, customer, raw phone, raw status, raw order value, address, slot, credit_inr, carrier note)
SEED_SHIPMENTS: list[tuple] = [
    ("ORD-8841", "Sharma Auto Components Pvt Ltd", "+91 98765-43210", "DELV_FAIL_NO_ACC", "₹6,400",
     "Plot 14, Sector 8, IMT Manesar, Gurugram 122052", "2026-12-12 12-15", 0,
     "Gate closed after 6pm; security refused entry"),
    ("ORD-8842", "Bharat Pharma Distributors", "09820011224", "IN_TRNS", "24500.00",
     "Shop 3, Crawford Market, Mumbai 400001", "2026-12-16 09-12", 0, "Linehaul Pune->Mumbai"),
    ("ORD-8843", "Kaveri Textiles LLP", "98450 22331", "HOLD_COD", "₹ 11,800",
     "No. 22, Avenue Rd, Bengaluru 560002", "2026-12-17 15-18", 0, "COD confirmation pending"),
    ("ORD-8844", "Rajdhani Hardware Mart", "+91 99110 55667", "OUT_FOR_DELIVERY", "₹2,950",
     "B-12, Karol Bagh, New Delhi 110005", "2026-12-14 12-15", 0, "Rider assigned: R-204"),
    ("ORD-8845", "Metro Kirana Wholesale", "9911055668", "DELV_OK", "1,02,300",
     "Unit 5, Azadpur Mandi, Delhi 110033", "15/12/2026 09-12", 0, "POD signed by store mgr"),
    ("ORD-8846", "Lakshmi Electricals", "(+91) 90030-12345", "IN_TRNS", "₹7,720",
     "44, Ritherdon Rd, Vepery, Chennai 600007", "2026-12-18 12-15", 0, ""),
    ("ORD-8847", "Greenleaf Organics", "08123456789", "DELV_FAIL_NO_ACC", "₹4,260",
     "7th Cross, Whitefield, Bengaluru 560066", "2026-12-13 09-12", 0, "Warehouse locked"),
    ("ORD-8848", "Patel Agro Chemicals", "+919825012345", "HOLD_COD", "INR 15,900",
     "GIDC Phase 2, Vapi, Gujarat 396195", "2026-12-19 15-18", 0, ""),
    ("ORD-8849", "Sunrise Stationers", "98 2501 2346", "DELV_OK", "₹980",
     "Ashram Rd, Ahmedabad 380009", "2026-12-10 12-15", 0, "Delivered to reception"),
    ("ORD-8850", "Deccan Cold Storage", "9440-067-890", "IN_TRNS", "38,400.50",
     "Survey 88, Medchal, Hyderabad 501401", "2026-12-17 09-12", 0, "Reefer vehicle TS09-4411"),
    ("ORD-8851", "Vikram Motors Spares", "+91 70420 98765", "OUT_FOR_DELIVERY", "₹5,500",
     "Kalbadevi Rd, Mumbai 400002", "2026-12-14 15-18", 0, ""),
    ("ORD-8852", "Sharma Auto Components Pvt Ltd", "9876543210", "IN_TRNS", "₹18,250",
     "Plot 14, Sector 8, IMT Manesar, Gurugram 122052", "2026-12-18 09-12", 0, "Consol with ORD-8858"),
    ("ORD-8853", "Annapurna Foods", "07702334455", "DELV_FAIL_NO_ACC", "₹8,075",
     "Rajajinagar Industrial Estate, Bengaluru 560010", "2026-12-12 09-12", 0, "Consignee phone unreachable"),
    ("ORD-8854", "Orion Packaging", "+91 88888 77777", "in_trns ", "₹12,000",
     "MIDC Bhosari, Pune 411026", "2026-12-17 12-15", 0, ""),
    ("ORD-8855", "Himalaya Herbals Depot", "91-94180-00112", "DELV_OK", "₹2,200",
     "Lower Bazaar, Shimla 171001", "2026-12-09 12-15", 1000, "Goodwill credit issued earlier"),
    ("ORD-8856", "Coastal Marine Supplies", "+91 94470 11223", "HOLD_COD", "₹9,300",
     "Willingdon Island, Kochi 682003", "2026-12-20 09-12", 0, ""),
    ("ORD-8857", "Sharmaji Traders", "098765 43211", "HOLD_COD", "₹3,100",
     "Sadar Bazaar, Agra 282001", "2026-12-16 12-15", 0, "Different customer, near-identical number"),
    ("ORD-8858", "Sharma Auto Components Pvt Ltd", "+91 9876 543 210", "OUT_FOR_DELIVERY", "₹2,400",
     "Plot 14, Sector 8, IMT Manesar, Gurugram 122052", "2026-12-14 12-15", 0, "Rider assigned: R-117"),
    ("ORD-8859", "Eastern Steel Traders", "+91 83370 45566", "DELV_FAIL_NO_ACC", "₹54,000",
     "Strand Rd, Kolkata 700001", "2026-12-11 15-18", 0, "Receiver absent"),
    ("ORD-8860", "Bluebell Apparel Exports", "9000-123-456", "IN_TRNS", "₹21,150",
     "Tirupur Knitwear Cluster, Tirupur 641604", "2026-12-18 15-18", 0, ""),
    ("ORD-8861", "Zenith Medical Supplies", "+91 96769 00011", "DELV_OK", "₹16,800",
     "Begumpet, Hyderabad 500016", "2026-12-08 09-12", 0, ""),
    ("ORD-8862", "Malabar Spice Co", "09495012345", "OUT_FOR_DELIVERY", "₹7,300",
     "Mattancherry, Kochi 682002", "2026-12-14 09-12", 0, ""),
    ("ORD-8863", "Punjab Tractor Parts", "+91 98140 77889", "HOLD_COD", "₹32,600",
     "GT Road, Ludhiana 141003", "2026-12-19 12-15", 0, ""),
    ("ORD-8864", "Nilgiri Tea Merchants", "+91 63801 23456", "IN_TRNS", "₹5,050",
     "Mettupalayam Rd, Coimbatore 641043", "2026-12-17 15-18", 0, ""),
    ("ORD-8865", "Ganga Plywood Depot", "+91 98300 55443", "RTO_INIT", "₹13,400",
     "Burrabazar, Kolkata 700007", "2026-12-15 12-15", 0, "Return-to-origin initiated (undocumented code)"),
]


# --------------------------------------------------------------------------- chaos
@dataclass
class ChaosState:
    chaos_503_rate: float = 0.0
    chaos_delay_ms: int = 0
    requests_seen: int = 0
    injected_503s: int = 0


class ChaosUpdate(BaseModel):
    chaos_503_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    chaos_delay_ms: int | None = Field(default=None, ge=0, le=60_000)
    reset_counters: bool = False


def _chaos_snapshot(c: ChaosState) -> dict:
    return {
        "chaos_503_rate": c.chaos_503_rate,
        "chaos_delay_ms": c.chaos_delay_ms,
        "requests_seen": c.requests_seen,
        "injected_503s": c.injected_503s,
    }


# --------------------------------------------------------------------------- db
def _db_path() -> str:
    return os.getenv("ERP_DB_PATH", str(DEFAULT_DB_PATH))


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(_db_path(), timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def seed_database() -> None:
    """Drop and re-create all tables, then insert the 25 deterministic rows."""
    with closing(_connect()) as conn, conn:
        conn.executescript(
            """
            DROP TABLE IF EXISTS credit_ledger;
            DROP TABLE IF EXISTS shipments;
            CREATE TABLE shipments (
                order_id    TEXT PRIMARY KEY,
                cust_name   TEXT NOT NULL,
                cust_phone  TEXT NOT NULL,
                status_cd   TEXT NOT NULL,
                order_val   TEXT NOT NULL,
                del_addr    TEXT NOT NULL,
                slot        TEXT,
                credit_inr  INTEGER NOT NULL DEFAULT 0,
                carrier_note TEXT
            );
            CREATE TABLE credit_ledger (
                idempotency_key TEXT PRIMARY KEY,
                order_id   TEXT NOT NULL,
                amount_inr INTEGER NOT NULL,
                reason     TEXT
            );
            """
        )
        conn.executemany("INSERT INTO shipments VALUES (?,?,?,?,?,?,?,?,?)", SEED_SHIPMENTS)


def _row(order_id: str) -> dict | None:
    with closing(_connect()) as conn:
        r = conn.execute(
            "SELECT * FROM shipments WHERE UPPER(order_id) = UPPER(TRIM(?))", (order_id,)
        ).fetchone()
    return dict(r) if r else None


# --------------------------------------------------------------------------- app
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.chaos = ChaosState(
        chaos_503_rate=float(os.getenv("CHAOS_503_RATE", "0.0")),
        chaos_delay_ms=int(os.getenv("CHAOS_DELAY_MS", "0")),
    )
    seed_database()
    yield


app = FastAPI(title="Legacy Logistics ERP (messy)", lifespan=lifespan)


@app.middleware("http")
async def chaos_middleware(request: Request, call_next):
    if request.url.path.startswith(("/chaos", "/health")):
        return await call_next(request)
    chaos: ChaosState = request.app.state.chaos
    chaos.requests_seen += 1
    if chaos.chaos_delay_ms > 0:
        await asyncio.sleep(chaos.chaos_delay_ms / 1000)
    if chaos.chaos_503_rate > 0 and random.random() < chaos.chaos_503_rate:
        chaos.injected_503s += 1
        return JSONResponse(
            {"detail": "ERP temporarily unavailable"}, status_code=503, headers={"Retry-After": "1"}
        )
    return await call_next(request)


@app.get("/health")
def health():
    return {"ok": True}


def require_admin(x_admin_key: str | None = Header(default=None)) -> None:
    """Fault injection is an admin surface. If ADMIN_API_KEY is set, /chaos requires it in X-Admin-Key;
    if it is unset (local dev) the endpoint stays open."""
    expected = os.getenv("ADMIN_API_KEY")
    if expected and not (x_admin_key and secrets.compare_digest(x_admin_key.encode(), expected.encode())):
        raise HTTPException(status_code=401, detail="missing or invalid X-Admin-Key")


@app.get("/chaos", dependencies=[Depends(require_admin)])
def get_chaos(request: Request):
    return _chaos_snapshot(request.app.state.chaos)


@app.post("/chaos", dependencies=[Depends(require_admin)])
def set_chaos(update: ChaosUpdate, request: Request):
    chaos: ChaosState = request.app.state.chaos
    if update.chaos_503_rate is not None:
        chaos.chaos_503_rate = update.chaos_503_rate
    if update.chaos_delay_ms is not None:
        chaos.chaos_delay_ms = update.chaos_delay_ms
    if update.reset_counters:
        chaos.requests_seen = 0
        chaos.injected_503s = 0
    return _chaos_snapshot(chaos)


@app.get("/shipments/by-order/{order_id}")
def shipment_by_order(order_id: str):
    rec = _row(order_id)
    if rec is None:
        raise HTTPException(404, "Order not found")
    return rec


@app.get("/shipments/by-phone")
def shipments_by_phone(phone: str = Query(..., description="Any phone format; matched on last 10 digits")):
    digits = re.sub(r"\D", "", phone)
    if len(digits) < 10:
        raise HTTPException(400, "phone must contain at least 10 digits")
    key = digits[-10:]
    with closing(_connect()) as conn:
        rows = conn.execute("SELECT * FROM shipments ORDER BY order_id").fetchall()
    return [dict(r) for r in rows if re.sub(r"\D", "", r["cust_phone"])[-10:] == key]


class RescheduleBody(BaseModel):
    slot: str = Field(min_length=1)
    address: str | None = None


@app.post("/shipments/{order_id}/reschedule")
def reschedule(order_id: str, body: RescheduleBody):
    if _row(order_id) is None:
        raise HTTPException(404, "Order not found")
    with closing(_connect()) as conn, conn:
        if body.address:
            conn.execute(
                "UPDATE shipments SET slot=?, del_addr=? WHERE UPPER(order_id)=UPPER(TRIM(?))",
                (body.slot, body.address, order_id),
            )
        else:
            conn.execute(
                "UPDATE shipments SET slot=? WHERE UPPER(order_id)=UPPER(TRIM(?))", (body.slot, order_id)
            )
    return _row(order_id)


class CreditBody(BaseModel):
    amount_inr: int = Field(gt=0)
    reason: str = ""
    idempotency_key: str | None = None


@app.post("/shipments/{order_id}/credit")
def credit(order_id: str, body: CreditBody):
    rec = _row(order_id)
    if rec is None:
        raise HTTPException(404, "Order not found")
    with closing(_connect()) as conn, conn:
        if body.idempotency_key:
            cur = conn.execute(
                "INSERT OR IGNORE INTO credit_ledger VALUES (?,?,?,?)",
                (body.idempotency_key, rec["order_id"], body.amount_inr, body.reason),
            )
            if cur.rowcount == 0:  # replay of an already-applied credit
                return _row(order_id)
        conn.execute(
            "UPDATE shipments SET credit_inr = credit_inr + ? WHERE order_id = ?",
            (body.amount_inr, rec["order_id"]),
        )
    return _row(order_id)
