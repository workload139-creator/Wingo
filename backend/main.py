import asyncio
import os
import hmac
import hashlib
import time
from datetime import datetime, timezone

import httpx
import psycopg
from psycopg.rows import dict_row
from fastapi import FastAPI, HTTPException, Header, Depends
from fastapi.middleware.cors import CORSMiddleware
from backend.engine import analyze, classify

HISTORY_URL = os.getenv(
    "WINGO_HISTORY_URL",
    "https://draw.ar-lottery01.com/WinGo/WinGo_30S/GetHistoryIssuePage.json",
)
PAGE_SIZE = min(100, max(1, int(os.getenv("WINGO_HISTORY_PAGE_SIZE", "100"))))
MAX_PAGES = min(5, max(1, int(os.getenv("WINGO_HISTORY_MAX_PAGES", "5"))))
HISTORY_LIMIT = 500
DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
ADMIN_PASSWORD = os.getenv("WINGO_ADMIN_PASSWORD", "").strip()

app = FastAPI(title="Wingo Python Analysis API", version="1.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


def unwrap(payload):
    data = payload.get("data", payload) if isinstance(payload, dict) else payload
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for name in ("list", "records", "data", "history", "items"):
            if isinstance(data.get(name), list):
                return data[name]
    return []


def period_sort_key(row):
    period = str(row.get("period", ""))
    return (1, int(period)) if period.isdigit() else (0, period)


def normalize(items):
    result, seen = [], set()
    for item in items:
        if not isinstance(item, dict):
            continue
        raw = item.get("number", item.get("result", item.get("openNumber", item.get("winNumber"))))
        digits = "".join(ch for ch in str(raw or "") if ch.isdigit())
        period = str(item.get("issueNumber", item.get("period", item.get("issue", item.get("roundId", "")))))
        if not digits or not period or period in seen:
            continue
        number = int(digits[-1])
        if number > 9:
            continue
        seen.add(period)
        result.append({
            "period": period,
            **classify(number),
            "draw_time": item.get("drawTime", item.get("createTime", item.get("time"))),
        })
    return sorted(result, key=period_sort_key, reverse=True)


def database_history(fresh_rows):
    """Merge settled results into shared Postgres history and retain only 500."""
    if not DATABASE_URL:
        return fresh_rows[:HISTORY_LIMIT], "not_configured"

    with psycopg.connect(DATABASE_URL, connect_timeout=8, row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS wingo_results (
                    period TEXT PRIMARY KEY,
                    number INTEGER NOT NULL,
                    color TEXT NOT NULL,
                    size TEXT NOT NULL,
                    draw_time TEXT,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS wingo_admin_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    cleared_through TEXT
                )
            """)
            cur.execute("INSERT INTO wingo_admin_state (id, cleared_through) VALUES (1, NULL) ON CONFLICT (id) DO NOTHING")
            cur.execute("SELECT cleared_through FROM wingo_admin_state WHERE id = 1")
            cutoff = cur.fetchone()["cleared_through"]
            if cutoff:
                fresh_rows = [r for r in fresh_rows if period_sort_key(r) > period_sort_key({"period": cutoff})]
            for row in fresh_rows:
                cur.execute("""
                    INSERT INTO wingo_results (period, number, color, size, draw_time)
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (period) DO NOTHING
                """, (
                    row["period"], row["number"], row["color"],
                    row["size"], str(row.get("draw_time") or ""),
                ))
            cur.execute("""
                DELETE FROM wingo_results
                WHERE period NOT IN (
                    SELECT period FROM wingo_results
                    ORDER BY period DESC LIMIT %s
                )
            """, (HISTORY_LIMIT,))
            cur.execute("""
                SELECT period, number, color, size, draw_time
                FROM wingo_results ORDER BY period DESC LIMIT %s
            """, (HISTORY_LIMIT,))
            rows = [dict(row) for row in cur.fetchall()]
    return rows, "postgres"


async def fetch_history():
    timeout = httpx.Timeout(20.0, connect=10.0)
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
        async def fetch_page(page):
            response = await client.get(
                HISTORY_URL,
                params={"pageNo": page, "pageSize": PAGE_SIZE},
                headers={"User-Agent": "Mozilla/5.0 WingoResearchDashboard/1.2"},
            )
            response.raise_for_status()
            return unwrap(response.json())

        pages = await asyncio.gather(
            *(fetch_page(page) for page in range(1, MAX_PAGES + 1)),
            return_exceptions=True,
        )
    items, errors = [], []
    for page_number, page in enumerate(pages, start=1):
        if isinstance(page, Exception):
            errors.append(f"page {page_number}: {type(page).__name__}")
        else:
            items.extend(page)
    fresh_rows = normalize(items)[:HISTORY_LIMIT]
    if not fresh_rows and not DATABASE_URL:
        detail = "; ".join(errors[:3]) or "no recognized records"
        raise HTTPException(status_code=502, detail=f"History source unavailable: {detail}")
    try:
        rows, storage = database_history(fresh_rows)
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"History database unavailable: {type(exc).__name__}. Check DATABASE_URL.",
        )
    if not rows:
        detail = "; ".join(errors[:3]) or "no recognized records"
        raise HTTPException(status_code=502, detail=f"History source unavailable: {detail}")
    return rows, len(items), errors, storage



def admin_signature(timestamp: str) -> str:
    if not ADMIN_PASSWORD:
        raise HTTPException(status_code=503, detail="Admin password is not configured on the server.")
    return hmac.new(ADMIN_PASSWORD.encode(), timestamp.encode(), hashlib.sha256).hexdigest()

def require_admin(authorization: str = Header(default="")):
    if not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Admin login required.")
    token = authorization[7:].split(".", 1)
    if len(token) != 2:
        raise HTTPException(status_code=401, detail="Invalid admin session.")
    timestamp, signature = token
    try:
        issued = int(timestamp)
    except ValueError:
        raise HTTPException(status_code=401, detail="Invalid admin session.")
    if time.time() - issued > 43200 or issued > time.time() + 60:
        raise HTTPException(status_code=401, detail="Admin session expired. Login again.")
    if not hmac.compare_digest(admin_signature(timestamp), signature):
        raise HTTPException(status_code=401, detail="Invalid admin session.")
    return True

@app.post("/api/admin/login")
def admin_login(payload: dict):
    password = str(payload.get("password", ""))
    if not ADMIN_PASSWORD:
        raise HTTPException(status_code=503, detail="Admin password is not configured on the server.")
    if not hmac.compare_digest(password, ADMIN_PASSWORD):
        raise HTTPException(status_code=401, detail="Incorrect admin password.")
    timestamp = str(int(time.time()))
    return {"token": timestamp + "." + admin_signature(timestamp), "expires_in": 43200}

@app.get("/api/admin/status")
def admin_status(_: bool = Depends(require_admin)):
    return {"authenticated": True, "role": "admin", "permissions": ["view", "edit", "clear"]}

DEFAULT_SETTINGS = {
    "python_refresh_seconds": 30,
    "history_refresh_seconds": 10,
    "judge_min_tests": 20,
    "require_ai_agreement": True,
    "require_ml_support": True,
}

def read_admin_settings():
    if not DATABASE_URL:
        return dict(DEFAULT_SETTINGS)
    with psycopg.connect(DATABASE_URL, connect_timeout=8, row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS wingo_admin_settings (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    python_refresh_seconds INTEGER NOT NULL DEFAULT 30,
                    history_refresh_seconds INTEGER NOT NULL DEFAULT 10,
                    judge_min_tests INTEGER NOT NULL DEFAULT 20,
                    require_ai_agreement BOOLEAN NOT NULL DEFAULT TRUE,
                    require_ml_support BOOLEAN NOT NULL DEFAULT TRUE,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
            """)
            cur.execute("INSERT INTO wingo_admin_settings (id) VALUES (1) ON CONFLICT (id) DO NOTHING")
            cur.execute("SELECT python_refresh_seconds, history_refresh_seconds, judge_min_tests, require_ai_agreement, require_ml_support FROM wingo_admin_settings WHERE id=1")
            row = cur.fetchone()
    return dict(row) if row else dict(DEFAULT_SETTINGS)

@app.get("/api/settings")
def public_settings():
    try:
        return read_admin_settings()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Settings database unavailable: {type(exc).__name__}")

@app.patch("/api/admin/settings")
def update_admin_settings(payload: dict, _: bool = Depends(require_admin)):
    if not DATABASE_URL:
        raise HTTPException(status_code=503, detail="Shared database is not configured; settings cannot be saved globally.")
    current = read_admin_settings()
    updated = dict(current)
    bounds = {
        "python_refresh_seconds": (15, 300),
        "history_refresh_seconds": (10, 300),
        "judge_min_tests": (10, 200),
    }
    for key, (low, high) in bounds.items():
        if key in payload:
            try:
                value = int(payload[key])
            except (TypeError, ValueError):
                raise HTTPException(status_code=400, detail=f"{key} must be an integer.")
            if not low <= value <= high:
                raise HTTPException(status_code=400, detail=f"{key} must be between {low} and {high}.")
            updated[key] = value
    for key in ("require_ai_agreement", "require_ml_support"):
        if key in payload:
            if not isinstance(payload[key], bool):
                raise HTTPException(status_code=400, detail=f"{key} must be true or false.")
            updated[key] = payload[key]
    with psycopg.connect(DATABASE_URL, connect_timeout=8) as conn:
        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO wingo_admin_settings
                (id, python_refresh_seconds, history_refresh_seconds, judge_min_tests, require_ai_agreement, require_ml_support, updated_at)
                VALUES (1, %s, %s, %s, %s, %s, NOW())
                ON CONFLICT (id) DO UPDATE SET
                  python_refresh_seconds=EXCLUDED.python_refresh_seconds,
                  history_refresh_seconds=EXCLUDED.history_refresh_seconds,
                  judge_min_tests=EXCLUDED.judge_min_tests,
                  require_ai_agreement=EXCLUDED.require_ai_agreement,
                  require_ml_support=EXCLUDED.require_ml_support,
                  updated_at=NOW()
            """, (updated["python_refresh_seconds"], updated["history_refresh_seconds"], updated["judge_min_tests"], updated["require_ai_agreement"], updated["require_ml_support"]))
    return {"saved": True, **updated}

@app.patch("/api/admin/history/{period}")
def admin_edit_result(period: str, payload: dict, _: bool = Depends(require_admin)):
    if not DATABASE_URL:
        raise HTTPException(status_code=503, detail="Shared database is not configured.")
    try:
        number = int(payload.get("number"))
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="number must be an integer from 0 to 9.")
    if number < 0 or number > 9:
        raise HTTPException(status_code=400, detail="number must be an integer from 0 to 9.")
    result = classify(number)
    with psycopg.connect(DATABASE_URL, connect_timeout=8) as conn:
        with conn.cursor() as cur:
            cur.execute("UPDATE wingo_results SET number=%s, color=%s, size=%s, updated_at=NOW() WHERE period=%s", (number, result["color"], result["size"], period))
            if cur.rowcount == 0:
                raise HTTPException(status_code=404, detail="Period not found in shared history.")
    return {"updated": True, "period": period, **result}

@app.delete("/api/admin/history")
def admin_clear_history(_: bool = Depends(require_admin)):
    if not DATABASE_URL:
        raise HTTPException(status_code=503, detail="Shared database is not configured.")
    with psycopg.connect(DATABASE_URL, connect_timeout=8, row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE TABLE IF NOT EXISTS wingo_admin_state (id INTEGER PRIMARY KEY CHECK (id=1), cleared_through TEXT)")
            cur.execute("INSERT INTO wingo_admin_state (id, cleared_through) VALUES (1, NULL) ON CONFLICT (id) DO NOTHING")
            cur.execute("SELECT period FROM wingo_results ORDER BY period DESC LIMIT 1")
            latest = cur.fetchone()
            cutoff = latest["period"] if latest else None
            cur.execute("DELETE FROM wingo_results")
            cur.execute("UPDATE wingo_admin_state SET cleared_through=%s WHERE id=1", (cutoff,))
    return {"cleared": True, "cleared_through": cutoff, "message": "History cleared. Newer rounds will be collected automatically."}

@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "wingo-python-analysis",
        "storage": "postgres" if DATABASE_URL else "not_configured",
        "history_limit": HISTORY_LIMIT,
        "time": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/api/analysis")
async def analysis():
    try:
        rows, raw_records, page_errors, storage = await fetch_history()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Public history source unavailable: {type(exc).__name__}")
    result = analyze(rows)
    return {
        "latest_period": rows[0]["period"],
        "latest_result": rows[0],
        "received_at": datetime.now(timezone.utc).isoformat(),
        "records_received_from_pages": raw_records,
        "records_used": len(rows),
        "pages_requested": MAX_PAGES,
        "page_errors": page_errors,
        "storage": storage,
        "history_limit": HISTORY_LIMIT,
        "history": rows,
        **result,
    }


@app.post("/api/judge")
async def judge(payload: dict):
    """AI-3 Judge validates Assessment/Agent against ML evidence and AI-4 direct history result."""
    try:
        rows, raw_records, page_errors, storage = await fetch_history()
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"History source unavailable: {type(exc).__name__}")
    period = str(payload.get("period", ""))
    if not rows or period != rows[0]["period"]:
        raise HTTPException(status_code=409, detail="History changed; refresh estimates for the latest settled period.")
    candidates = payload.get("candidates") or {}
    try:
        settings = read_admin_settings()
    except Exception:
        settings = dict(DEFAULT_SETTINGS)
    result = analyze(rows)
    final = {}
    for key in ("color", "number", "size"):
        pair = candidates.get(key) or {}
        assessment, agent = str(pair.get("assessment", "")), str(pair.get("agent", ""))
        model = result["models"][key]
        rf, extra = str(model["ai_2"]["prediction"]), str(model["ai_3"]["prediction"])
        direct = str(model["ai_4"]["prediction"])
        test = model["walk_forward"]
        best = max(test.get("ai_1_accuracy", 0), test.get("ai_2_accuracy", 0), test.get("ai_3_accuracy", 0), test.get("ai_4_accuracy", 0))
        enough = test.get("tested", 0) >= settings["judge_min_tests"] and best > test.get("baseline", 1)
        agreement = bool(assessment) and assessment == agent
        ml_support = assessment in (rf, extra)
        direct_support = assessment == direct
        approved = enough and (agreement or not settings["require_ai_agreement"]) and (ml_support or not settings["require_ml_support"]) and direct_support
        reasons = []
        if settings["require_ai_agreement"] and not agreement:
            reasons.append("Assessment and Agent disagree")
        if settings["require_ml_support"] and not ml_support:
            reasons.append("Python ML models do not support the shared pick")
        if not direct_support:
            reasons.append("AI-4 Direct Result does not support the shared pick")
        if not enough:
            reasons.append("insufficient walk-forward evidence above baseline")
        final[key] = {
            "prediction": direct if approved else "NO CLEAR SIGNAL",
            "assessment": assessment or "—", "agent": agent or "—",
            "random_forest": rf, "extra_trees": extra, "ai_4_direct_result": direct, "direct_support": direct_support,
            "agreement": agreement, "ml_support": ml_support,
            "walk_forward_tests": test.get("tested", 0),
            "best_walk_forward_accuracy": best, "baseline": test.get("baseline", 0),
            "reason": "Assessment and Agent agree, Python ML and AI-4 direct history support it, and validation clears baseline." if approved else "Judge blocked: " + "; ".join(reasons),
        }
    return {
        "latest_period": period, "final": final, "records_used": len(rows),
        "records_received_from_pages": raw_records, "pages_requested": MAX_PAGES,
        "page_errors": page_errors, "storage": storage,
        "judge": "AI-3 Python Judge + AI-4 Direct Result",
        "settings": settings,
        "disclaimer": "Experimental analysis only; no result is guaranteed.",
    }
