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
HISTORY_LIMIT = None  # Full archive is retained; the dashboard may display a recent slice.
DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
ADMIN_PASSWORD = os.getenv("WINGO_ADMIN_PASSWORD", "").strip()

HISTORY_CACHE_TTL = 1.0
_HISTORY_CACHE = {"at": 0.0, "value": None}
_HISTORY_CACHE_LOCK = asyncio.Lock()
_ANALYSIS_CACHE = {"key": None, "value": None}
_ANALYSIS_CACHE_LOCK = asyncio.Lock()

async def cached_analysis(rows):
    # Reuse one costly model run across dashboard, judge and admin requests.
    key = tuple((str(r.get("period")), int(r.get("number", -1))) for r in rows)
    if _ANALYSIS_CACHE["key"] == key and _ANALYSIS_CACHE["value"] is not None:
        return _ANALYSIS_CACHE["value"]
    async with _ANALYSIS_CACHE_LOCK:
        if _ANALYSIS_CACHE["key"] == key and _ANALYSIS_CACHE["value"] is not None:
            return _ANALYSIS_CACHE["value"]
        value = await asyncio.to_thread(analyze, rows)
        _ANALYSIS_CACHE["key"] = key
        _ANALYSIS_CACHE["value"] = value
        return value

def invalidate_analysis_cache():
    _ANALYSIS_CACHE["key"] = None
    _ANALYSIS_CACHE["value"] = None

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
        raw = item.get("number")
        if raw is None:
            raw = item.get("result", item.get("openNumber", item.get("winNumber", item.get("openCode"))))
        # Do not use "raw or ''": numeric zero is a valid WinGo result.
        digits = "".join(ch for ch in str(raw if raw is not None else "") if ch.isdigit())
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
            "draw_time": next((item.get(k) for k in ("drawTime", "draw_time", "resultTime", "settleTime", "openTime", "createTime", "createdAt", "timestamp", "time") if item.get(k) not in (None, "")), None),
        })
    return sorted(result, key=period_sort_key, reverse=True)


def database_history(fresh_rows):
    """Persist shared settled results in a local SQLite database file (latest 500)."""
    if DATABASE_URL:
        with psycopg.connect(DATABASE_URL, connect_timeout=8, row_factory=dict_row) as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS wingo_results (
                        period TEXT PRIMARY KEY, number INTEGER NOT NULL,
                        color TEXT NOT NULL, size TEXT NOT NULL, draw_time TEXT,
                        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    )
                """)
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS wingo_admin_state (
                        id INTEGER PRIMARY KEY CHECK (id = 1), cleared_through TEXT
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
                        VALUES (%s, %s, %s, %s, %s) ON CONFLICT (period) DO UPDATE SET draw_time = CASE WHEN COALESCE(wingo_results.draw_time, '') = '' THEN EXCLUDED.draw_time ELSE wingo_results.draw_time END
                    """, (row["period"], row["number"], row["color"], row["size"], str(row.get("draw_time") or "")))
                cur.execute("SELECT period, number, color, size, draw_time FROM wingo_results ORDER BY period DESC")
                return [dict(row) for row in cur.fetchall()], "postgres"

    import sqlite3
    db_path = os.getenv("WINGO_DB_PATH", os.path.join(os.path.dirname(__file__), "data", "wingo.db"))
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    with sqlite3.connect(db_path, timeout=15) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("""
            CREATE TABLE IF NOT EXISTS wingo_results (
                period TEXT PRIMARY KEY, number INTEGER NOT NULL,
                color TEXT NOT NULL, size TEXT NOT NULL, draw_time TEXT,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS wingo_admin_state (
                id INTEGER PRIMARY KEY CHECK (id = 1), cleared_through TEXT
            )
        """)
        conn.execute("INSERT OR IGNORE INTO wingo_admin_state (id, cleared_through) VALUES (1, NULL)")
        cutoff_row = conn.execute("SELECT cleared_through FROM wingo_admin_state WHERE id = 1").fetchone()
        cutoff = cutoff_row["cleared_through"] if cutoff_row else None
        if cutoff:
            fresh_rows = [r for r in fresh_rows if period_sort_key(r) > period_sort_key({"period": cutoff})]
        for row in fresh_rows:
            conn.execute("""
                INSERT OR IGNORE INTO wingo_results (period, number, color, size, draw_time)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(period) DO UPDATE SET draw_time = CASE WHEN COALESCE(wingo_results.draw_time, '') = '' THEN excluded.draw_time ELSE wingo_results.draw_time END
            """, (row["period"], row["number"], row["color"], row["size"], str(row.get("draw_time") or "")))
        rows = [dict(row) for row in conn.execute(
            "SELECT period, number, color, size, draw_time FROM wingo_results ORDER BY period DESC"
        ).fetchall()]
    return rows, "sqlite_file"


async def fetch_history():
    # Reuse the exact same settled snapshot for /api/analysis and /api/judge.
    # This prevents the 30-second draw from changing between the two requests.
    now = time.monotonic()
    cached = _HISTORY_CACHE.get("value")
    if cached and now - _HISTORY_CACHE.get("at", 0.0) < HISTORY_CACHE_TTL:
        return cached
    async with _HISTORY_CACHE_LOCK:
        now = time.monotonic()
        cached = _HISTORY_CACHE.get("value")
        if cached and now - _HISTORY_CACHE.get("at", 0.0) < HISTORY_CACHE_TTL:
            return cached
        timeout = httpx.Timeout(10.0, connect=5.0)
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            async def fetch_page(page):
                last_error = None
                for attempt in range(3):
                    try:
                        response = await client.get(
                            HISTORY_URL,
                            params={"pageNo": page, "pageSize": PAGE_SIZE, "_": int(time.time() * 1000)},
                            headers={
                                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36",
                                "Accept": "application/json, text/plain, */*",
                                "Referer": "https://draw.ar-lottery01.com/",
                                "Origin": "https://draw.ar-lottery01.com",
                            },
                        )
                        response.raise_for_status()
                        payload = response.json()
                        records = unwrap(payload)
                        if records:
                            return records
                        # Empty payloads can be transient or a changed wrapper.
                        last_error = ValueError("empty or unrecognized history response")
                    except Exception as exc:
                        last_error = exc
                    if attempt < 2:
                        await asyncio.sleep(0.4 * (attempt + 1))
                raise last_error or ValueError("history page returned no records")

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
    try:
        rows, storage = database_history(fresh_rows)
        # Keep the database/API analysis window bounded. The full query result
        # can grow over time; walk-forward ML on an unbounded archive stalls
        # every admin and public dashboard request. Latest 500 is the shared
        # product contract and is sufficient for the current model features.
        rows = rows[:500]
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"History database unavailable: {type(exc).__name__}. Check DATABASE_URL.",
        )
    if not rows:
        detail = "; ".join(errors[:3]) or "no recognized records"
        raise HTTPException(status_code=502, detail=f"History source unavailable: {detail}")
    result = (rows, len(items), errors, storage)
    _HISTORY_CACHE["value"] = result
    _HISTORY_CACHE["at"] = time.monotonic()
    return result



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
    schema = """
        CREATE TABLE IF NOT EXISTS wingo_admin_settings (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            python_refresh_seconds INTEGER NOT NULL DEFAULT 30,
            history_refresh_seconds INTEGER NOT NULL DEFAULT 10,
            judge_min_tests INTEGER NOT NULL DEFAULT 20,
            require_ai_agreement BOOLEAN NOT NULL DEFAULT TRUE,
            require_ml_support BOOLEAN NOT NULL DEFAULT TRUE,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
    """
    query = "SELECT python_refresh_seconds, history_refresh_seconds, judge_min_tests, require_ai_agreement, require_ml_support FROM wingo_admin_settings WHERE id=1"
    if DATABASE_URL:
        with psycopg.connect(DATABASE_URL, connect_timeout=8, row_factory=dict_row) as conn:
            with conn.cursor() as cur:
                cur.execute(schema)
                cur.execute("INSERT INTO wingo_admin_settings (id) VALUES (1) ON CONFLICT (id) DO NOTHING")
                cur.execute(query)
                row = cur.fetchone()
    else:
        import sqlite3
        db_path = os.getenv("WINGO_DB_PATH", os.path.join(os.path.dirname(__file__), "data", "wingo.db"))
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        with sqlite3.connect(db_path, timeout=15) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute(schema.replace("BOOLEAN", "INTEGER").replace("DEFAULT TRUE", "DEFAULT 1").replace("DEFAULT FALSE", "DEFAULT 0").replace("TIMESTAMPTZ", "TEXT").replace("DEFAULT NOW()", "DEFAULT CURRENT_TIMESTAMP"))
            conn.execute("INSERT OR IGNORE INTO wingo_admin_settings (id) VALUES (1)")
            row = conn.execute(query).fetchone()
    return dict(row) if row else dict(DEFAULT_SETTINGS)

@app.get("/api/settings")
def public_settings():
    try:
        return read_admin_settings()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Settings database unavailable: {type(exc).__name__}")

@app.patch("/api/admin/settings")
def update_admin_settings(payload: dict, _: bool = Depends(require_admin)):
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
    if DATABASE_URL:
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
    else:
        import sqlite3
        db_path = os.getenv("WINGO_DB_PATH", os.path.join(os.path.dirname(__file__), "data", "wingo.db"))
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        with sqlite3.connect(db_path, timeout=15) as conn:
            conn.execute("""
                INSERT INTO wingo_admin_settings
                (id, python_refresh_seconds, history_refresh_seconds, judge_min_tests, require_ai_agreement, require_ml_support, updated_at)
                VALUES (1, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(id) DO UPDATE SET
                  python_refresh_seconds=excluded.python_refresh_seconds,
                  history_refresh_seconds=excluded.history_refresh_seconds,
                  judge_min_tests=excluded.judge_min_tests,
                  require_ai_agreement=excluded.require_ai_agreement,
                  require_ml_support=excluded.require_ml_support,
                  updated_at=CURRENT_TIMESTAMP
            """, (updated["python_refresh_seconds"], updated["history_refresh_seconds"], updated["judge_min_tests"], int(updated["require_ai_agreement"]), int(updated["require_ml_support"])))
    return {"saved": True, **updated}

@app.patch("/api/admin/history/{period}")
def admin_edit_result(period: str, payload: dict, _: bool = Depends(require_admin)):
    try:
        number = int(payload.get("number"))
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="number must be an integer from 0 to 9.")
    if number < 0 or number > 9:
        raise HTTPException(status_code=400, detail="number must be an integer from 0 to 9.")
    result = classify(number)
    if DATABASE_URL:
        with psycopg.connect(DATABASE_URL, connect_timeout=8) as conn:
            with conn.cursor() as cur:
                cur.execute("UPDATE wingo_results SET number=%s, color=%s, size=%s, updated_at=NOW() WHERE period=%s", (number, result["color"], result["size"], period))
                changed = cur.rowcount
    else:
        import sqlite3
        db_path = os.getenv("WINGO_DB_PATH", os.path.join(os.path.dirname(__file__), "data", "wingo.db"))
        with sqlite3.connect(db_path, timeout=15) as conn:
            cur = conn.execute("UPDATE wingo_results SET number=?, color=?, size=?, updated_at=CURRENT_TIMESTAMP WHERE period=?", (number, result["color"], result["size"], period))
            changed = cur.rowcount
    if changed == 0:
        raise HTTPException(status_code=404, detail="Period not found in shared history.")
    invalidate_analysis_cache()
    _HISTORY_CACHE["value"] = None
    return {"updated": True, "period": period, **result}

@app.delete("/api/admin/history")
def admin_clear_history(_: bool = Depends(require_admin)):
    if DATABASE_URL:
        with psycopg.connect(DATABASE_URL, connect_timeout=8, row_factory=dict_row) as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE TABLE IF NOT EXISTS wingo_admin_state (id INTEGER PRIMARY KEY CHECK (id=1), cleared_through TEXT)")
                cur.execute("INSERT INTO wingo_admin_state (id, cleared_through) VALUES (1, NULL) ON CONFLICT (id) DO NOTHING")
                cur.execute("SELECT period FROM wingo_results ORDER BY period DESC LIMIT 1")
                latest = cur.fetchone()
                cutoff = latest["period"] if latest else None
                cur.execute("DELETE FROM wingo_results")
                cur.execute("UPDATE wingo_admin_state SET cleared_through=%s WHERE id=1", (cutoff,))
    else:
        import sqlite3
        db_path = os.getenv("WINGO_DB_PATH", os.path.join(os.path.dirname(__file__), "data", "wingo.db"))
        with sqlite3.connect(db_path, timeout=15) as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS wingo_admin_state (id INTEGER PRIMARY KEY CHECK (id=1), cleared_through TEXT)")
            conn.execute("INSERT OR IGNORE INTO wingo_admin_state (id, cleared_through) VALUES (1, NULL)")
            latest = conn.execute("SELECT period FROM wingo_results ORDER BY period DESC LIMIT 1").fetchone()
            cutoff = latest[0] if latest else None
            conn.execute("DELETE FROM wingo_results")
            conn.execute("UPDATE wingo_admin_state SET cleared_through=? WHERE id=1", (cutoff,))
    invalidate_analysis_cache()
    _HISTORY_CACHE["value"] = None
    return {"cleared": True, "cleared_through": cutoff, "message": "History cleared. Newer rounds will be collected automatically."}

@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "wingo-python-analysis",
        "storage": "postgres" if DATABASE_URL else "sqlite_file",
        "history_limit": None,
        "training_history": "all archived settled results",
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
    result = await cached_analysis(rows)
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
        "history": rows[:500],
        **result,
    }


@app.post("/api/judge")
async def judge(payload: dict):
    """Choose one final estimate using four independently scored models."""
    try:
        rows, raw_records, page_errors, storage = await fetch_history()
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"History source unavailable: {type(exc).__name__}")
    requested_period = str(payload.get("period", ""))
    if not rows:
        raise HTTPException(status_code=502, detail="No settled history is available for the judge.")
    # Always judge the latest server snapshot. The browser's separate feed can
    # cross a 30-second draw boundary between its request and this request.
    period = str(rows[0]["period"])
    try:
        settings = read_admin_settings()
    except Exception:
        settings = dict(DEFAULT_SETTINGS)
    result = await cached_analysis(rows)
    final = {}
    model_names = ("ai_1", "ai_2", "ai_3", "ai_4")
    labels_by_key = {
        "color": ("Red", "Green", "Violet"),
        "number": tuple(str(n) for n in range(10)),
        "size": ("Small", "Big"),
    }
    for key in ("color", "number", "size"):
        section = result["models"][key]
        validation = section["walk_forward"]
        tested = int(validation.get("tested", 0))
        baseline = float(validation.get("baseline", 1 / len(labels_by_key[key])))
        metrics = {}
        votes = {}
        for name in model_names:
            item = section[name]
            prediction = str(item.get("prediction", "INSUFFICIENT DATA"))
            accuracy = validation.get(name + "_accuracy")
            hits = validation.get(name + "_hits")
            metrics[name] = {
                "prediction": prediction,
                "accuracy": accuracy,
                "hits": hits,
                "sample_size": item.get("sample_size", len(rows)),
                "training_samples": item.get("training_samples"),
                "training_stage": item.get("training_stage", "history"),
            }
            if prediction in labels_by_key[key]:
                votes.setdefault(prediction, []).append(name)

        valid_models = [name for name in model_names if metrics[name]["prediction"] in labels_by_key[key]]
        best_acc = max((float(metrics[name]["accuracy"]) for name in valid_models if metrics[name]["accuracy"] is not None), default=None)
        groups = {label: [name for name in valid_models if metrics[name]["prediction"] == label] for label in labels_by_key[key]}
        groups = {label: names for label, names in groups.items() if names}

        # Decision policy:
        # 2+ votes for one label => consensus wins (including 2-2 handled by accuracy).
        # If all four disagree, use the best walk-forward model; if validation has
        # not started yet, use its own model score and clearly mark it unvalidated.
        ranked_by_accuracy = sorted(
            [name for name in valid_models if metrics[name]["accuracy"] is not None],
            key=lambda name: (float(metrics[name]["accuracy"]), name == "ai_4"),
            reverse=True,
        )
        def model_score(name):
            scores = section[name].get("scores") or {}
            pred = metrics[name]["prediction"]
            try:
                return float(scores.get(pred, 0.0))
            except (TypeError, ValueError):
                return 0.0
        ranked_by_score = sorted(valid_models, key=lambda name: (model_score(name), name == "ai_4"), reverse=True)

        selected_model = None
        selected_models = []
        if not valid_models:
            chosen = "INSUFFICIENT DATA"
            method = "Models have not produced a valid category result yet."
            support = 0
            confidence = "Insufficient model data"
        elif sum(1 for names in groups.values() if len(names) >= 2) == 1:
            chosen, supporters = next((label, names) for label, names in groups.items() if len(names) >= 2)
            selected_models = supporters
            support = len(supporters)
            method = f"{support}/{len(valid_models)} AI models agree; consensus selected."
            confidence = "Historical validation available" if tested else "Provisional · validation not measured"
        elif sum(1 for names in groups.values() if len(names) >= 2) >= 2:
            # A 2-2 split: let the historically stronger agreeing group decide.
            camp_scores = []
            for label, names in groups.items():
                if len(names) < 2:
                    continue
                accuracy_values = [metrics[name]["accuracy"] for name in names if metrics[name]["accuracy"] is not None]
                camp_scores.append((sum(accuracy_values) / len(accuracy_values) if accuracy_values else None, label, names))
            if any(item[0] is not None for item in camp_scores):
                chosen, supporters = max(camp_scores, key=lambda item: (item[0] if item[0] is not None else -1, item[1]))[1:]
                selected_models = supporters
                method = "2-2 split resolved by the higher average walk-forward accuracy of the agreeing group."
                confidence = "Historical accuracy tie-break"
            else:
                chosen, supporters = max(camp_scores, key=lambda item: (sum(model_score(n) for n in item[2]) / max(1, len(item[2])), item[1]))[1:]
                selected_models = supporters
                method = "2-2 split resolved by the stronger combined model score; walk-forward accuracy is not measured yet."
                confidence = "Provisional · not validated"
            support = len(supporters)
        else:
            # No consensus (e.g. all four different, or a 1-1-1-1 split):
            # never return NO CLEAR SIGNAL; select the most accurate individual AI.
            if ranked_by_accuracy:
                selected_model = ranked_by_accuracy[0]
                method = "No model consensus; selected the AI with the highest tested walk-forward accuracy."
                confidence = "Historical accuracy ranking"
            else:
                selected_model = ranked_by_score[0]
                method = "No model consensus and no walk-forward tests yet; selected the strongest model score provisionally."
                confidence = "Provisional · accuracy not measured"
            chosen = metrics[selected_model]["prediction"]
            selected_models = [selected_model]
            support = 1

        chosen_accuracies = [metrics[name]["accuracy"] for name in selected_models if metrics[name]["accuracy"] is not None]
        chosen_accuracy = max(chosen_accuracies) if chosen_accuracies else None
        historical_miss_rate = round((1 - float(chosen_accuracy)) * 100, 1) if chosen_accuracy is not None else None
        final[key] = {
            "prediction": chosen,
            "method": method,
            "supporting_models": support,
            "selected_model": selected_model,
            "selected_models": selected_models,
            "valid_models": len(valid_models),
            "historical_accuracy": round(float(chosen_accuracy), 4) if chosen_accuracy is not None else None,
            "historical_miss_rate_percent": historical_miss_rate,
            "risk_note": ("Historical walk-forward miss rate only; not a real-world loss probability." if historical_miss_rate is not None else "No tested accuracy yet; risk cannot be estimated from validation."),
            "confidence": confidence,
            "walk_forward_tests": tested,
            "best_walk_forward_accuracy": round(best_acc, 4) if best_acc is not None else None,
            "baseline": baseline,
            "models": metrics,
            "reason": (
                f"{support}/{len(valid_models)} available AI models support {chosen}. "
                f"{method}. Tests: {tested}; best historical accuracy: "
                f"{round(best_acc * 100, 1) if best_acc is not None else 'not measured'}% vs baseline {round(baseline * 100, 1)}%."
            ),
        }
    return {
        "latest_period": period,
        "target_period": str(int(period) + 1) if period.isdigit() else "NEXT-" + period,
        "final": final,
        "records_used": len(rows),
        "records_received_from_pages": raw_records,
        "pages_requested": MAX_PAGES,
        "page_errors": page_errors,
        "storage": storage,
        "judge": "Consensus + Best Historical Accuracy Judge",
        "settings": settings,
        "disclaimer": "Experimental statistical estimate only. Historical accuracy does not guarantee future outcomes; WinGo may be random.",
    }
