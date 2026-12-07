import asyncio
import os
from datetime import datetime, timezone
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
import httpx
from backend.engine import analyze, classify

HISTORY_URL = os.getenv(
    "WINGO_HISTORY_URL",
    "https://draw.ar-lottery01.com/WinGo/WinGo_30S/GetHistoryIssuePage.json",
)
HISTORY_URL_1M = os.getenv(
    "WINGO_HISTORY_URL_1M",
    "https://draw.ar-lottery01.com/WinGo/WinGo_1M/GetHistoryIssuePage.json",
)
PAGE_SIZE = int(os.getenv("WINGO_HISTORY_PAGE_SIZE", "100"))
MAX_PAGES = int(os.getenv("WINGO_HISTORY_MAX_PAGES", "10"))

app = FastAPI(title="Wingo Python Analysis API", version="1.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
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


async def fetch_history(interval="30s"):
    history_url = HISTORY_URL_1M if interval == "1m" else HISTORY_URL
    timeout = httpx.Timeout(20.0, connect=10.0)
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
        async def fetch_page(page):
            response = await client.get(
                history_url,
                params={"pageNo": page, "pageSize": PAGE_SIZE},
                headers={"User-Agent": "Mozilla/5.0 WingoResearchDashboard/1.1"},
            )
            response.raise_for_status()
            return unwrap(response.json())

        pages = await asyncio.gather(
            *(fetch_page(page) for page in range(1, MAX_PAGES + 1)),
            return_exceptions=True,
        )
    items = []
    errors = []
    for page_number, page in enumerate(pages, start=1):
        if isinstance(page, Exception):
            errors.append(f"page {page_number}: {type(page).__name__}")
            continue
        items.extend(page)
    rows = normalize(items)
    if not rows:
        detail = "; ".join(errors[:3]) or "no recognized records"
        raise HTTPException(status_code=502, detail=f"History source unavailable: {detail}")
    return rows[:100], len(items), errors


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "wingo-python-analysis",
        "time": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/api/analysis")
async def analysis(interval: str = Query(default="30s", regex="^(30s|1m)$")):
    try:
        rows, raw_records, page_errors = await fetch_history(interval)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Public history source unavailable: {type(exc).__name__}",
        )
    result = analyze(rows)
    return {
        "interval": interval,
        "latest_period": rows[0]["period"],
        "latest_result": rows[0],
        "received_at": datetime.now(timezone.utc).isoformat(),
        "records_received_from_pages": raw_records,
        "records_used": len(rows),
        "pages_requested": MAX_PAGES,
        "page_errors": page_errors,
        "history": rows,
        **result,
    }


@app.post("/api/judge")
async def judge(payload: dict):
    """AI-3 checks Assessment and Agent against Python ML evidence."""
    try:
        rows, raw_records, page_errors = await fetch_history()
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"History source unavailable: {type(exc).__name__}")
    period = str(payload.get("period", ""))
    if not rows or period != rows[0]["period"]:
        raise HTTPException(status_code=409, detail="History changed; refresh estimates for the latest settled period.")
    candidates = payload.get("candidates") or {}
    result = analyze(rows)
    final = {}
    for key in ("color", "number", "size"):
        pair = candidates.get(key) or {}
        assessment, agent = str(pair.get("assessment", "")), str(pair.get("agent", ""))
        model = result["models"][key]
        rf, extra = str(model["ai_2"]["prediction"]), str(model["ai_3"]["prediction"])
        test = model["walk_forward"]
        best = max(test.get("ai_1_accuracy", 0), test.get("ai_2_accuracy", 0), test.get("ai_3_accuracy", 0))
        enough = test.get("tested", 0) >= 20 and best > test.get("baseline", 1)
        agreement = bool(assessment) and assessment == agent
        ml_support = assessment in (rf, extra)
        approved = agreement and ml_support and enough
        reasons = []
        if not agreement: reasons.append("Assessment and Agent disagree")
        if not ml_support: reasons.append("Python ML models do not support the shared pick")
        if not enough: reasons.append("insufficient walk-forward evidence above baseline")
        final[key] = {
            "prediction": assessment if approved else "NO CLEAR SIGNAL",
            "assessment": assessment or "—", "agent": agent or "—",
            "random_forest": rf, "extra_trees": extra,
            "agreement": agreement, "ml_support": ml_support,
            "walk_forward_tests": test.get("tested", 0),
            "best_walk_forward_accuracy": best, "baseline": test.get("baseline", 0),
            "reason": "Both AIs agree, Python ML supports it and validation clears baseline." if approved else "Judge blocked: " + "; ".join(reasons),
        }
    return {"latest_period": period, "final": final, "records_used": len(rows),
            "records_received_from_pages": raw_records, "pages_requested": MAX_PAGES,
            "page_errors": page_errors, "judge": "AI-3 Python Judge",
            "disclaimer": "Experimental analysis only; no result is guaranteed."}
