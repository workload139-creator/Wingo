import asyncio
import os
from datetime import datetime, timezone
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import httpx
from backend.engine import analyze, classify

HISTORY_URL = os.getenv(
    "WINGO_HISTORY_URL",
    "https://draw.ar-lottery01.com/WinGo/WinGo_30S/GetHistoryIssuePage.json",
)
PAGE_SIZE = int(os.getenv("WINGO_HISTORY_PAGE_SIZE", "100"))
MAX_PAGES = int(os.getenv("WINGO_HISTORY_MAX_PAGES", "10"))

app = FastAPI(title="Wingo Python Analysis API", version="1.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET"],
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


async def fetch_history():
    timeout = httpx.Timeout(20.0, connect=10.0)
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
        async def fetch_page(page):
            response = await client.get(
                HISTORY_URL,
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
async def analysis():
    try:
        rows, raw_records, page_errors = await fetch_history()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Public history source unavailable: {type(exc).__name__}",
        )
    result = analyze(rows)
    return {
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
