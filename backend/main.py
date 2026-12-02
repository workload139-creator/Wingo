import os
from datetime import datetime, timezone
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import httpx
from backend.engine import analyze, classify

HISTORY_URL = os.getenv("WINGO_HISTORY_URL", "https://draw.ar-lottery01.com/WinGo/WinGo_30S/GetHistoryIssuePage.json?pageNo=1&pageSize=100")
app = FastAPI(title="Wingo Python Analysis API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"], allow_headers=["*"])

def unwrap(payload):
    data = payload.get("data", payload) if isinstance(payload, dict) else payload
    if isinstance(data, list): return data
    if isinstance(data, dict):
        for name in ("list", "records", "data", "history", "items"):
            if isinstance(data.get(name), list): return data[name]
    return []

def normalize(items):
    result, seen = [], set()
    for item in items:
        raw = item.get("number", item.get("result", item.get("openNumber", item.get("winNumber"))))
        digits = "".join(ch for ch in str(raw or "") if ch.isdigit())
        period = str(item.get("issueNumber", item.get("period", item.get("issue", item.get("roundId", "")))))
        if not digits or not period or period in seen: continue
        number = int(digits[0])
        if number > 9: continue
        seen.add(period)
        result.append({"period": period, **classify(number),
                       "draw_time": item.get("drawTime", item.get("createTime", item.get("time")))})
    return sorted(result, key=lambda row: row["period"], reverse=True)[:100]

@app.get("/health")
def health():
    return {"status": "ok", "service": "wingo-python-analysis", "time": datetime.now(timezone.utc).isoformat()}

@app.get("/api/analysis")
async def analysis():
    try:
        async with httpx.AsyncClient(timeout=12, follow_redirects=True) as client:
            response = await client.get(HISTORY_URL, headers={"User-Agent": "WingoResearchDashboard/1.0"})
            response.raise_for_status()
            payload = response.json()
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Public history source unavailable: {type(exc).__name__}")
    rows = normalize(unwrap(payload))
    if not rows:
        raise HTTPException(status_code=502, detail="History source returned no recognized settled records")
    return {"latest_period": rows[0]["period"], "latest_result": rows[0],
            "received_at": datetime.now(timezone.utc).isoformat(),
            "history": rows, **analyze(rows)}
