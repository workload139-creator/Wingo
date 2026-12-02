# Wingo Intelligence

WinGo 30-second historical-results research dashboard. The UI is HTML, but prediction calculations now have a separate Python backend.

## Python prediction backend
- FastAPI service in `backend/`.
- AI 1: recency-weighted frequency over the latest 30/100 settled records.
- AI 2: rolling-window distribution plus conditional transition analysis.
- AI 3: combined signal only when both models agree, there are at least 20 walk-forward tests, and the stronger model beats the simple category baseline. Otherwise it returns `NO CLEAR SIGNAL`.
- Each category (Colour, Number 0–9, Big/Small) is tested separately using walk-forward validation.
- The API fetches up to 100 records from the configured public history source. Override with `WINGO_HISTORY_URL`.

## Run locally
```bash
pip install -r requirements.txt
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```
- Health: `/health`
- Analysis: `/api/analysis`
- Interactive API docs: `/docs`

## Deploy API on Render
The `render.yaml` Blueprint defines a Python web service. Create/sync the Blueprint in Render, then wait for the API service to become healthy. The Python dashboard page is `python.html`; enter the deployed API base URL there if the default service URL differs.

## Data-source status
The default public history endpoint is a third-party endpoint, not verified as an official DhaniWin feed:
`https://draw.ar-lottery01.com/WinGo/WinGo_30S/GetHistoryIssuePage.json?pageNo=1&pageSize=100`
Compare its latest period and result with the game page before relying on data. No results are fabricated when the endpoint fails.

## Prediction integrity
Python is the backend language; HTML remains only the presentation layer. These are transparent statistical models, not a trained neural network. A more complex ML model trained on only 100 draws is likely to overfit. Historical frequency, streaks, and transitions do not establish a reliable signal for independent random outcomes. Model scores are not calibrated probabilities or guarantees. Number estimates are especially uncertain (10 possible digits). This project is research display only, not betting advice.
