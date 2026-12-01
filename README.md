# Wingo Intelligence

A static WinGo 30-second historical-results dashboard.

## Current implementation
- Three separate panels: Colour, Number (0–9), and Big/Small.
- Displays settled history separately from experimental next-round estimates.
- Two independent local statistical analyzers: AI Assessment and AI Agent.
- Tracks prediction outcomes locally in the browser after matching a later settled period.
- Refreshes the public history endpoint every 10 seconds.
- No login, betting, wager placement, private-account scraping, or guaranteed predictions.

## Data-source status
The supplied DhaniWin URL is a game page, not a confirmed public JSON API: https://dhaniwin.org/WinGo/WinGo_30S

The dashboard currently tests this third-party public history endpoint: https://draw.ar-lottery01.com/WinGo/WinGo_30S/GetHistoryIssuePage.json?pageNo=1&pageSize=100

This endpoint is **not verified as an official DhaniWin feed**. Check the displayed source status and compare the latest period with DhaniWin before trusting that records match. Browser CORS/network restrictions may prevent direct access. No data is fabricated when the endpoint fails.

## Deploy
This is a static site; publish the repository root (.) with no build command. It can be hosted as a Render Static Site or GitHub Pages.

## Prediction integrity
Historical frequency, streaks, and transitions are descriptive statistics only. They do not establish a reliable signal for an independent random draw. Model ranking scores are not calibrated probabilities or win guarantees. Number predictions have ten possible outcomes and should be treated as particularly uncertain.

The period target is calculated by incrementing the latest numeric period identifier; confirm it against the official game before interpreting it. Source draw timestamps are shown only when supplied. Browser receive time is observation time, not official settlement time.
