# Investing Cloud Version Blueprint

## File: `app.py`

```python
from __future__ import annotations

import json
import os
import smtplib
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from email.mime.text import MIMEText
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse
import yfinance as yf

APP_NAME = "Investing Dashboard Cloud"
RECIPIENT_EMAIL = os.getenv("RECIPIENT_EMAIL", "")
SENDER_EMAIL = os.getenv("SENDER_EMAIL", "")
SMTP_HOST = os.getenv("SMTP_HOST", "")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_USERNAME = os.getenv("SMTP_USERNAME", "")
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "")
TRADINGVIEW_SECRET = os.getenv("TRADINGVIEW_SECRET", "")

CSP_NAMES = ["NVDA", "AMD", "NBIS", "CRWV", "CRDO", "HOOD", "PLTR"]
# Update these later when you have the annual lists.
STREET_OVERLAY = {
    "NVDA": {"gs": True, "jpm": True, "bofa": True},
    "AMD": {"gs": True, "jpm": True, "bofa": False},
    "NBIS": {"gs": False, "jpm": False, "bofa": False},
    "CRWV": {"gs": False, "jpm": False, "bofa": False},
    "CRDO": {"gs": False, "jpm": False, "bofa": False},
    "HOOD": {"gs": False, "jpm": False, "bofa": False},
    "PLTR": {"gs": False, "jpm": False, "bofa": False},
}

app = FastAPI(title=APP_NAME)

# In-memory latest values from TradingView alerts.
# For production persistence, swap this for Render KV / Postgres.
LATEST_ALERTS: dict[str, dict[str, Any]] = {}


@dataclass
class Snapshot:
    es_pct: float
    nq_pct: float
    vix_level: float
    vix_pct: float
    ten_y: float
    ten_y_bps: float
    hyg_pct: float
    lqd_pct: float
    gold_pct: float
    spy_rv20: float


@dataclass
class Dashboard:
    generated_at_utc: str
    futures_regime: str
    volatility_regime: str
    systemic_regime: str
    trend_regime: str
    final_regime: str
    positioning: str
    yield_curve_signal: str
    credit_signal: str
    gold_equity_signal: str
    action_table: dict[str, str]
    csp_panel: dict[str, str]
    street_overlay: dict[str, str]
    snapshot: dict[str, float]
    notes: list[str]


def _icon(sig: str) -> str:
    return {"GREEN": "🟢", "YELLOW": "🟡", "RED": "🔴"}[sig]


def _classify(avg: float) -> str:
    if avg >= 0.35:
        return "GREEN"
    if avg <= -0.35:
        return "RED"
    return "YELLOW"


def _score(sig: str) -> int:
    return {"GREEN": 1, "YELLOW": 0, "RED": -1}[sig]


def _ema(series, span: int):
    return series.ewm(span=span, adjust=False).mean()


def _sma(series, window: int):
    return series.rolling(window=window).mean()


def _realized_vol_20d(close):
    rets = close.pct_change().dropna()
    if len(rets) < 20:
        return 0.0
    return float(rets.tail(20).std() * (252 ** 0.5) * 100.0)


def _fetch_daily(symbol: str, period: str = "1y"):
    df = yf.Ticker(symbol).history(period=period, interval="1d", auto_adjust=False)
    if df.empty:
        raise RuntimeError(f"No data for {symbol}")
    return df.dropna()


def _daily_pct(df) -> tuple[float, float]:
    last = float(df["Close"].iloc[-1])
    prev = float(df["Close"].iloc[-2])
    pct = ((last - prev) / prev) * 100.0
    return last, pct


def _get_intraday_pct_from_alert_or_yf(symbol_key: str, yf_symbol: str) -> float:
    if symbol_key in LATEST_ALERTS and isinstance(LATEST_ALERTS[symbol_key].get("pct"), (int, float)):
        return float(LATEST_ALERTS[symbol_key]["pct"])
    df = yf.Ticker(yf_symbol).history(period="1d", interval="5m", auto_adjust=False, prepost=True)
    if len(df) < 2:
        raise RuntimeError(f"No intraday data for {yf_symbol}")
    last = float(df["Close"].iloc[-1])
    prev = float(df["Close"].iloc[-2])
    return ((last - prev) / prev) * 100.0


def build_snapshot() -> Snapshot:
    es_pct = _get_intraday_pct_from_alert_or_yf("ES", "ES=F")
    nq_pct = _get_intraday_pct_from_alert_or_yf("NQ", "NQ=F")

    vix_df = _fetch_daily("^VIX", period="6mo")
    tnx_df = _fetch_daily("^TNX", period="6mo")
    hyg_df = _fetch_daily("HYG", period="6mo")
    lqd_df = _fetch_daily("LQD", period="6mo")
    gold_df = _fetch_daily("GC=F", period="6mo")
    spy_df = _fetch_daily("SPY", period="1y")

    vix_level, vix_pct = _daily_pct(vix_df)
    ten_y_x10, ten_y_pct = _daily_pct(tnx_df)
    ten_y = ten_y_x10 / 10.0
    ten_y_bps = ten_y_pct * ten_y / 100.0 * 100.0
    _, hyg_pct = _daily_pct(hyg_df)
    _, lqd_pct = _daily_pct(lqd_df)
    _, gold_pct = _daily_pct(gold_df)
    rv20 = _realized_vol_20d(spy_df["Close"])

    return Snapshot(
        es_pct=es_pct,
        nq_pct=nq_pct,
        vix_level=vix_level,
        vix_pct=vix_pct,
        ten_y=ten_y,
        ten_y_bps=ten_y_bps,
        hyg_pct=hyg_pct,
        lqd_pct=lqd_pct,
        gold_pct=gold_pct,
        spy_rv20=rv20,
    )


def compute_trend_regime() -> tuple[str, list[str]]:
    notes = []
    scores = []
    for symbol in ["SPY", "QQQ", "IWM"]:
        df = _fetch_daily(symbol, period="1y")
        close = df["Close"]
        e5 = _ema(close, 5).iloc[-1]
        e8 = _ema(close, 8).iloc[-1]
        e9 = _ema(close, 9).iloc[-1]
        e21 = _ema(close, 21).iloc[-1]
        s20 = _sma(close, 20).iloc[-1]
        s50 = _sma(close, 50).iloc[-1]
        s200 = _sma(close, 200).iloc[-1]
        px = float(close.iloc[-1])
        pairs = [
            1 if e5 > e8 else -1,
            1 if e9 > e21 else -1,
            1 if s20 > s50 else -1,
            1 if s50 > s200 else -1,
            1 if px > s20 else -1,
            1 if px > s50 else -1,
            1 if px > s200 else -1,
        ]
        avg = sum(pairs) / len(pairs)
        scores.append(avg)
        notes.append(f"{symbol} pairs={pairs}")
    regime = _classify(sum(scores) / len(scores))
    return regime, notes


def compute_dashboard() -> Dashboard:
    s = build_snapshot()
    notes: list[str] = []

    # Futures / short-term tape
    if s.es_pct > 0.4 and s.nq_pct > 0.4:
        futures = "GREEN"
    elif s.es_pct < -0.7 or s.nq_pct < -0.9:
        futures = "RED"
    else:
        futures = "YELLOW"

    # Volatility
    vol_parts = []
    if s.vix_level < 18:
        vol_parts.append(1)
    elif s.vix_level > 25:
        vol_parts.append(-1)
    else:
        vol_parts.append(0)
    if s.vix_pct < -5:
        vol_parts.append(1)
    elif s.vix_pct > 8:
        vol_parts.append(-1)
    else:
        vol_parts.append(0)
    if s.spy_rv20 < 18:
        vol_parts.append(1)
    elif s.spy_rv20 > 28:
        vol_parts.append(-1)
    else:
        vol_parts.append(0)
    volatility = _classify(sum(vol_parts) / len(vol_parts))

    # Systemic risk
    sys_parts = []
    if s.hyg_pct > 0.25:
        sys_parts.append(1)
    elif s.hyg_pct < -0.5:
        sys_parts.append(-1)
    else:
        sys_parts.append(0)
    if s.lqd_pct > 0.15:
        sys_parts.append(1)
    elif s.lqd_pct < -0.3:
        sys_parts.append(-1)
    else:
        sys_parts.append(0)
    if s.gold_pct > 1.0 and s.es_pct > 0.4:
        sys_parts.append(-1)
    elif s.gold_pct < 0 and s.es_pct > 0.4:
        sys_parts.append(1)
    else:
        sys_parts.append(0)
    systemic = _classify(sum(sys_parts) / len(sys_parts))

    trend_regime, trend_notes = compute_trend_regime()
    notes.extend(trend_notes)

    weighted = (
        0.35 * _score(futures)
        + 0.25 * _score(volatility)
        + 0.25 * _score(systemic)
        + 0.15 * _score(trend_regime)
    )
    final_regime = _classify(weighted)

    # Yield / credit / gold dedicated panels
    if s.ten_y_bps < -3:
        yield_curve_signal = "GREEN"
    elif s.ten_y_bps > 5:
        yield_curve_signal = "RED"
    else:
        yield_curve_signal = "YELLOW"

    if s.hyg_pct > 0.25 and s.lqd_pct >= 0:
        credit_signal = "GREEN"
    elif s.hyg_pct < -0.5:
        credit_signal = "RED"
    else:
        credit_signal = "YELLOW"

    if s.gold_pct > 1.0 and s.es_pct > 0.4:
        gold_equity_signal = "YELLOW"
    elif s.gold_pct < 0 and s.es_pct > 0.4:
        gold_equity_signal = "GREEN"
    else:
        gold_equity_signal = "YELLOW"

    if final_regime == "GREEN":
        positioning = "SELL CSPs, but not max size if gold or VIX disagree."
        action_table = {
            "SELL": "NVDA AMD CRDO PLTR",
            "SELL_SMALL": "HOOD",
            "WAIT": "NBIS CRWV",
            "ROLL": "existing tested positions only",
            "SIZE": "0.5x to 0.75x",
        }
    elif final_regime == "YELLOW":
        positioning = "Selective CSP only; stay wider and smaller."
        action_table = {
            "SELL": "NVDA AMD",
            "SELL_SMALL": "CRDO HOOD PLTR",
            "WAIT": "NBIS CRWV",
            "ROLL": "manage winners / avoid stacking",
            "SIZE": "0.25x to 0.5x",
        }
    else:
        positioning = "No new risk; defend and roll only."
        action_table = {
            "SELL": "-",
            "SELL_SMALL": "-",
            "WAIT": "all new CSP risk",
            "ROLL": "roll only / defend existing",
            "SIZE": "0x to 0.25x",
        }

    csp_panel: dict[str, str] = {}
    street_overlay: dict[str, str] = {}
    for name in CSP_NAMES:
        sponsor_count = sum(1 for v in STREET_OVERLAY.get(name, {}).values() if v)
        street_overlay[name] = f"{sponsor_count}/3"
        if final_regime == "GREEN":
            if sponsor_count >= 2:
                csp_panel[name] = "GREEN"
            elif sponsor_count == 1:
                csp_panel[name] = "YELLOW"
            else:
                csp_panel[name] = "RED" if name in {"NBIS", "CRWV"} else "YELLOW"
        elif final_regime == "YELLOW":
            if sponsor_count >= 2 and name in {"NVDA", "AMD"}:
                csp_panel[name] = "GREEN"
            elif sponsor_count >= 1:
                csp_panel[name] = "YELLOW"
            else:
                csp_panel[name] = "RED" if name in {"NBIS", "CRWV"} else "YELLOW"
        else:
            csp_panel[name] = "RED"

    return Dashboard(
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        futures_regime=futures,
        volatility_regime=volatility,
        systemic_regime=systemic,
        trend_regime=trend_regime,
        final_regime=final_regime,
        positioning=positioning,
        yield_curve_signal=yield_curve_signal,
        credit_signal=credit_signal,
        gold_equity_signal=gold_equity_signal,
        action_table=action_table,
        csp_panel=csp_panel,
        street_overlay=street_overlay,
        snapshot=asdict(s),
        notes=notes,
    )


def render_email(d: Dashboard) -> str:
    lines = []
    lines.append(f"Investing Dashboard — {d.generated_at_utc}")
    lines.append("")
    lines.append(f"Futures Regime: {_icon(d.futures_regime)} {d.futures_regime}")
    lines.append(f"Volatility: {_icon(d.volatility_regime)} {d.volatility_regime}")
    lines.append(f"Systemic: {_icon(d.systemic_regime)} {d.systemic_regime}")
    lines.append(f"Trend: {_icon(d.trend_regime)} {d.trend_regime}")
    lines.append(f"Final: {_icon(d.final_regime)} {d.final_regime}")
    lines.append(f"Positioning: {d.positioning}")
    lines.append("")
    lines.append(
        f"Snapshot: ES {d.snapshot['es_pct']:+.2f}% | NQ {d.snapshot['nq_pct']:+.2f}% | "
        f"VIX {d.snapshot['vix_level']:.2f} ({d.snapshot['vix_pct']:+.2f}%) | "
        f"10Y {d.snapshot['ten_y']:.2f}% ({d.snapshot['ten_y_bps']:+.1f} bps est) | "
        f"HYG {d.snapshot['hyg_pct']:+.2f}% | LQD {d.snapshot['lqd_pct']:+.2f}% | "
        f"Gold {d.snapshot['gold_pct']:+.2f}% | RV20 {d.snapshot['spy_rv20']:.2f}%"
    )
    lines.append("")
    lines.append(f"Yield Curve: {_icon(d.yield_curve_signal)} {d.yield_curve_signal}")
    lines.append(f"Credit: {_icon(d.credit_signal)} {d.credit_signal}")
    lines.append(f"Gold vs Equities: {_icon(d.gold_equity_signal)} {d.gold_equity_signal}")
    lines.append("")
    lines.append("CSP Panel:")
    for name in CSP_NAMES:
        lines.append(f"- {name}: {_icon(d.csp_panel[name])} {d.csp_panel[name]} | Street {d.street_overlay[name]}")
    lines.append("")
    lines.append("Action Table:")
    for k, v in d.action_table.items():
        lines.append(f"- {k}: {v}")
    return "\n".join(lines)


def send_email(subject: str, body: str) -> None:
    if not all([RECIPIENT_EMAIL, SENDER_EMAIL, SMTP_HOST, SMTP_USERNAME, SMTP_PASSWORD]):
        raise RuntimeError("Missing SMTP environment variables")
    msg = MIMEText(body)
    msg["Subject"] = subject
    msg["From"] = SENDER_EMAIL
    msg["To"] = RECIPIENT_EMAIL
    with smtplib.SMTP(SMTP_HOST, SMTP_PORT) as server:
        server.starttls()
        server.login(SMTP_USERNAME, SMTP_PASSWORD)
        server.send_message(msg)


@app.get("/")
def root() -> dict[str, str]:
    return {"status": "ok", "app": APP_NAME}


@app.get("/dashboard")
def get_dashboard() -> JSONResponse:
    dashboard = compute_dashboard()
    return JSONResponse(content=asdict(dashboard))


@app.post("/run-dashboard")
def run_dashboard() -> PlainTextResponse:
    dashboard = compute_dashboard()
    body = render_email(dashboard)
    send_email(f"Investing Dashboard — {dashboard.final_regime}", body)
    return PlainTextResponse("sent")


@app.post("/tv-webhook")
async def tradingview_webhook(request: Request) -> JSONResponse:
    payload = await request.json()
    if TRADINGVIEW_SECRET:
        if payload.get("secret") != TRADINGVIEW_SECRET:
            raise HTTPException(status_code=403, detail="bad secret")
    symbol = str(payload.get("symbol", "")).upper().strip()
    if not symbol:
        raise HTTPException(status_code=400, detail="missing symbol")
    LATEST_ALERTS[symbol] = {
        "pct": float(payload.get("pct", 0.0)),
        "value": payload.get("value"),
        "ts": datetime.now(timezone.utc).isoformat(),
        "raw": payload,
    }
    return JSONResponse({"ok": True, "stored": symbol})
```

## File: `requirements.txt`

```txt
fastapi==0.115.0
uvicorn[standard]==0.30.6
yfinance==0.2.54
pandas==2.2.3
```

## File: `render.yaml`

```yaml
services:
  - type: web
    name: investing-dashboard-web
    runtime: python
    plan: starter
    buildCommand: pip install -r requirements.txt
    startCommand: uvicorn app:app --host 0.0.0.0 --port $PORT
    healthCheckPath: /
    envVars:
      - key: RECIPIENT_EMAIL
        sync: false
      - key: SENDER_EMAIL
        sync: false
      - key: SMTP_HOST
        sync: false
      - key: SMTP_PORT
        value: "587"
      - key: SMTP_USERNAME
        sync: false
      - key: SMTP_PASSWORD
        sync: false
      - key: TRADINGVIEW_SECRET
        sync: false

  - type: cron
    name: investing-dashboard-0830
    runtime: python
    plan: starter
    schedule: "30 8 * * *"
    buildCommand: pip install -r requirements.txt
    startCommand: python -c "import urllib.request; urllib.request.urlopen('https://investing-dashboard-web.onrender.com/run-dashboard').read()"

  - type: cron
    name: investing-dashboard-1230
    runtime: python
    plan: starter
    schedule: "30 12 * * *"
    buildCommand: pip install -r requirements.txt
    startCommand: python -c "import urllib.request; urllib.request.urlopen('https://investing-dashboard-web.onrender.com/run-dashboard').read()"

  - type: cron
    name: investing-dashboard-1530
    runtime: python
    plan: starter
    schedule: "30 15 * * *"
    buildCommand: pip install -r requirements.txt
    startCommand: python -c "import urllib.request; urllib.request.urlopen('https://investing-dashboard-web.onrender.com/run-dashboard').read()"
```

## File: `tradingview_webhook_examples.md`

````md
Use one TradingView alert per symbol and send JSON to:

`https://YOUR-APP.onrender.com/tv-webhook`

### ES example
```json
{
  "secret": "YOUR_SECRET",
  "symbol": "ES",
  "pct": {{change_percent}},
  "value": {{close}}
}
````

### NQ example

```json
{
  "secret": "YOUR_SECRET",
  "symbol": "NQ",
  "pct": {{change_percent}},
  "value": {{close}}
}
```

You can create similar alerts for VIX, US10Y, HYG, and XAUUSD later if you want TradingView to become the source of truth for more fields than just ES/NQ.

````

## File: `README.md`

```md
# Deploy steps

1. Put these files in a GitHub repo.
2. In Render, create a Blueprint from `render.yaml`.
3. Fill the secret env vars.
4. Replace `https://investing-dashboard-web.onrender.com` in `render.yaml` with your actual Render URL if the generated service name differs.
5. Create TradingView alerts for ES and NQ first.
6. Test:
   - `GET /dashboard`
   - `POST /run-dashboard`
   - `POST /tv-webhook`

# Notes
- This version avoids PowerShell and WSL for day-to-day use.
- Render cron jobs handle the 8:30 / 12:30 / 3:30 runs.
- TradingView webhooks update the tape inputs.
- yfinance still supplies daily macro context in v1.
- Later upgrades:
  - Persist latest alert state in Redis / Postgres
  - Add GS / JPM / BofA list refresh job
  - Replace SMTP with Resend / SendGrid
  - Add ticker-specific MA scoring for each CSP name
````

