import os
import math
import time
import smtplib
from email.mime.text import MIMEText
from datetime import datetime, timedelta, timezone
import yfinance as yf
import requests
from google import genai

# 1. Curated Universe of ~100 Established, Option-Liquid Blue Chips (S&P 100 / Nasdaq Leaders)
BLUE_CHIPS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA", "AVGO", "JPM", "WMT",
    "LLY", "V", "UNH", "XOM", "MA", "ORCL", "COST", "HD", "PG", "JNJ",
    "BAC", "NFLX", "CRM", "ABBV", "CVX", "KO", "AMD", "MRK", "PEP", "ADBE",
    "TMO", "LIN", "ACN", "MCD", "CSCO", "ABT", "WFC", "DHR", "QCOM", "TXN",
    "INTU", "AMGN", "PM", "ISRG", "IBM", "GE", "CAT", "NOW", "UBER", "SPGI",
    "GS", "RTX", "INTC", "AMAT", "LRCX", "MU", "HON", "BKNG", "LOW", "UNP",
    "T", "VZ", "NEE", "BLK", "SYK", "PFE", "C", "SCHW", "DE", "ELV",
    "TJX", "VRTX", "REGN", "BSX", "ADI", "KLAC", "PANW", "CRWD", "SNPS", "CDNS",
    "MDLZ", "GILD", "CB", "MRSH", "SO", "DUK", "PLD", "CME", "ICE", "CL",
    "MO", "BMY", "SLB", "EOG", "NKE", "SBUX", "TGT", "F", "GM", "DAL"
]

# Screening Thresholds
MIN_DROP_PCT = -3.0          # Stock must be down at least 3.0%
MIN_DTE = 10                 # Minimum Days to Expiration
MAX_DTE = 30                 # Maximum Days to Expiration
TARGET_DELTA = -0.20         # Target Put Delta (~ -0.20)
RISK_FREE_RATE = 0.0425      # ~4.25% annualized risk-free rate for Black-Scholes
MIN_OPTION_OI = 5000         # Minimum total Open Interest across target DTE chain
MAX_ATM_SPREAD_PCT = 0.08    # Max 8% bid-ask spread on ATM strike

def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def calc_put_delta(S, K, T, r, sigma):
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return 0.0
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    return norm_cdf(d1) - 1.0

def select_target_expiration(expirations):
    today = datetime.now(timezone.utc).date()
    valid_exps = []
    for exp_str in expirations:
        exp_date = datetime.strptime(exp_str, "%Y-%m-%d").date()
        dte = (exp_date - today).days
        if MIN_DTE <= dte <= MAX_DTE:
            valid_exps.append((abs(dte - 21), dte, exp_str))
    if not valid_exps:
        return None, None
    valid_exps.sort(key=lambda x: x[0])
    return valid_exps[0][2], valid_exps[0][1]

def find_target_delta_put(puts, curr_price, dte):
    T = max(dte, 1) / 365.0
    best_row = None
    best_diff = float("inf")

    for _, row in puts.iterrows():
        strike = float(row.get("strike") or 0)
        iv = float(row.get("impliedVolatility") or 0)
        bid = float(row.get("bid") or 0)
        ask = float(row.get("ask") or 0)

        if strike <= 0 or strike > curr_price * 1.02 or iv <= 0.01 or ask <= 0:
            continue

        delta = calc_put_delta(curr_price, strike, T, RISK_FREE_RATE, iv)
        diff = abs(delta - TARGET_DELTA)
        if diff < best_diff:
            best_diff = diff
            mid = (bid + ask) / 2.0 if bid > 0 else ask
            contract_credit = mid * 100.0
            collateral = strike * 100.0
            premium_yield = (mid / strike) * 100.0
            ann_yield = premium_yield * (365.0 / max(dte, 1))
            best_row = {
                "strike": strike,
                "delta": round(delta, 3),
                "bid": bid,
                "ask": ask,
                "mid": round(mid, 2),
                "contract_credit": round(contract_credit, 2),
                "collateral": round(collateral, 2),
                "iv_pct": round(iv * 100.0, 1),
                "premium_yield_pct": round(premium_yield, 2),
                "ann_yield_pct": round(ann_yield, 1),
                "oi": int(row.get("openInterest") or 0)
            }
    return best_row

def get_beaten_down_liquid_stocks():
    candidates = []
    data = yf.download(BLUE_CHIPS, period="5d", interval="1d", group_by="ticker", progress=False)

    for ticker in BLUE_CHIPS:
        try:
            df = data[ticker].dropna()
            if len(df) < 2:
                continue

            prev_close = float(df["Close"].iloc[-2])
            curr_price = float(df["Close"].iloc[-1])
            pct_change = ((curr_price - prev_close) / prev_close) * 100

            if pct_change > MIN_DROP_PCT:
                continue

            tk = yf.Ticker(ticker)
            expirations = tk.options
            if not expirations:
                continue

            target_exp, dte = select_target_expiration(expirations)
            if not target_exp:
                continue

            chain = tk.option_chain(target_exp)
            puts = chain.puts
            calls = chain.calls

            total_oi = int(puts["openInterest"].fillna(0).sum() + calls["openInterest"].fillna(0).sum())
            total_vol = int(puts["volume"].fillna(0).sum() + calls["volume"].fillna(0).sum())

            if total_oi < MIN_OPTION_OI:
                continue

            puts_copy = puts.copy()
            puts_copy["dist"] = (puts_copy["strike"] - curr_price).abs()
            atm_put = puts_copy.sort_values("dist").iloc[0]
            bid = float(atm_put["bid"] or 0)
            ask = float(atm_put["ask"] or 0)
            mid = (bid + ask) / 2 if (bid + ask) > 0 else 0
            spread_pct = ((ask - bid) / mid) if mid > 0 else 1.0

            if spread_pct <= MAX_ATM_SPREAD_PCT or total_vol >= 2000:
                delta_put = find_target_delta_put(puts, curr_price, dte)
                candidates.append({
                    "ticker": ticker,
                    "price": round(curr_price, 2),
                    "pct_change": round(pct_change, 2),
                    "exp": target_exp,
                    "dte": dte,
                    "total_oi": total_oi,
                    "total_vol": total_vol,
                    "delta_put": delta_put
                })
        except Exception:
            continue

    candidates.sort(key=lambda x: x["pct_change"])
    return candidates[:12]

def fetch_recent_news(ticker, finnhub_key):
    now = datetime.now(timezone.utc)
    yesterday = now - timedelta(hours=28)
    url = "https://" + "finnhub" + "." + "io/api/v1/company-news"
    params = {
        "symbol": ticker,
        "from": yesterday.strftime("%Y-%m-%d"),
        "to": now.strftime("%Y-%m-%d"),
        "token": finnhub_key
    }
    try:
        resp = requests.get(url, params=params, timeout=10)
        if resp.status_code != 200:
            return []
        articles = resp.json()
        if not isinstance(articles, list):
            return []
        return [f"- {a.get('headline', '')}: {a.get('summary', '')[:180]}" for a in articles[:8]]
    except Exception:
        return []

def get_available_gemini_models(client):
    preferred = [
        "gemini-3.5-flash-lite",
        "gemini-helium",
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash",
        "gemini-3.1-flash-lite",
    ]
    discovered = []
    try:
        for m in client.models.list():
            name = (m.name or "").replace("models/", "")
            if name.startswith("gemini-") and not any(
                skip in name for skip in ["tts", "image", "live", "transcribe", "embedding", "nano-banana", "2.5"]
            ):
                discovered.append(name)
    except Exception:
        pass

    ordered = []
    for m in preferred + discovered:
        if m not in ordered:
            ordered.append(m)
    return ordered

def analyze_with_gemini(candidates_with_news, gemini_key):
    client = genai.Client(api_key=gemini_key)

    prompt_blocks = []
    for item in candidates_with_news:
        news_text = "\n".join(item["news"]) if item["news"] else "No recent company-specific headlines found."
        dp = item.get("delta_put")
        if dp:
            put_str = (
                f"~{TARGET_DELTA} Delta Put: ${dp['strike']:.2f} Strike (Delta {dp['delta']}) | "
                f"Bid/Ask: ${dp['bid']:.2f} / ${dp['ask']:.2f} (Mid ${dp['mid']:.2f} = ${dp['contract_credit']:.2f}/contract) | "
                f"Premium Yield: {dp['premium_yield_pct']}% ({dp['ann_yield_pct']}% annualized) | "
                f"IV: {dp['iv_pct']}% | Strike OI: {dp['oi']}"
            )
        else:
            put_str = "~-0.20 Delta Put: Pricing unavailable"

        block = (
            f"TICKER: {item['ticker']} | Price: ${item['price']} ({item['pct_change']}%) | "
            f"Chain ({item['exp']}, {item['dte']} DTE): Total OI={item['total_oi']}, Vol={item['total_vol']}\n"
            f"{put_str}\n"
            f"RECENT NEWS:\n{news_text}"
        )
        prompt_blocks.append(block)

    joined_data = "\n\n---\n\n".join(prompt_blocks)

    prompt = f"""
You are a senior equity & options research analyst screening for cash-secured put / mean-reversion candidates.
Below are liquid blue-chip stocks down at least 5.0% today along with their 10-30 DTE options liquidity, ~-0.20 delta put pricing, option premium yield, and last 24 hours of news headlines.

YOUR TASK:
1. Classify why each stock is dropping:
   - FUNDAMENTAL / COMPANY-SPECIFIC (DISQUALIFY): Earnings miss, lowered guidance, SEC/DOJ probe, product recall, dividend cut, accounting issue, or analyst downgrade due to internal business weakness.
   - EXTERNAL / SYMPATHY / MACRO (KEEP): Sector-wide selloff, sympathy drop from a competitor's news, interest rate/macro data, broad tariff/geopolitical policy, or no negative company news at all.
2. Select the TOP 3 stocks dropping strictly due to EXTERNAL / SYMPATHY factors. (If fewer than 3 qualify, return only the ones that truly qualify).
3. Format the output cleanly in plain text/Markdown for a morning mobile briefing:
   - Rank #1, #2, #3 with Ticker, Current Price, and % Drop.
   - ~-0.20 Delta Put Setup & Yield: Show Expiration Date (DTE), Strike Price, Exact Delta, Bid/Ask & Midpoint ($/share and $/contract credit), Option Premium Yield (% return on collateral for the period + Annualized %), Implied Volatility (IV%), and Chain Liquidity (Total OI & Volume).
   - External Catalyst (1-2 sentences explaining the external driver).
   - Fundamental Check (1 sentence confirming why core company fundamentals are unaffected).

CANDIDATES DATA:
{joined_data}
"""

    models_to_try = get_available_gemini_models(client)
    errors = []

    for model_name in models_to_try:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt
                )
                if response.text:
                    print(f"Report generated using: {model_name}")
                    return response.text
            except Exception as e:
                err_msg = str(e)
                errors.append(f"{model_name}: {err_msg[:80]}")
                if "503" in err_msg or "429" in err_msg:
                    time.sleep(3)
                    continue
                break

    return (
        "All models were unavailable. Raw candidates: "
        + ", ".join([c["ticker"] for c in candidates_with_news])
        + "\n\nDebug log:\n" + "\n".join(errors[:5])
    )

def send_telegram(message):
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        return
    url = "https://" + "api.telegram.org" + f"/bot{token}/sendMessage"
    requests.post(url, json={"chat_id": chat_id, "text": message, "parse_mode": "Markdown"}, timeout=10)

def send_email(message):
    sender = os.environ.get("GMAIL_ADDRESS")
    app_password = os.environ.get("GMAIL_APP_PASSWORD")
    recipient = os.environ.get("RECIPIENT_EMAIL") or sender
    if not sender or not app_password:
        return

    msg = MIMEText(message)
    msg["Subject"] = f"Daily Blue-Chip Options Dip Report - {datetime.now().strftime('%b %d, %Y')}"
    msg["From"] = sender
    msg["To"] = recipient

    smtp_host = "smtp" + "." + "gmail" + "." + "com"
    with smtplib.SMTP_SSL(smtp_host, 465) as server:
        server.login(sender, app_password)
        server.send_message(msg)

def main():
    finnhub_key = os.environ["FINNHUB_API_KEY"]
    gemini_key = os.environ["GEMINI_API_KEY"]

    candidates = get_beaten_down_liquid_stocks()
    if not candidates:
        report = "No blue-chip stocks met the >=5.0% drop and 10-30 DTE options liquidity criteria today."
    else:
        print(f"Found {len(candidates)} beaten-down liquid candidates: {[c['ticker'] for c in candidates]}")
        for c in candidates:
            c["news"] = fetch_recent_news(c["ticker"], finnhub_key)
            time.sleep(0.25)
        report = analyze_with_gemini(candidates, gemini_key)

    print(report)
    send_telegram(report)
    send_email(report)

if __name__ == "__main__":
    main()
