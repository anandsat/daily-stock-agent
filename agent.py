import os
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
    "MDLZ", "GILD", "CB", "MMC", "SO", "DUK", "PLD", "CME", "ICE", "CL",
    "MO", "BMY", "SLB", "EOG", "NKE", "SBUX", "TGT", "F", "GM", "DAL"
]

# Screening Thresholds
MIN_DROP_PCT = -2.0          # Stock must be down at least 2.0%
MIN_OPTION_OI = 5000         # Minimum total Open Interest across near-term chain
MAX_ATM_SPREAD_PCT = 0.08    # Max 8% bid-ask spread on ATM strike


def get_beaten_down_liquid_stocks():
    candidates = []
    # Batch download recent price data for speed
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

            # Check Options Liquidity
            tk = yf.Ticker(ticker)
            expirations = tk.options
            if not expirations:
                continue

            # Inspect nearest expiration (or second nearest if 0DTE)
            target_exp = expirations[1] if len(expirations) > 1 else expirations[0]
            chain = tk.option_chain(target_exp)
            puts = chain.puts
            calls = chain.calls

            total_oi = int(puts["openInterest"].fillna(0).sum() + calls["openInterest"].fillna(0).sum())
            total_vol = int(puts["volume"].fillna(0).sum() + calls["volume"].fillna(0).sum())

            if total_oi < MIN_OPTION_OI:
                continue

            # Check ATM Put Bid-Ask Spread
            puts["dist"] = (puts["strike"] - curr_price).abs()
            atm_put = puts.sort_values("dist").iloc[0]
            bid = float(atm_put["bid"] or 0)
            ask = float(atm_put["ask"] or 0)
            mid = (bid + ask) / 2 if (bid + ask) > 0 else 0
            spread_pct = ((ask - bid) / mid) if mid > 0 else 1.0

            if spread_pct <= MAX_ATM_SPREAD_PCT or total_vol >= 2000:
                candidates.append({
                    "ticker": ticker,
                    "price": round(curr_price, 2),
                    "pct_change": round(pct_change, 2),
                    "exp": target_exp,
                    "total_oi": total_oi,
                    "total_vol": total_vol,
                    "atm_put_bid_ask": f"${bid:.2f} / ${ask:.2f}"
                })
        except Exception:
            continue

    # Sort biggest drops first and cap at top 12 to respect Finnhub rate limits
    candidates.sort(key=lambda x: x["pct_change"])
    return candidates[:12]


def fetch_recent_news(ticker, finnhub_key):
    now = datetime.now(timezone.utc)
    yesterday = now - timedelta(hours=28)
    url = "https://finnhub.io"
    params = {
        "symbol": ticker,
        "from": yesterday.strftime("%Y-%m-%d"),
        "to": now.strftime("%Y-%m-%d"),
        "token": finnhub_key
    }
    resp = requests.get(url, params=params, timeout=10)
    if resp.status_code != 200:
        return []
    articles = resp.json()
    headlines = [f"- {a.get('headline', '')}: {a.get('summary', '')[:180]}" for a in articles[:8]]
    return headlines


def analyze_with_gemini(candidates_with_news, gemini_key):
    client = genai.Client(api_key=gemini_key)

    prompt_blocks = []
    for item in candidates_with_news:
        news_text = "\n".join(item["news"]) if item["news"] else "No recent company-specific headlines found."
        block = (
            f"TICKER: {item['ticker']} | Price: ${item['price']} ({item['pct_change']}%) | "
            f"Options ({item['exp']}): OI={item['total_oi']}, Vol={item['total_vol']}, ATM Put={item['atm_put_bid_ask']}\n"
            f"RECENT NEWS:\n{news_text}"
        )
        prompt_blocks.append(block)

    joined_data = "\n\n---\n\n".join(prompt_blocks)

    prompt = f"""
You are a senior equity & options research analyst screening for cash-secured put / mean-reversion candidates.
Below are liquid blue-chip stocks down today along with their last 24 hours of news headlines.

YOUR TASK:
1. Classify why each stock is dropping:
   - FUNDAMENTAL / COMPANY-SPECIFIC (DISQUALIFY): Earnings miss, lowered guidance, SEC/DOJ probe, product recall, dividend cut, accounting issue, or analyst downgrade due to internal business weakness.
   - EXTERNAL / SYMPATHY / MACRO (KEEP): Sector-wide selloff, sympathy drop from a competitor's news, interest rate/macro data, broad tariff/geopolitical policy, or no negative company news at all.
2. Select the TOP 3 stocks dropping strictly due to EXTERNAL / SYMPATHY factors. (If fewer than 3 qualify, return only the ones that truly qualify).
3. Format the output cleanly in plain text/Markdown for a morning mobile briefing:
   - Rank #1, #2, #3 with Ticker, Current Price, % Drop, and Options Liquidity stats.
   - External Catalyst (1-2 sentences explaining the external driver).
   - Fundamental Check (1 sentence confirming why core company fundamentals are unaffected).

CANDIDATES DATA:
{joined_data}
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )
    return response.text


def send_telegram(message):
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        return
    url = f"https://telegram.org{token}/sendMessage"
    requests.post(url, json={"chat_id": chat_id, "text": message, "parse_mode": "Markdown"}, timeout=10)


def send_email(message):
    sender = os.environ.get("GMAIL_ADDRESS")
    app_password = os.environ.get("GMAIL_APP_PASSWORD")
    recipient = os.environ.get("RECIPIENT_EMAIL", sender)
    if not sender or not app_password:
        return

    msg = MIMEText(message)
    msg["Subject"] = f"Daily Blue-Chip Options Dip Report - {datetime.now().strftime('%b %d, %Y')}"
    msg["From"] = sender
    msg["To"] = recipient

    with smtplib.SMTP_SSL("gmail.com", 465) as server:
        server.login(sender, app_password)
        server.send_message(msg)


def main():
    finnhub_key = os.environ["FINNHUB_API_KEY"]
    gemini_key = os.environ["GEMINI_API_KEY"]

    candidates = get_beaten_down_liquid_stocks()
    if not candidates:
        report = "No blue-chip stocks met the >=2.0% drop and options liquidity criteria today."
    else:
        for c in candidates:
            c["news"] = fetch_recent_news(c["ticker"], finnhub_key)
            time.sleep(0.25)  # Stay safely within Finnhub free rate limits
        report = analyze_with_gemini(candidates, gemini_key)

    print(report)
    send_telegram(report)
    send_email(report)


if __name__ == "__main__":
    main()
