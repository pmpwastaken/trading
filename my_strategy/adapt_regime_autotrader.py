import yfinance as yf
import pandas as pd
import numpy as np
import talib
import time
import os
import random
import requests
import warnings
from datetime import datetime
import plotly.graph_objects as go
from plotly.subplots import make_subplots

warnings.simplefilter(action='ignore', category=pd.errors.PerformanceWarning)

UNIVERSE = ["AAPL", "MSFT", "AMZN", "NVDA", "GOOGL", "META", "TSLA", "JPM", "JNJ", "V", "WMT", "PG", "MA", "UNH", "HD"]
VAULT_DIR = "market_vault"

def standardize_index(df):
    # Strips timezones so Yahoo data and CSV data can merge flawlessly
    df.index = pd.to_datetime(df.index, utc=True).dt.tz_localize(None)
    # Ensure columns are lowercase
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [col.lower() for col in df.columns]
    return df

def sync_market_vault():
    os.makedirs(VAULT_DIR, exist_ok=True)
    market_data = {}

    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    })

    print(f"🔄 Syncing {len(UNIVERSE)} assets with Market Vault...")

    for ticker in UNIVERSE:
        filepath = f"{VAULT_DIR}/{ticker}.csv"

        # 1. Anti-Bot Micro-Sleep (Random 1.5 to 3.8 seconds)
        time.sleep(random.uniform(1.5, 3.8))

        try:
            if not os.path.exists(filepath):
                # The Nursery: Download 10 years for the first time
                print(f"   🌱 {ticker}: New asset. Downloading 10-year history...")
                new_data = yf.download(ticker, period="10y", interval="1d", progress=False, session=session)
                if new_data.empty: continue
                df = standardize_index(new_data)
                df.to_csv(filepath)
            else:
                # The Daily Patch: Load local CSV, fetch only last 5 days
                old_df = pd.read_csv(filepath, index_col=0, parse_dates=True)
                old_df = standardize_index(old_df)

                new_data = yf.download(ticker, period="5d", interval="1d", progress=False, session=session)
                if not new_data.empty:
                    new_df = standardize_index(new_data)
                    # Stitch together and overwrite duplicates with newest data
                    df = pd.concat([old_df, new_df])
                    df = df[~df.index.duplicated(keep='last')].sort_index()
                    df.to_csv(filepath)
                    print(f"   🩹 {ticker}: Patched with latest data.")
                else:
                    df = old_df
                    print(f"   ⚠️ {ticker}: YF returned no data, using local vault.")

            # 2. Calculate Adaptive Regime Indicators
            df['SMA_200'] = talib.SMA(df['close'], timeperiod=200)
            df['RSI_2'] = talib.RSI(df['close'], timeperiod=2)
            df['ADX'] = talib.ADX(df['high'], df['low'], df['close'], timeperiod=14)
            df['ATR'] = talib.ATR(df['high'], df['low'], df['close'], timeperiod=14)

            # Determine Regime
            df['Regime'] = 'Chop'
            df.loc[(df['close'] > df['SMA_200']) & (df['ADX'] > 25), 'Regime'] = 'Strong_Bull'
            df.loc[(df['close'] < df['SMA_200']) & (df['ADX'] > 25), 'Regime'] = 'Bear_Market'

            market_data[ticker] = df.dropna()

        except Exception as e:
            print(f"   ❌ {ticker} Error: {e}")
            time.sleep(5) # Penalty sleep if error occurs

    return market_data

def evaluate_adaptive_signals(market_data):
    signals = []
    watch_list = []

    for ticker, df in market_data.items():
        if len(df) < 200: continue

        latest = df.iloc[-1]
        close = latest['close']
        rsi2 = latest['RSI_2']
        atr = latest['ATR']
        regime = latest['Regime']

        is_signal = False
        tp_text = ""
        sl_val = 0.0

        # Adaptive Entry Logic
        if regime == 'Strong_Bull':
            if rsi2 < 25: is_signal = True
            tp_text = "TRAIL STOP (Max Close - 3x ATR)"
            sl_val = close - (atr * 3) # Initial trailing stop distance

        elif regime == 'Chop':
            if rsi2 < 8: is_signal = True
            tp_text = "TAKE PROFIT (RSI > 70)"
            sl_val = close * 0.85 # 15% Tail risk

        elif regime == 'Bear_Market':
            if rsi2 < 3: is_signal = True
            tp_text = "TAKE PROFIT (RSI > 50)"
            sl_val = close * 0.85 # 15% Tail risk

        if is_signal:
            signals.append({
                'Ticker': ticker, 'Close': close, 'RSI_2': rsi2,
                'Regime': regime, 'TP': tp_text, 'SL': sl_val
            })
        else:
            # Add to watchlist for charting
            watch_list.append({'Ticker': ticker, 'RSI_2': rsi2, 'Regime': regime})

    # Sort watchlist by lowest RSI
    watch_list = sorted(watch_list, key=lambda x: x['RSI_2'])
    return signals, watch_list

def generate_dashboard(market_data, signals, watch_list):
    chart_tickers = [s['Ticker'] for s in signals]
    for w in watch_list:
        if len(chart_tickers) < 3 and w['Ticker'] not in chart_tickers:
            chart_tickers.append(w['Ticker'])

    num_charts = len(chart_tickers)
    if num_charts == 0: return

    fig = make_subplots(rows=num_charts * 3, cols=1, shared_xaxes=True,
                        row_heights=[0.6, 0.2, 0.2] * num_charts, vertical_spacing=0.02)

    for i, ticker in enumerate(chart_tickers):
        df = market_data[ticker].tail(60)
        row_offset = i * 3
        regime_now = df['Regime'].iloc[-1]

        # Color coding title based on regime
        r_color = "green" if regime_now == "Strong_Bull" else "orange" if regime_now == "Chop" else "red"

        fig.add_trace(go.Candlestick(x=df.index, open=df['open'], high=df['high'], low=df['low'], close=df['close'],
                                     name=f'{ticker} | {regime_now}'), row=row_offset+1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df['SMA_200'], line=dict(color='yellow', width=2), name='SMA 200'), row=row_offset+1, col=1)

        colors = ['red' if close < open else 'green' for close, open in zip(df['close'], df['open'])]
        fig.add_trace(go.Bar(x=df.index, y=df['volume'], marker_color=colors, name='Volume'), row=row_offset+2, col=1)

        fig.add_trace(go.Scatter(x=df.index, y=df['RSI_2'], line=dict(color='purple', width=2), name='RSI 2'), row=row_offset+3, col=1)

        # Dynamic RSI lines based on Regime
        buy_line = 25 if regime_now == "Strong_Bull" else 8 if regime_now == "Chop" else 3
        fig.add_hline(y=buy_line, line_dash="dash", line_color="green", row=row_offset+3, col=1)
        fig.add_hline(y=70, line_dash="dash", line_color="red", row=row_offset+3, col=1)

    fig.update_layout(template='plotly_dark', height=400 * num_charts, title_text="Live Adaptive Regime Dashboard", showlegend=False, xaxis_rangeslider_visible=False)

    html_file = "live_adaptive_dashboard.html"
    fig.write_html(html_file)
    with open(html_file, "r") as f: content = f.read()
    with open(html_file, "w") as f: f.write(content.replace("<head>", "<head><meta http-equiv='refresh' content='60'>"))

def main():
    print("🚀 Starting Adaptive Regime Auto-Trader...\n")

    while True:
        try:
            now = datetime.now().strftime("%H:%M:%S")
            print(f"\n[{now}] Waking up. Synchronizing Market Vault...")

            market_data = sync_market_vault()
            if not market_data:
                print("⚠️ Sync failed. Sleeping 5 mins...")
                time.sleep(300); continue

            signals, watch_list = evaluate_adaptive_signals(market_data)

            print("\n" + "-" * 50)
            if len(signals) > 0:
                print("🚨 VALID ADAPTIVE SETUPS FOUND:")
                for s in signals:
                    msg = (f"🔥 {s['Ticker']} ({s['Regime']}) SIGNAL FIRED!\n"
                           f"   ➡️ ENTRY: ${s['Close']:.2f} (RSI: {s['RSI_2']:.1f})\n"
                           f"   🎯 TP:    {s['TP']}\n"
                           f"   🛑 SL:    ${s['SL']:.2f}")
                    print(msg)
                    os.system(f"notify-send 'Adaptive Bot' 'Buy {s['Ticker']} [{s['Regime']}]'")
            else:
                top_w = watch_list[0]
                print(f"⏱️ No active setups. Closest: {top_w['Ticker']} in {top_w['Regime']} (RSI: {top_w['RSI_2']:.1f})")
            print("-" * 50)

            generate_dashboard(market_data, signals, watch_list)

            # The "Long Cycle" Anti-Bot Sleep (8 to 14 minutes)
            sleep_time = random.randint(480, 840)
            print(f"\n💤 Dashboard generated. Sleeping for {int(sleep_time/60)} minutes to evade detection...\n")
            time.sleep(sleep_time)

        except KeyboardInterrupt:
            print("\n🛑 Auto-Trader stopped by user.")
            break
        except Exception as e:
            print(f"\n⚠️ Unexpected Error: {e}")
            time.sleep(60)

if __name__ == "__main__":
    main()
