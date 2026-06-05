import pandas as pd
import numpy as np
import talib
from openbb import obb
import warnings
import time
import os
import random
import plotly.graph_objects as go
from plotly.subplots import make_subplots

warnings.simplefilter(action='ignore', category=pd.errors.PerformanceWarning)

def fetch_nq_data():
    # Fetching 200 minutes for a clean chart and enough data for ATR
    return obb.equity.price.historical(symbol="NQ=F", provider="yfinance", interval="1m", limit=200).to_df()

def apply_market_algorithms(df):
    # Anchors
    df['Typical_Price'] = (df['high'] + df['low'] + df['close']) / 3
    df['Cumulative_Volume'] = df['volume'].cumsum()
    df['Cumulative_PV'] = (df['Typical_Price'] * df['volume']).cumsum()
    df['VWAP'] = df['Cumulative_PV'] / df['Cumulative_Volume']

    df['VWAP_Std'] = df['Typical_Price'].rolling(window=50).std()
    df['VWAP_Upper'] = df['VWAP'] + (df['VWAP_Std'] * 2)
    df['VWAP_Lower'] = df['VWAP'] - (df['VWAP_Std'] * 2)

    # Volatility (ATR)
    df['ATR'] = talib.ATR(df['high'], df['low'], df['close'], timeperiod=14)

    # Order Flow / Delta
    df['Price_Change'] = df['close'] - df['open']
    df['Delta'] = np.where(df['Price_Change'] > 0, df['volume'], np.where(df['Price_Change'] < 0, -df['volume'], 0))
    df['CVD'] = df['Delta'].cumsum()

    return df

def calculate_volume_profile(df):
    df['Price_Bin'] = np.round(df['close'] / 5) * 5
    return df.groupby('Price_Bin')['volume'].sum().idxmax()

def check_signals(df, poc):
    latest = df.iloc[-1]
    prev = df.iloc[-2]

    cvd_falling = latest['CVD'] < prev['CVD']
    cvd_rising = latest['CVD'] > prev['CVD']

    close = latest['close']
    atr = latest['ATR']

    alert_msg = None

    # ---------------------------------------------------------
    # SIGNAL 1: MEAN REVERSION SHORT
    # ---------------------------------------------------------
    if prev['close'] > prev['VWAP_Upper'] and close < latest['VWAP_Upper'] and cvd_falling:
        sl = latest['VWAP_Upper'] + atr       # Stop Loss: Just above the upper band + Volatility buffer
        tp1 = latest['VWAP']                  # Target 1: The Mean (VWAP)
        tp2 = poc                             # Target 2: Point of Control

        alert_msg = (
            f"🚨 SHORT SIGNAL TRIGGERED: Mean Reversion (Exhaustion at highs)\n"
            f"➡️ ENTRY:  {close:.2f}\n"
            f"🛑 SL:     {sl:.2f} (Risk: {abs(close - sl):.2f} pts)\n"
            f"🎯 TP 1:   {tp1:.2f} (Reward: {abs(close - tp1):.2f} pts)\n"
            f"🎯 TP 2:   {tp2:.2f}"
        )

    # ---------------------------------------------------------
    # SIGNAL 2: PULLBACK LONG
    # ---------------------------------------------------------
    # Check if price is within 1.5x ATR of our support zones
    near_poc = abs(close - poc) <= (atr * 1.5)
    near_vwap = abs(close - latest['VWAP']) <= (atr * 1.5)

    if (near_poc or near_vwap) and close > prev['close'] and cvd_rising:
        # Stop Loss: Placed safely below the VWAP or POC, whichever is lower
        sl = min(poc, latest['VWAP']) - atr
        tp1 = latest['VWAP_Upper']            # Target 1: Upper Band

        alert_msg = (
            f"🟢 LONG SIGNAL TRIGGERED: Pullback Defended (Bullish Delta)\n"
            f"➡️ ENTRY:  {close:.2f}\n"
            f"🛑 SL:     {sl:.2f} (Risk: {abs(close - sl):.2f} pts)\n"
            f"🎯 TP 1:   {tp1:.2f} (Reward: {abs(close - tp1):.2f} pts)"
        )

    if alert_msg:
        print("\n" + "!"*60)
        print(f"{alert_msg}")
        print("!"*60 + "\n")
        os.system(f"notify-send 'Trading Alert' 'Trade Signal Generated! Check Terminal.'")

    # ---------------------------------------------------------
    # ADAPTIVE POLLING LOGIC (Anti-Rate Limit)
    # ---------------------------------------------------------
    # Find distance to closest area of interest
    dist_to_upper = abs(close - latest['VWAP_Upper'])
    dist_to_lower = abs(close - latest['VWAP_Lower'])
    dist_to_vwap = abs(close - latest['VWAP'])
    dist_to_poc = abs(close - poc)

    min_dist = min(dist_to_upper, dist_to_lower, dist_to_vwap, dist_to_poc)

    base_sleep = 0
    if alert_msg:
        # If in a trade, poll fast to monitor
        base_sleep = 60
        status = "Signal Active! Fast polling..."
    elif min_dist <= (atr * 2):
        # Price is approaching a critical level. Wake up!
        base_sleep = 60
        status = "Approaching critical level. High alert polling..."
    else:
        # Price is floating in the middle of nowhere. Go to sleep.
        base_sleep = 180
        status = "Price in no-man's land. Slow polling to save API limits..."

    # Add random bot-evasion jitter (3 to 12 seconds)
    sleep_time = base_sleep + random.randint(3, 12)
    return status, sleep_time

def generate_chart(df, poc):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        row_heights=[0.7, 0.3], vertical_spacing=0.03,
                        subplot_titles=('NQ Futures (1m) - Market Structure', 'Cumulative Volume Delta (CVD)'))

    fig.add_trace(go.Candlestick(x=df.index, open=df['open'], high=df['high'], low=df['low'], close=df['close'], name='Price'), row=1, col=1)

    fig.add_trace(go.Scatter(x=df.index, y=df['VWAP'], line=dict(color='blue', width=2), name='VWAP'), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df['VWAP_Upper'], line=dict(color='red', width=1, dash='dash'), name='Upper Band'), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df['VWAP_Lower'], line=dict(color='green', width=1, dash='dash'), name='Lower Band'), row=1, col=1)

    fig.add_hline(y=poc, line_dash="solid", line_color="orange", annotation_text="POC", row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df['CVD'], fill='tozeroy', line=dict(color='purple'), name='CVD'), row=2, col=1)

    fig.update_layout(template='plotly_dark', xaxis_rangeslider_visible=False, height=800)

    html_file = "live_chart.html"
    fig.write_html(html_file)

    # We still refresh the local HTML every 60s so your browser stays ready,
    # but the python bot itself won't hit Yahoo Finance that fast.
    with open(html_file, "r") as f:
        content = f.read()
    with open(html_file, "w") as f:
        f.write(content.replace("<head>", "<head><meta http-equiv='refresh' content='60'>"))

def main():
    print("🚀 Starting Smart Auto-Trader. Press Ctrl+C to stop.\n")

    while True:
        try:
            current_time = time.strftime("%H:%M:%S")
            print(f"[{current_time}] Fetching market data...")

            df = fetch_nq_data()
            df = apply_market_algorithms(df)
            poc = calculate_volume_profile(df)

            generate_chart(df, poc)

            # Check signals and get dynamic sleep time
            status, sleep_time = check_signals(df, poc)

            print(f"[{current_time}] {status}")
            print(f"[{current_time}] Sleeping for {sleep_time} seconds...\n")
            time.sleep(sleep_time)

        except KeyboardInterrupt:
            print("\n🛑 Auto-Trader stopped by user.")
            break
        except Exception as e:
            print(f"\n⚠️ API Error (Likely rate limit or connection): {e}")
            print("Retrying in 5 minutes to let ban expire...")
            time.sleep(300)

if __name__ == "__main__":
    main()
