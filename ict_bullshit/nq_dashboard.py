import pandas as pd
import numpy as np
import talib
from openbb import obb
import warnings

# Suppress pandas fragmentation warnings for clean output
warnings.simplefilter(action='ignore', category=pd.errors.PerformanceWarning)

def fetch_nq_data():
    print("📡 Fetching 1-Minute Intraday NQ Futures Data...")
    # NQ=F is the ticker for Nasdaq 100 Futures. Fetching the last ~1000 minutes.
    data = obb.equity.price.historical(
        symbol="NQ=F",
        provider="yfinance",
        interval="1m",
        limit=1000
    ).to_df()
    return data

def apply_market_algorithms(df):
    print("🧮 Calculating Order Flow, Structure, and Statistical Anchors...")

    # 1. STATISTICAL ANCHORS (VWAP & Bands)
    df['Typical_Price'] = (df['high'] + df['low'] + df['close']) / 3
    df['Cumulative_Volume'] = df['volume'].cumsum()
    df['Cumulative_PV'] = (df['Typical_Price'] * df['volume']).cumsum()
    df['VWAP'] = df['Cumulative_PV'] / df['Cumulative_Volume']

    # Dynamic Deviation Bands (2 Standard Deviations)
    df['VWAP_Std'] = df['Typical_Price'].rolling(window=50).std()
    df['VWAP_Upper'] = df['VWAP'] + (df['VWAP_Std'] * 2)
    df['VWAP_Lower'] = df['VWAP'] - (df['VWAP_Std'] * 2)

    # 2. MARKET STRUCTURE (Fair Value Gaps)
    # Bullish FVG: Low of current bar is higher than High of 2 bars ago
    df['Bullish_FVG'] = df['low'] > df['high'].shift(2)
    # Bearish FVG: High of current bar is lower than Low of 2 bars ago
    df['Bearish_FVG'] = df['high'] < df['low'].shift(2)

    # 3. ORDER FLOW (Cumulative Volume Delta - Approximated)
    # If close > open, assume buying pressure (+ volume). If close < open, selling pressure (- volume).
    df['Price_Change'] = df['close'] - df['open']
    df['Delta'] = np.where(df['Price_Change'] > 0, df['volume'],
                  np.where(df['Price_Change'] < 0, -df['volume'], 0))
    df['CVD'] = df['Delta'].cumsum()

    # 4. SENTIMENT & VOLATILITY (Exhaustion & Panic)
    df['ATR'] = talib.ATR(df['high'], df['low'], df['close'], timeperiod=14)
    # Detect volume spikes (2.5x the 20-period moving average of volume)
    df['Volume_Spike'] = df['volume'] > (df['volume'].rolling(20).mean() * 2.5)

    return df

def calculate_volume_profile(df):
    # Group volume by price levels (rounded to nearest 5 points for NQ)
    df['Price_Bin'] = np.round(df['close'] / 5) * 5
    profile = df.groupby('Price_Bin')['volume'].sum()

    # Point of Control (POC) - The price with the highest traded volume
    poc = profile.idxmax()
    return poc

def print_dashboard(df, poc):
    # Get the most recent minute of data
    latest = df.iloc[-1]
    prev = df.iloc[-2]

    print("\n" + "="*50)
    print(f"📈 NQ FUTURES MULTI-LAYER DASHBOARD")
    print(f"⏱️  Time: {latest.name}")
    print(f"💵 Current Price: {latest['close']:.2f}")
    print("="*50)

    # MARKET STRUCTURE
    print("\n🏛️  1. MARKET STRUCTURE")
    fvg_status = "BULLISH FVG Created" if latest['Bullish_FVG'] else "BEARISH FVG Created" if latest['Bearish_FVG'] else "No FVG"
    print(f"Fair Value Gap: {fvg_status}")

    # STATISTICAL ANCHORS
    print("\n⚓  2. STATISTICAL ANCHORS")
    print(f"VWAP:         {latest['VWAP']:.2f}")
    print(f"Upper Band:   {latest['VWAP_Upper']:.2f}")
    print(f"Lower Band:   {latest['VWAP_Lower']:.2f}")

    # Position relative to VWAP
    if latest['close'] > latest['VWAP_Upper']:
        print("Status:       Overextended (Above Upper Band)")
    elif latest['close'] < latest['VWAP_Lower']:
        print("Status:       Oversold (Below Lower Band)")
    else:
        print("Status:       Trading inside Fair Value")

    # ORDER FLOW
    print("\n🌊  3. ORDER FLOW")
    cvd_trend = "Bullish (Accumulation)" if latest['CVD'] > prev['CVD'] else "Bearish (Distribution)"
    print(f"Cumulative Vol Delta: {latest['CVD']:,.0f} ({cvd_trend})")

    # SENTIMENT / VOLATILITY
    print("\n🔥  4. SENTIMENT & VOLATILITY")
    print(f"ATR (Volatility): {latest['ATR']:.2f} points per min")
    if latest['Volume_Spike']:
        print("Alert:        ⚠️ EXTREME VOLUME SPIKE (Possible Reversal/Exhaustion)")
    else:
        print("Alert:        Normal Volume")

    # VOLUME PROFILE
    print("\n📊  5. VOLUME PROFILE")
    print(f"Point of Control (POC): {poc:.2f}")
    if latest['close'] > poc:
        print("Conviction:   Price accepted ABOVE Point of Control.")
    else:
        print("Conviction:   Price accepted BELOW Point of Control.")
    print("="*50 + "\n")

if __name__ == "__main__":
    try:
        # Run the pipeline
        data = fetch_nq_data()
        data = apply_market_algorithms(data)
        poc = calculate_volume_profile(data)
        print_dashboard(data, poc)
    except Exception as e:
        print(f"An error occurred: {e}")
