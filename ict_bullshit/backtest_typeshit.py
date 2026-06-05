import pandas as pd
import numpy as np
import talib
from openbb import obb
import warnings

warnings.simplefilter(action='ignore', category=pd.errors.PerformanceWarning)

def fetch_intraday_data():
    print("📡 Downloading Maximum 1-Minute Intraday Data for QQQ (7 Days)...")
    # YFinance restricts 1m data to the last 7 days.
    df = obb.equity.price.historical(
        symbol="QQQ",
        provider="yfinance",
        interval="1m",
        limit=5000  # Will pull maximum available (approx 2700-3000 min)
    ).to_df()

    print(f"✅ Downloaded {len(df)} minutes of market data.")
    return df

def apply_indicators(df):
    print("🧮 Processing VWAP, Deviation Bands, Order Flow (CVD), and ATR...")

    # VWAP & Bands
    df['Typical_Price'] = (df['high'] + df['low'] + df['close']) / 3
    df['Cumulative_Volume'] = df['volume'].cumsum()
    df['Cumulative_PV'] = (df['Typical_Price'] * df['volume']).cumsum()
    df['VWAP'] = df['Cumulative_PV'] / df['Cumulative_Volume']

    df['VWAP_Std'] = df['Typical_Price'].rolling(window=50).std()
    df['VWAP_Upper'] = df['VWAP'] + (df['VWAP_Std'] * 2)
    df['VWAP_Lower'] = df['VWAP'] - (df['VWAP_Std'] * 2)

    # Volatility
    df['ATR'] = talib.ATR(df['high'], df['low'], df['close'], timeperiod=14)

    # Order Flow (Cumulative Volume Delta)
    df['Price_Change'] = df['close'] - df['open']
    df['Delta'] = np.where(df['Price_Change'] > 0, df['volume'], np.where(df['Price_Change'] < 0, -df['volume'], 0))
    df['CVD'] = df['Delta'].cumsum()

    # Dynamic Point of Control (POC)
    # We round QQQ to the nearest $0.50 for volume profile bins
    df['Price_Bin'] = np.round(df['close'] / 0.50) * 0.50

    return df

def run_backtest(df):
    print("⏳ Simulating Intraday Trades...\n")

    initial_capital = 50000.0
    capital = initial_capital
    risk_percent = 0.02

    position = None
    entry_price = 0
    sl = 0
    tp = 0
    shares = 0

    trades = []
    peak_capital = initial_capital
    max_drawdown_pct = 0.0

    # Start loop at index 50 to allow VWAP StdDev to warm up
    for i in range(50, len(df)):
        current = df.iloc[i]
        prev = df.iloc[i-1]
        timestamp = df.index[i].strftime('%Y-%m-%d %H:%M')

        # Max Drawdown Tracker
        if capital > peak_capital:
            peak_capital = capital
        drawdown = (peak_capital - capital) / peak_capital
        if drawdown > max_drawdown_pct:
            max_drawdown_pct = drawdown

        # Prevent Data Leakage: Calculate POC using ONLY data up to this exact minute
        # To keep it fast, we look at the last 390 minutes (1 full trading day)
        start_idx = max(0, i - 390)
        recent_data = df.iloc[start_idx:i]
        if len(recent_data) > 0:
            poc = recent_data.groupby('Price_Bin')['volume'].sum().idxmax()
        else:
            poc = current['close']

        close = current['close']
        atr = current['ATR']
        cvd_falling = current['CVD'] < prev['CVD']
        cvd_rising = current['CVD'] > prev['CVD']

        # ---------------------------------------------------
        # 1. MANAGE ACTIVE POSITIONS (Check SL / TP)
        # ---------------------------------------------------
        if position == "SHORT":
            if current['high'] >= sl:  # Hit Stop Loss
                loss_per_share = sl - entry_price # Positive number representing loss magnitude
                total_loss = -(loss_per_share * shares)
                capital += total_loss
                trades.append({'Date': timestamp, 'Type': 'SHORT', 'Result': 'LOSS', 'PnL': total_loss})
                position = None
            elif current['low'] <= tp:  # Hit Take Profit
                profit_per_share = entry_price - tp
                total_profit = profit_per_share * shares
                capital += total_profit
                trades.append({'Date': timestamp, 'Type': 'SHORT', 'Result': 'WIN', 'PnL': total_profit})
                position = None

        elif position == "LONG":
            if current['low'] <= sl: # Hit Stop Loss
                loss_per_share = entry_price - sl
                total_loss = -(loss_per_share * shares)
                capital += total_loss
                trades.append({'Date': timestamp, 'Type': 'LONG', 'Result': 'LOSS', 'PnL': total_loss})
                position = None
            elif current['high'] >= tp: # Hit Take Profit
                profit_per_share = tp - entry_price
                total_profit = profit_per_share * shares
                capital += total_profit
                trades.append({'Date': timestamp, 'Type': 'LONG', 'Result': 'WIN', 'PnL': total_profit})
                position = None

        # ---------------------------------------------------
        # 2. LOOK FOR NEW ENTRIES (If flat)
        # ---------------------------------------------------
        if position is None and pd.notna(prev['VWAP_Upper']) and pd.notna(current['VWAP_Upper']):
            # SIGNAL 1: Mean Reversion Short
            if prev['close'] > prev['VWAP_Upper'] and close < current['VWAP_Upper'] and cvd_falling:
                entry_price = close
                sl = current['VWAP_Upper'] + atr
                tp = current['VWAP'] # Target mean

                risk_per_share = sl - entry_price
                if risk_per_share > 0:
                    shares = int((capital * risk_percent) / risk_per_share)
                    if shares > 0:
                        position = "SHORT"

            # SIGNAL 2: Pullback Long
            near_poc = abs(close - poc) <= (atr * 1.5)
            near_vwap = abs(close - current['VWAP']) <= (atr * 1.5)

            if (near_poc or near_vwap) and close > prev['close'] and cvd_rising:
                entry_price = close
                sl = min(poc, current['VWAP']) - atr
                tp = current['VWAP_Upper'] # Target upper band

                risk_per_share = entry_price - sl
                if risk_per_share > 0:
                    shares = int((capital * risk_percent) / risk_per_share)
                    if shares > 0:
                        position = "LONG"

    # ---------------------------------------------------
    # 3. PRINT RESULTS
    # ---------------------------------------------------
    total_trades = len(trades)
    wins = len([t for t in trades if t['Result'] == 'WIN'])
    losses = len([t for t in trades if t['Result'] == 'LOSS'])
    win_rate = (wins / total_trades * 100) if total_trades > 0 else 0

    gross_profit = sum([t['PnL'] for t in trades if t['PnL'] > 0])
    gross_loss = abs(sum([t['PnL'] for t in trades if t['PnL'] <= 0]))
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else float('inf')

    avg_win = (gross_profit / wins) if wins > 0 else 0
    avg_loss = (gross_loss / losses) if losses > 0 else 0

    net_profit = capital - initial_capital
    total_return_pct = (net_profit / initial_capital) * 100

    start_date = df.index[50].strftime('%Y-%m-%d')
    end_date = df.index[-1].strftime('%Y-%m-%d')

    print("\n" + "="*60)
    print("📈 BACKTEST REPORT: INTRADAY ORDER FLOW DASHBOARD")
    print("="*60)
    print(f"Instrument:         QQQ (Nasdaq-100 ETF)")
    print(f"Timeframe:          1-Minute Intraday (Tick approximated)")
    print(f"Period Tested:      {start_date} to {end_date}")
    print(f"Risk Params:        Max 2% Equity Per Trade")
    print("-" * 60)
    print(f"Starting Capital:   ${initial_capital:,.2f}")
    print(f"Ending Capital:     ${capital:,.2f}")
    print(f"Net Profit:         ${net_profit:,.2f} ({total_return_pct:,.2f}%)")
    print(f"Max Drawdown:       -{max_drawdown_pct*100:,.2f}%")
    print("-" * 60)
    print(f"Total Trades:       {total_trades}")
    print(f"Win Rate:           {win_rate:.2f}%  (Wins: {wins} | Losses: {losses})")
    print(f"Profit Factor:      {profit_factor:.2f}")
    print(f"Average Win:        ${avg_win:,.2f}")
    print(f"Average Loss:       -${avg_loss:,.2f}")
    print("="*60 + "\n")

if __name__ == "__main__":
    data = fetch_intraday_data()
    data = apply_indicators(data)
    run_backtest(data)
