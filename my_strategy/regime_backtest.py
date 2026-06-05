import pandas as pd
import numpy as np
import talib
from openbb import obb
import warnings

# Suppress pandas fragmentation warnings
warnings.simplefilter(action='ignore', category=pd.errors.PerformanceWarning)

def fetch_daily_data():
    print("📡 Downloading ~14 Years of Daily QQQ Data...")
    # Fetching from 2010 to provide a huge sample size
    df = obb.equity.price.historical(
        symbol="QQQ",
        provider="yfinance",
        interval="1d",
        start_date="2010-01-01"
    ).to_df()

    print(f"✅ Downloaded {len(df)} days of data.")
    return df

def apply_indicators(df):
    print("🧮 Calculating SMA_200, EMA_20, RSI_2, and ATR_14...")
    # CORE STRATEGY INDICATORS
    df['SMA_200'] = talib.SMA(df['close'], timeperiod=200)
    df['EMA_20'] = talib.EMA(df['close'], timeperiod=20)
    df['RSI_2'] = talib.RSI(df['close'], timeperiod=2)
    df['ATR_14'] = talib.ATR(df['high'], df['low'], df['close'], timeperiod=14)
    return df

def run_backtest(df):
    # Safety Check for SMA_200 population
    if len(df) < 250:
        print(f"❌ ERROR: Data sample too small ({len(df)} days). Need at least 250.")
        return

    print("⏳ Running Simulation Engine (Long Only, 2% Risk)...")

    # ----------------------------------------
    # BACKTEST PARAMETERS
    # ----------------------------------------
    initial_capital = 50000.0
    capital = initial_capital
    risk_percent = 0.02  # 2% Risk per trade

    # State tracking
    in_position = False
    entry_price = 0
    sl = 0
    shares = 0

    # Metrics tracking
    trades = []
    peak_capital = initial_capital
    max_drawdown_pct = 0.0

    # Start loop at day 201 to ensure SMA_200 is available
    for i in range(201, len(df)):
        current = df.iloc[i]
        date = df.index[i].strftime('%Y-%m-%d')

        # Track Max Drawdown
        if capital > peak_capital:
            peak_capital = capital
        drawdown = (peak_capital - capital) / peak_capital
        if drawdown > max_drawdown_pct:
            max_drawdown_pct = drawdown

        # ----------------------------------------
        # EXIT LOGIC (Check Current Day's Close)
        # ----------------------------------------
        if in_position:
            exit_triggered = False
            exit_reason = ""

            # Condition 1: Stop Loss Hit (using daily close)
            if current['close'] <= sl:
                exit_triggered = True
                exit_reason = "STOP LOSS"

            # Condition 2: Profit Taken (RSI2 > 70 OR Price >= EMA20)
            elif current['RSI_2'] > 70 or current['close'] >= current['EMA_20']:
                exit_triggered = True
                exit_reason = "TAKE PROFIT"

            if exit_triggered:
                exit_price = current['close']
                pnl_per_share = exit_price - entry_price
                total_pnl = pnl_per_share * shares

                capital += total_pnl
                trades.append({
                    'Exit_Date': date,
                    'Reason': exit_reason,
                    'PnL': total_pnl,
                    'Return_Pct': (total_pnl / (capital - total_pnl)) * 100
                })
                in_position = False

        # ----------------------------------------
        # ENTRY LOGIC (Check Current Day's Close)
        # ----------------------------------------
        if not in_position:
            # Entry: Price above long-term trend AND extremely oversold
            if current['close'] > current['SMA_200'] and current['RSI_2'] < 10:
                entry_price = current['close']
                # SL = Entry - (2 * ATR)
                sl = entry_price - (2 * current['ATR_14'])

                # Risk Management: Calculate shares based on 2% equity risk
                risk_amount_usd = capital * risk_percent
                risk_per_share = entry_price - sl

                if risk_per_share > 0:
                    shares = int(risk_amount_usd // risk_per_share)
                    if shares > 0:
                        in_position = True
                        # Optional: Print trade entry for debugging
                        # print(f"ENTRY {date}: {shares} shares at {entry_price:.2f}")

    # ----------------------------------------
    # FINAL STATS
    # ----------------------------------------
    total_trades = len(trades)
    if total_trades == 0:
        print("⚠️ No trades were taken. Check if SMA_200 condition was ever met.")
        return

    wins = [t for t in trades if t['PnL'] > 0]
    losses = [t for t in trades if t['PnL'] <= 0]

    win_rate = (len(wins) / total_trades) * 100
    net_profit = capital - initial_capital
    total_return = (net_profit / initial_capital) * 100

    gross_profit = sum(t['PnL'] for t in wins)
    gross_loss = abs(sum(t['PnL'] for t in losses))
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

    print("\n" + "="*60)
    print("📈 BACKTEST REPORT: RSI-2 MEAN REVERSION (QQQ)")
    print("="*60)
    print(f"Instrument:         QQQ (Nasdaq-100 ETF)")
    print(f"Timeframe:          1D (Daily)")
    print(f"Test Period:        {df.index[201].strftime('%Y-%m-%d')} to {df.index[-1].strftime('%Y-%m-%d')}")
    print(f"Risk Strategy:      2% Equity per Trade")
    print("-" * 60)
    print(f"Starting Capital:   ${initial_capital:,.2f}")
    print(f"Ending Capital:     ${capital:,.2f}")
    print(f"Total Net Profit:   ${net_profit:,.2f} ({total_return:.2f}%)")
    print(f"Max Drawdown:       -{max_drawdown_pct*100:.2f}%")
    print("-" * 60)
    print(f"Total Trades:       {total_trades}")
    print(f"Win Rate:           {win_rate:.2f}%")
    print(f"Profit Factor:      {profit_factor:.2f}")
    print(f"Avg Win:            ${gross_profit/len(wins) if wins else 0:,.2f}")
    print(f"Avg Loss:           -${gross_loss/len(losses) if losses else 0:,.2f}")
    print("="*60 + "\n")

if __name__ == "__main__":
    data = fetch_daily_data()
    data = apply_indicators(data)
    run_backtest(data)
