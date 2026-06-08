import pandas as pd
import numpy as np
import talib
import os
import warnings

warnings.simplefilter(action='ignore', category=pd.errors.PerformanceWarning)

# Universe of tickers we downloaded to the data lake
UNIVERSE = ["AAPL", "MSFT", "AMZN", "NVDA", "GOOGL", "META", "TSLA", "JPM", "JNJ", "V", "WMT", "PG", "MA", "UNH", "HD"]

def fetch_and_prep_data():
    print("📂 Loading Universe from Local Data Lake...")
    market_data = {}

    for ticker in UNIVERSE:
        filepath = f"data_lake/{ticker}.csv"
        if not os.path.exists(filepath):
            continue

        df = pd.read_csv(filepath, index_col=0, parse_dates=True)
        df.columns = [col.lower() for col in df.columns]

        # 1. CALCULATE REGIME METRICS
        df['SMA_200'] = talib.SMA(df['close'], timeperiod=200)
        df['RSI_2'] = talib.RSI(df['close'], timeperiod=2)
        df['ADX'] = talib.ADX(df['high'], df['low'], df['close'], timeperiod=14)
        df['ATR'] = talib.ATR(df['high'], df['low'], df['close'], timeperiod=14)

        # 2. DEFINE THE REGIME (Vectorized for speed)
        df['Regime'] = 'Chop' # Default state
        df.loc[(df['close'] > df['SMA_200']) & (df['ADX'] > 25), 'Regime'] = 'Strong_Bull'
        df.loc[(df['close'] < df['SMA_200']) & (df['ADX'] > 25), 'Regime'] = 'Bear_Market'

        market_data[ticker] = df.dropna()

    print(f"✅ Loaded and processed {len(market_data)} assets.")
    return market_data

def run_adaptive_backtest(market_data):
    print("⏳ Running Adaptive Regime Simulation Engine...\n")

    initial_capital = 100000.0
    cash = initial_capital
    allocation_per_trade = 0.05  # 5% of equity per trade

    active_positions = {}
    trade_history = []

    peak_equity = initial_capital
    max_drawdown = 0.0

    # Get a list of all valid trading days (using AAPL as a calendar reference)
    valid_dates = market_data["AAPL"].index

    for current_date in valid_dates:
        # Calculate daily portfolio equity
        portfolio_value = cash
        for tkr, pos in active_positions.items():
            if current_date in market_data[tkr].index:
                portfolio_value += pos['shares'] * market_data[tkr].loc[current_date, 'close']

        # Track Drawdown
        if portfolio_value > peak_equity: peak_equity = portfolio_value
        drawdown = (peak_equity - portfolio_value) / peak_equity
        if drawdown > max_drawdown: max_drawdown = drawdown

        # ----------------------------------------
        # 3. ADAPTIVE EXITS
        # ----------------------------------------
        current_tickers = list(active_positions.keys())
        for ticker in current_tickers:
            df = market_data[ticker]
            if current_date not in df.index: continue

            pos = active_positions[ticker]
            close = df.loc[current_date, 'close']
            rsi2 = df.loc[current_date, 'RSI_2']
            atr = df.loc[current_date, 'ATR']

            exit_triggered = False
            exit_reason = ""

            # --- EVALUATE EXIT BASED ON THE REGIME AT ENTRY ---
            if pos['entry_regime'] == 'Strong_Bull':
                # Update Trailing Stop (Highest close since entry minus 3x ATR)
                if close > pos['highest_close']:
                    pos['highest_close'] = close

                trailing_stop_level = pos['highest_close'] - (atr * 3)

                if close < trailing_stop_level:
                    exit_triggered = True
                    exit_reason = "TRAIL STOP (Bull)"

            elif pos['entry_regime'] == 'Chop':
                if rsi2 > 70:
                    exit_triggered = True
                    exit_reason = "RSI > 70 (Chop)"

            elif pos['entry_regime'] == 'Bear_Market':
                if rsi2 > 50:
                    exit_triggered = True
                    exit_reason = "RSI > 50 (Bear Panic)"

            # Global Catastrophic Stop (-15%) to prevent permanent bag-holding
            if close <= (pos['entry_price'] * 0.85):
                exit_triggered = True
                exit_reason = "TAIL RISK STOP (-15%)"

            if exit_triggered:
                pnl = (close - pos['entry_price']) * pos['shares']
                cash += pos['shares'] * close
                trade_history.append({
                    'Ticker': ticker,
                    'Regime': pos['entry_regime'],
                    'Reason': exit_reason,
                    'PnL': pnl
                })
                del active_positions[ticker]

        # ----------------------------------------
        # 4. ADAPTIVE ENTRIES
        # ----------------------------------------
        for ticker in UNIVERSE:
            if ticker in active_positions: continue # Don't scale-in for this version

            df = market_data[ticker]
            if current_date not in df.index: continue

            close = df.loc[current_date, 'close']
            rsi2 = df.loc[current_date, 'RSI_2']
            regime = df.loc[current_date, 'Regime']

            buy_signal = False

            if regime == 'Strong_Bull' and rsi2 < 25:
                buy_signal = True
            elif regime == 'Chop' and rsi2 < 8:
                buy_signal = True
            elif regime == 'Bear_Market' and rsi2 < 3:
                buy_signal = True

            if buy_signal:
                target_investment = portfolio_value * allocation_per_trade
                if cash >= target_investment:
                    shares_to_buy = int(target_investment // close)
                    if shares_to_buy > 0:
                        active_positions[ticker] = {
                            'shares': shares_to_buy,
                            'entry_price': close,
                            'highest_close': close, # Used for trailing stop
                            'entry_regime': regime
                        }
                        cash -= shares_to_buy * close

    # ----------------------------------------
    # REPORT GENERATION
    # ----------------------------------------
    # Calculate final portfolio value
    final_date = valid_dates[-1]
    final_value = cash
    for tkr, pos in active_positions.items():
        if final_date in market_data[tkr].index:
            final_value += pos['shares'] * market_data[tkr].loc[final_date, 'close']

    total_trades = len(trade_history)
    wins = len([t for t in trade_history if t['PnL'] > 0])
    losses = len([t for t in trade_history if t['PnL'] <= 0])
    win_rate = (wins / total_trades * 100) if total_trades > 0 else 0
    net_profit = final_value - initial_capital

    # Breakdown by Regime
    bull_trades = len([t for t in trade_history if t['Regime'] == 'Strong_Bull'])
    chop_trades = len([t for t in trade_history if t['Regime'] == 'Chop'])
    bear_trades = len([t for t in trade_history if t['Regime'] == 'Bear_Market'])

    print("="*65)
    print("📈 ADAPTIVE REGIME BACKTEST REPORT (Asset-Specific ADX)")
    print("="*65)
    print(f"Timeframe Tested:   {valid_dates[0].strftime('%Y-%m-%d')} to {final_date.strftime('%Y-%m-%d')}")
    print(f"Capital Sizing:     5% Equity per setup")
    print("-" * 65)
    print(f"Net Profit:         ${net_profit:,.2f} ({(net_profit/initial_capital)*100:,.2f}%)")
    print(f"Max Drawdown:       -{max_drawdown*100:,.2f}%")
    print("-" * 65)
    print(f"Total Trades:       {total_trades}")
    print(f"Win Rate:           {win_rate:.2f}%  (Wins: {wins} | Losses: {losses})")
    print("-" * 65)
    print("📊 Trades By Regime Engine:")
    print(f"   Strong Bull Trades: {bull_trades} (Shallow dips, trailing stop)")
    print(f"   Chop Trades:        {chop_trades} (Deep dips, quick exit)")
    print(f"   Bear/Panic Trades:  {bear_trades} (Extreme crashes only)")
    print("="*65 + "\n")

if __name__ == "__main__":
    data = fetch_and_prep_data()
    run_adaptive_backtest(data)
