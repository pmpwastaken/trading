import pandas as pd
import numpy as np
import talib
import os
import warnings

# Suppress pandas fragmentation warnings
warnings.simplefilter(action='ignore', category=pd.errors.PerformanceWarning)

# Define our Universe (Top highly liquid S&P 500 constituents) + Macro Indicators
UNIVERSE = ["AAPL", "MSFT", "AMZN", "NVDA", "GOOGL", "META", "TSLA", "JPM", "JNJ", "V", "WMT", "PG", "MA", "UNH", "HD"]
MACRO = ["SPY", "^VIX"]

def fetch_and_prep_data():
    print("📂 Loading Universe from Local Data Lake...")
    tickers = UNIVERSE + MACRO
    market_data = {}

    for ticker in tickers:
        # Match the filename saved by the downloader
        safe_ticker = ticker.replace("^", "")
        filepath = f"data_lake/{safe_ticker}.csv"

        if not os.path.exists(filepath):
            print(f"⚠️ ERROR: {filepath} not found! Did you run the downloader?")
            continue

        # Read the CSV instantly
        df = pd.read_csv(filepath, index_col=0, parse_dates=True)

        # FIX: Automatically force all column headers to lowercase to ensure absolute compatibility
        df.columns = [col.lower() for col in df.columns]

        # Calculate Indicators (Using 'close' since we forced lowercase above)
        if ticker == "SPY":
            df['SMA_200'] = talib.SMA(df['close'], timeperiod=200)
        elif ticker != "^VIX":
            df['SMA_200'] = talib.SMA(df['close'], timeperiod=200)
            df['RSI_2'] = talib.RSI(df['close'], timeperiod=2)

        market_data[ticker] = df

    print(f"✅ Loaded {len(market_data)} assets in milliseconds.")
    return market_data

def run_portfolio_backtest(market_data):
    print("⏳ Running Cross-Sectional Regime Simulation Engine...\n")

    # ----------------------------------------
    # PORTFOLIO SETTINGS
    # ----------------------------------------
    initial_capital = 100000.0
    cash = initial_capital

    # Position Sizing: Full position is 10% of total equity.
    # We buy 50% of a full position (5% equity) initially, and scale in the other 50% if conditions worsen.
    allocation_per_tranche = 0.05

    # Trackers
    active_positions = {}  # Format: {ticker: {'shares': x, 'avg_price': y, 'bars_held': z, 'tranches': 1}}
    trade_history = []

    peak_equity = initial_capital
    max_drawdown = 0.0

    # Align dates based on SPY calendar (start at day 201 to allow SMA to warm up)
    spy_df = market_data['SPY']
    valid_dates = spy_df.index[201:]

    for current_date in valid_dates:
        # Calculate Current Portfolio Equity before daily actions
        portfolio_value = cash
        for tkr, pos in active_positions.items():
            if current_date in market_data[tkr].index:
                portfolio_value += pos['shares'] * market_data[tkr].loc[current_date, 'close']

        # Track Max Drawdown
        if portfolio_value > peak_equity:
            peak_equity = portfolio_value
        drawdown = (peak_equity - portfolio_value) / peak_equity
        if drawdown > max_drawdown:
            max_drawdown = drawdown

        # ----------------------------------------
        # 1. EVALUATE MACRO REGIME
        # ----------------------------------------
        regime_green = False
        if current_date in spy_df.index and current_date in market_data['^VIX'].index:
            spy_close = spy_df.loc[current_date, 'close']
            spy_sma = spy_df.loc[current_date, 'SMA_200']
            vix_close = market_data['^VIX'].loc[current_date, 'close']

            # Regime is GREEN if S&P500 is in an uptrend AND Volatility is not extreme
            if (spy_close > spy_sma) and (vix_close < 30):
                regime_green = True

        current_tickers = list(active_positions.keys())

        # ----------------------------------------
        # 2. EXIT CONDITIONS (Process exits first to free up cash)
        # ----------------------------------------
        for ticker in current_tickers:
            df = market_data[ticker]
            if current_date not in df.index:
                continue

            pos = active_positions[ticker]
            pos['bars_held'] += 1

            close = df.loc[current_date, 'close']
            rsi2 = df.loc[current_date, 'RSI_2']

            exit_triggered = False
            exit_reason = ""

            # Condition A: Take Profit
            if rsi2 > 70:
                exit_triggered = True
                exit_reason = "TAKE PROFIT (RSI > 70)"
            # Condition B: Time Stop (Edge Expired)
            elif pos['bars_held'] >= 5:
                exit_triggered = True
                exit_reason = "TIME STOP (5 Days)"
            # Condition C: Catastrophic Tail-Risk Stop
            elif close <= (pos['avg_price'] * 0.85):
                exit_triggered = True
                exit_reason = "TAIL RISK STOP (-15%)"

            if exit_triggered:
                pnl = (close - pos['avg_price']) * pos['shares']
                cash += pos['shares'] * close

                trade_history.append({
                    'Ticker': ticker,
                    'Date': current_date.strftime('%Y-%m-%d'),
                    'Reason': exit_reason,
                    'PnL': pnl,
                    'Return%': (close - pos['avg_price']) / pos['avg_price'] * 100
                })
                del active_positions[ticker]

        # ----------------------------------------
        # 3. ENTRY & SCALE-IN CONDITIONS
        # ----------------------------------------
        for ticker in UNIVERSE:
            df = market_data[ticker]
            if current_date not in df.index:
                continue

            close = df.loc[current_date, 'close']
            sma200 = df.loc[current_date, 'SMA_200']
            rsi2 = df.loc[current_date, 'RSI_2']

            # SCALE-IN LOGIC (If already own it, but it got more oversold)
            if ticker in active_positions:
                pos = active_positions[ticker]
                if pos['tranches'] == 1 and rsi2 < 5:
                    target_investment = portfolio_value * allocation_per_tranche
                    if cash >= target_investment:
                        shares_to_buy = int(target_investment // close)
                        if shares_to_buy > 0:
                            total_shares = pos['shares'] + shares_to_buy
                            total_cost = (pos['shares'] * pos['avg_price']) + (shares_to_buy * close)

                            pos['avg_price'] = total_cost / total_shares
                            pos['shares'] = total_shares
                            pos['tranches'] = 2
                            cash -= shares_to_buy * close

            # INITIAL ENTRY LOGIC (If we don't own it AND Macro Regime is Green)
            elif regime_green:
                if close > sma200 and rsi2 < 10:
                    target_investment = portfolio_value * allocation_per_tranche
                    if cash >= target_investment:
                        shares_to_buy = int(target_investment // close)
                        if shares_to_buy > 0:
                            active_positions[ticker] = {
                                'shares': shares_to_buy,
                                'avg_price': close,
                                'bars_held': 0,
                                'tranches': 1
                            }
                            cash -= shares_to_buy * close

    # ----------------------------------------
    # REPORT GENERATION
    # ----------------------------------------
    total_trades = len(trade_history)
    wins = len([t for t in trade_history if t['PnL'] > 0])
    losses = len([t for t in trade_history if t['PnL'] <= 0])

    win_rate = (wins / total_trades * 100) if total_trades > 0 else 0
    gross_profit = sum(t['PnL'] for t in trade_history if t['PnL'] > 0)
    gross_loss = abs(sum(t['PnL'] for t in trade_history if t['PnL'] <= 0))
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else float('inf')

    avg_win = (gross_profit / wins) if wins > 0 else 0
    avg_loss = (gross_loss / losses) if losses > 0 else 0

    # Calculate final portfolio value (Cash + value of open positions on the last day)
    final_date = valid_dates[-1]
    final_value = cash
    for tkr, pos in active_positions.items():
        if final_date in market_data[tkr].index:
            final_value += pos['shares'] * market_data[tkr].loc[final_date, 'close']

    net_profit = final_value - initial_capital
    total_return = (net_profit / initial_capital) * 100

    print("\n" + "="*65)
    print("📈 BACKTEST REPORT: CROSS-SECTIONAL REGIME MEAN REVERSION")
    print("="*65)
    print(f"Universe:           {len(UNIVERSE)} Major S&P 500 Constituents")
    print(f"Timeframe:          1D (Daily Close)")
    print(f"Period Tested:      {valid_dates[0].strftime('%Y-%m-%d')} to {final_date.strftime('%Y-%m-%d')}")
    print(f"Macro Filter:       SPY > SMA 200 AND VIX < 30")
    print(f"Risk Management:    5% Tranche Sizing | Max 2 Tranches")
    print("-" * 65)
    print(f"Starting Capital:   ${initial_capital:,.2f}")
    print(f"Ending Capital:     ${final_value:,.2f}")
    print(f"Net Profit:         ${net_profit:,.2f} ({total_return:,.2f}%)")
    print(f"Max Drawdown:       -{max_drawdown*100:,.2f}%")
    print("-" * 65)
    print(f"Total Completed Trades: {total_trades}")
    print(f"Win Rate:           {win_rate:.2f}%  (Wins: {wins} | Losses: {losses})")
    print(f"Profit Factor:      {profit_factor:.2f}")
    print(f"Average Win:        ${avg_win:,.2f}")
    print(f"Average Loss:       -${avg_loss:,.2f}")
    print("="*65 + "\n")

    # Quick overview of exit reasons
    tp_count = len([t for t in trade_history if "TAKE PROFIT" in t['Reason']])
    time_count = len([t for t in trade_history if "TIME STOP" in t['Reason']])
    tail_count = len([t for t in trade_history if "TAIL RISK" in t['Reason']])
    print(f"📝 Exit Breakdown:")
    print(f"   Take Profits (RSI > 70):  {tp_count}")
    print(f"   Time Stops (Edge Faded):  {time_count}")
    print(f"   Tail-Risks (15% Drop):    {tail_count}\n")

if __name__ == "__main__":
    data = fetch_and_prep_data()
    run_portfolio_backtest(data)
