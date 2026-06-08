import pandas as pd
import numpy as np
import talib
import os
import warnings

warnings.simplefilter(action='ignore', category=pd.errors.PerformanceWarning)

UNIVERSE = ["AAPL", "MSFT", "AMZN", "NVDA", "GOOGL", "META", "TSLA", "JPM", "JNJ", "V", "WMT", "PG", "MA", "UNH", "HD"]
MACRO = ["SPY", "^VIX"]

def fetch_and_prep_data():
    print("📂 Loading Universe from Local Data Lake...")
    market_data = {}
    for ticker in UNIVERSE + MACRO:
        filepath = f"data_lake/{ticker.replace('^', '')}.csv"
        if not os.path.exists(filepath):
            print(f"⚠️ Missing {filepath}")
            continue

        df = pd.read_csv(filepath, index_col=0, parse_dates=True)
        df.columns = [col.lower() for col in df.columns]

        # Calculate Indicators for all assets
        df['SMA_200'] = talib.SMA(df['close'], timeperiod=200)
        if ticker != "^VIX":
            df['EMA_20'] = talib.EMA(df['close'], timeperiod=20)
            df['RSI_2'] = talib.RSI(df['close'], timeperiod=2)

        market_data[ticker] = df
    return market_data

def run_scenario(market_data, scenario_name, trade_universe, lookback_days):
    print(f"\n⏳ Running Scenario: {scenario_name}...")

    initial_capital = 100000.0
    cash = initial_capital
    allocation_per_tranche = 0.05

    active_positions = {}
    trade_history = []
    peak_equity = initial_capital
    max_drawdown = 0.0

    # Slice the dates to only simulate the requested timeframe (e.g., last 252 days = 1 year)
    spy_df = market_data['SPY']
    # Ensure we don't request more days than we have available (accounting for 200 SMA warmup)
    available_days = len(spy_df.dropna())
    actual_lookback = min(lookback_days, available_days)
    valid_dates = spy_df.index[-actual_lookback:]

    for current_date in valid_dates:
        portfolio_value = cash
        for tkr, pos in active_positions.items():
            if current_date in market_data[tkr].index:
                portfolio_value += pos['shares'] * market_data[tkr].loc[current_date, 'close']

        if portfolio_value > peak_equity: peak_equity = portfolio_value
        drawdown = (peak_equity - portfolio_value) / peak_equity
        if drawdown > max_drawdown: max_drawdown = drawdown

        regime_green = False
        if current_date in spy_df.index and current_date in market_data['^VIX'].index:
            spy_close = spy_df.loc[current_date, 'close']
            spy_sma = spy_df.loc[current_date, 'SMA_200']
            vix_close = market_data['^VIX'].loc[current_date, 'close']
            if (spy_close > spy_sma) and (vix_close < 30):
                regime_green = True

        current_tickers = list(active_positions.keys())

        # EXITS
        for ticker in current_tickers:
            df = market_data[ticker]
            if current_date not in df.index: continue

            pos = active_positions[ticker]
            pos['bars_held'] += 1
            close = df.loc[current_date, 'close']
            rsi2 = df.loc[current_date, 'RSI_2']

            exit_triggered, exit_reason = False, ""

            if rsi2 > 70: exit_triggered, exit_reason = True, "TAKE PROFIT"
            elif pos['bars_held'] >= 5: exit_triggered, exit_reason = True, "TIME STOP"
            elif close <= (pos['avg_price'] * 0.85): exit_triggered, exit_reason = True, "TAIL RISK"

            if exit_triggered:
                pnl = (close - pos['avg_price']) * pos['shares']
                cash += pos['shares'] * close
                trade_history.append({'Ticker': ticker, 'Reason': exit_reason, 'PnL': pnl})
                del active_positions[ticker]

        # ENTRIES
        for ticker in trade_universe:
            df = market_data[ticker]
            if current_date not in df.index: continue

            close = df.loc[current_date, 'close']
            sma200 = df.loc[current_date, 'SMA_200']
            rsi2 = df.loc[current_date, 'RSI_2']

            if ticker in active_positions:
                pos = active_positions[ticker]
                if pos['tranches'] == 1 and rsi2 < 5:
                    target_investment = portfolio_value * allocation_per_tranche
                    if cash >= target_investment:
                        shares_to_buy = int(target_investment // close)
                        if shares_to_buy > 0:
                            total_shares = pos['shares'] + shares_to_buy
                            pos['avg_price'] = ((pos['shares'] * pos['avg_price']) + (shares_to_buy * close)) / total_shares
                            pos['shares'] = total_shares
                            pos['tranches'] = 2
                            cash -= shares_to_buy * close

            elif regime_green:
                if close > sma200 and rsi2 < 10:
                    target_investment = portfolio_value * allocation_per_tranche
                    if cash >= target_investment:
                        shares_to_buy = int(target_investment // close)
                        if shares_to_buy > 0:
                            active_positions[ticker] = {'shares': shares_to_buy, 'avg_price': close, 'bars_held': 0, 'tranches': 1}
                            cash -= shares_to_buy * close

    # Calculate final portfolio value
    final_date = valid_dates[-1]
    final_value = cash
    for tkr, pos in active_positions.items():
        if final_date in market_data[tkr].index:
            final_value += pos['shares'] * market_data[tkr].loc[final_date, 'close']

    # Generate Report Text
    total_trades = len(trade_history)
    wins = len([t for t in trade_history if t['PnL'] > 0])
    losses = len([t for t in trade_history if t['PnL'] <= 0])
    win_rate = (wins / total_trades * 100) if total_trades > 0 else 0
    net_profit = final_value - initial_capital

    print("\n" + "="*60)
    print(f"📈 REPORT: {scenario_name}")
    print("="*60)
    print(f"Period Tested:      {valid_dates[0].strftime('%Y-%m-%d')} to {final_date.strftime('%Y-%m-%d')} ({actual_lookback} Days)")
    print(f"Assets Traded:      {len(trade_universe)} Tickers")
    print("-" * 60)
    print(f"Net Profit:         ${net_profit:,.2f} ({(net_profit/initial_capital)*100:,.2f}%)")
    print(f"Max Drawdown:       -{max_drawdown*100:,.2f}%")
    print(f"Total Trades:       {total_trades}")
    print(f"Win Rate:           {win_rate:.2f}%  (Wins: {wins} | Losses: {losses})")
    print("="*60)

if __name__ == "__main__":
    data = fetch_and_prep_data()

    # SCENARIO 1: Full Universe, 7 Trading Days
    run_scenario(data, "Full Universe (Last 7 Days)", UNIVERSE, 7)

    # SCENARIO 2: Full Universe, 1 Year (Approx 252 Trading Days)
    run_scenario(data, "Full Universe (Last 1 Year)", UNIVERSE, 252)

    # SCENARIO 3: SPY Only, 1 Year (Approx 252 Trading Days)
    run_scenario(data, "SPY Only (Last 1 Year)", ["SPY"], 252)
