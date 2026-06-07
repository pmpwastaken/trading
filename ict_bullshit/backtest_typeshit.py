import pandas as pd
import numpy as np
import yfinance as yf
import talib
import warnings

warnings.simplefilter(action='ignore', category=pd.errors.PerformanceWarning)

def fetch_intraday_data():
    print("📡 Downloading 1m Data for NQ Futures (7 Days)...")
    df = yf.download("NQ=F", interval="1m", period="7d", progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [col.lower() for col in df.columns]
    return df.dropna()

def prepare_data(df):
    print("🧮 Calculating Base Order Flow (CVD) and Volatility (ATR)...")
    df['Price_Change'] = df['close'] - df['open']
    # Delta Proxy: Positive volume on green candles, negative on red candles
    df['Delta'] = np.where(df['Price_Change'] > 0, df['volume'], np.where(df['Price_Change'] < 0, -df['volume'], 0))
    df['CVD'] = df['Delta'].cumsum()
    df['ATR'] = talib.ATR(df['high'], df['low'], df['close'], timeperiod=14)
    return df

def run_smc_backtest(df):
    print("⏳ Executing Strictly-Causal SMC Engine (Zero Lookahead Bias)...")

    capital = 50000.0
    initial_capital = capital
    risk_percent = 0.02

    position = None
    entry_price = sl = tp = 0
    contracts = 0
    trades = []

    # State tracking variables
    swing_lookback = 10
    last_swing_high = last_swing_low = df['close'].iloc[0]
    last_sh_idx = last_sl_idx = 0

    # FRVP and Institutional Leg Tracking
    current_leg_dir = 0 # 1 for Bullish, -1 for Bearish
    fib_62 = fib_79 = poc = vah = val = ob_level = 0

    # Fast array access
    highs = df['high'].values
    lows = df['low'].values
    closes = df['close'].values
    vols = df['volume'].values
    cvds = df['CVD'].values
    atrs = df['ATR'].values

    for i in range(swing_lookback * 2, len(df)):
        # -----------------------------------------------------------
        # 1. TRADE MANAGEMENT (Check Stops and Targets first)
        # -----------------------------------------------------------
        curr_high = highs[i]
        curr_low = lows[i]
        curr_close = closes[i]
        timestamp = df.index[i]

        if position == "LONG":
            if curr_low <= sl:
                loss = sl - entry_price
                capital -= (loss * 20 * contracts)
                trades.append({'Time': timestamp, 'Type': 'LONG', 'Result': 'LOSS', 'PnL': -(loss * 20 * contracts)})
                position = None
            elif curr_high >= tp:
                profit = tp - entry_price
                capital += (profit * 20 * contracts)
                trades.append({'Time': timestamp, 'Type': 'LONG', 'Result': 'WIN', 'PnL': (profit * 20 * contracts)})
                position = None

        elif position == "SHORT":
            if curr_high >= sl:
                loss = entry_price - sl
                capital -= (loss * 20 * contracts)
                trades.append({'Time': timestamp, 'Type': 'SHORT', 'Result': 'LOSS', 'PnL': -(loss * 20 * contracts)})
                position = None
            elif curr_low <= tp:
                profit = entry_price - tp
                capital += (profit * 20 * contracts)
                trades.append({'Time': timestamp, 'Type': 'SHORT', 'Result': 'WIN', 'PnL': (profit * 20 * contracts)})
                position = None

        # -----------------------------------------------------------
        # 2. STRICTLY CAUSAL MARKET STRUCTURE UPDATES
        # -----------------------------------------------------------
        # Check if the bar 'swing_lookback' ago was a swing high/low
        check_idx = i - swing_lookback

        window_highs = highs[i - (swing_lookback * 2) : i + 1]
        window_lows = lows[i - (swing_lookback * 2) : i + 1]

        is_swing_high = highs[check_idx] == np.max(window_highs)
        is_swing_low = lows[check_idx] == np.min(window_lows)

        new_leg_formed = False

        if is_swing_high and highs[check_idx] != last_swing_high:
            last_swing_high = highs[check_idx]
            last_sh_idx = check_idx
            # If we were in a bullish leg (Low to High), this caps it.
            if last_sh_idx > last_sl_idx:
                current_leg_dir = 1
                new_leg_formed = True

        if is_swing_low and lows[check_idx] != last_swing_low:
            last_swing_low = lows[check_idx]
            last_sl_idx = check_idx
            # If we were in a bearish leg (High to Low), this caps it.
            if last_sl_idx > last_sh_idx:
                current_leg_dir = -1
                new_leg_formed = True

        # -----------------------------------------------------------
        # 3. FIXED RANGE VOLUME PROFILE (FRVP) & FIBONACCI
        # -----------------------------------------------------------
        # Only recalculate heavy metrics when a new institutional leg is confirmed
        if new_leg_formed:
            start_idx = min(last_sh_idx, last_sl_idx)
            end_idx = max(last_sh_idx, last_sl_idx)

            if end_idx > start_idx:
                leg_closes = closes[start_idx:end_idx]
                leg_vols = vols[start_idx:end_idx]

                # Dynamic Fibonacci
                leg_range = last_swing_high - last_swing_low
                if current_leg_dir == 1: # Bullish Leg -> We want to Buy the Pullback (Discount)
                    fib_62 = last_swing_low + (leg_range * 0.382)
                    fib_79 = last_swing_low + (leg_range * 0.214)
                else: # Bearish Leg -> We want to Sell the Bounce (Premium)
                    fib_62 = last_swing_high - (leg_range * 0.382)
                    fib_79 = last_swing_high - (leg_range * 0.214)

                # Approximate FRVP
                price_bins = np.round(leg_closes / 0.5) * 0.5
                profile = pd.Series(leg_vols).groupby(price_bins).sum()

                if not profile.empty:
                    poc = profile.idxmax()
                    # Value Area (70% of volume)
                    sorted_profile = profile.sort_values(ascending=False)
                    total_vol = profile.sum()
                    cum_vol = 0
                    va_bins = []
                    for price_level, vol in sorted_profile.items():
                        va_bins.append(price_level)
                        cum_vol += vol
                        if cum_vol >= total_vol * 0.70:
                            break
                    vah = max(va_bins)
                    val = min(va_bins)

        # -----------------------------------------------------------
        # 4. SNIPER ENTRY CONFLUENCE
        # -----------------------------------------------------------
        if position is None and poc != 0:

            # CVD Divergence Check (Order Flow Proxy over last 5 mins)
            cvd_trend = cvds[i] - cvds[i-5]
            price_trend = closes[i] - closes[i-5]

            bullish_cvd_div = cvd_trend > 0 and price_trend < 0
            bearish_cvd_div = cvd_trend < 0 and price_trend > 0

            # 🟢 LONG SETUP
            if current_leg_dir == 1:
                # Inside Discount Fib Zone
                in_discount = fib_79 <= curr_close <= fib_62
                # Touching Key FRVP Level (VAL or POC)
                touching_level = abs(curr_close - val) <= atrs[i] or abs(curr_close - poc) <= atrs[i]

                if in_discount and touching_level and bullish_cvd_div:
                    entry_price = curr_close
                    sl = last_swing_low - atrs[i] # Stop loss safely below the swing low
                    tp = poc if curr_close < poc else last_swing_high # Target POC or high

                    risk = entry_price - sl
                    if risk > 0:
                        contracts = max(1, int((capital * risk_percent) / (risk * 20)))
                        position = "LONG"

            # 🔴 SHORT SETUP
            elif current_leg_dir == -1:
                # Inside Premium Fib Zone
                in_premium = fib_62 <= curr_close <= fib_79
                # Touching Key FRVP Level (VAH or POC)
                touching_level = abs(curr_close - vah) <= atrs[i] or abs(curr_close - poc) <= atrs[i]

                if in_premium and touching_level and bearish_cvd_div:
                    entry_price = curr_close
                    sl = last_swing_high + atrs[i] # Stop loss safely above the swing high
                    tp = poc if curr_close > poc else last_swing_low # Target POC or low

                    risk = sl - entry_price
                    if risk > 0:
                        contracts = max(1, int((capital * risk_percent) / (risk * 20)))
                        position = "SHORT"

    # -----------------------------------------------------------
    # 5. GENERATE REPORT
    # -----------------------------------------------------------
    total = len(trades)
    wins = len([t for t in trades if t['Result'] == 'WIN'])
    losses = len([t for t in trades if t['Result'] == 'LOSS'])
    win_rate = (wins / total * 100) if total > 0 else 0
    net_profit = capital - initial_capital

    print("\n" + "="*60)
    print("📊 ALGORITHMIC SMC & ORDER FLOW BACKTEST REPORT")
    print("="*60)
    print(f"Logic: True Causal Market Structure + FRVP + Fib + CVD Div")
    print("-" * 60)
    print(f"Total Trades Taken: {total}")
    print(f"Win Rate:           {win_rate:.2f}%  (Wins: {wins} | Losses: {losses})")
    print(f"Net Profit:         ${net_profit:,.2f}")
    print(f"Ending Capital:     ${capital:,.2f}")
    print("="*60 + "\n")

    if total == 0:
        print("⚠️ Note: Institutional confluence criteria is extremely strict.")
        print("Waiting for Fib + FRVP + Orderflow simultaneously yields very few entries.")

if __name__ == "__main__":
    data = fetch_intraday_data()
    data = prepare_data(data)
    run_smc_backtest(data)
