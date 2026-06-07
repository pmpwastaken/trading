import yfinance as yf
import pandas as pd
import os

# The exact same universe from your Regime Strategy
UNIVERSE = ["AAPL", "MSFT", "AMZN", "NVDA", "GOOGL", "META", "TSLA", "JPM", "JNJ", "V", "WMT", "PG", "MA", "UNH", "HD"]
MACRO = ["SPY", "^VIX"]

def main():
    # Create the folder if it doesn't exist
    os.makedirs("data_lake", exist_ok=True)

    tickers = UNIVERSE + MACRO
    print(f"📡 Building Local Data Lake for {len(tickers)} assets (14 Years of Data)...")

    for ticker in tickers:
        print(f"   -> Fetching {ticker}...")
        df = yf.download(ticker, start="2010-01-01", interval="1d", progress=False)

        # Flatten Multi-Index columns if yfinance returns them
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        # Remove the '^' from '^VIX' so it saves cleanly as 'VIX.csv'
        safe_ticker = ticker.replace("^", "")
        filepath = f"data_lake/{safe_ticker}.csv"

        # Save to CSV
        df.to_csv(filepath)

    print(f"\n✅ Data Lake successfully built! All {len(tickers)} files are saved in the 'data_lake/' folder.")

if __name__ == "__main__":
    main()
