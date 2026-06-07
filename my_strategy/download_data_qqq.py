import yfinance as yf
import pandas as pd

def main():
    ticker = "QQQ"
    filename = "qqq_10yr_daily.csv"

    print(f"📡 Downloading 14+ Years of Daily {ticker} Data from Yahoo Finance...")

    # Download data from 2010
    df = yf.download(ticker, start="2010-01-01", interval="1d", progress=False)

    # YFinance recently started returning "Multi-Index" columns. We flatten them here.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Lowercase column names so they match our strategy scripts ('close', 'high', 'low', etc.)
    df.columns = [col.lower() for col in df.columns]

    # Save the data to a local CSV file
    df.to_csv(filename)
    print(f"✅ Success! Saved {len(df)} days of data to {filename}.")
    print("You can now read from this file instantly without using the internet.")

if __name__ == "__main__":
    main()
