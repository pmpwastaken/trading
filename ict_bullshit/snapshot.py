import pandas as pd
import numpy as np
import talib
from openbb import obb
import warnings
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Suppress pandas warnings
warnings.simplefilter(action='ignore', category=pd.errors.PerformanceWarning)

def main():
    print("📡 Fetching absolute latest market data for NQ Futures...")
    try:
        df = obb.equity.price.historical(symbol="NQ=F", provider="yfinance", interval="1m", limit=200).to_df()

        # 1. Calculate indicators
        df['Typical_Price'] = (df['high'] + df['low'] + df['close']) / 3
        df['Cumulative_Volume'] = df['volume'].cumsum()
        df['Cumulative_PV'] = (df['Typical_Price'] * df['volume']).cumsum()
        df['VWAP'] = df['Cumulative_PV'] / df['Cumulative_Volume']

        df['VWAP_Std'] = df['Typical_Price'].rolling(window=50).std()
        df['VWAP_Upper'] = df['VWAP'] + (df['VWAP_Std'] * 2)
        df['VWAP_Lower'] = df['VWAP'] - (df['VWAP_Std'] * 2)

        df['Price_Change'] = df['close'] - df['open']
        df['Delta'] = np.where(df['Price_Change'] > 0, df['volume'], np.where(df['Price_Change'] < 0, -df['volume'], 0))
        df['CVD'] = df['Delta'].cumsum()

        df['Price_Bin'] = np.round(df['close'] / 5) * 5
        poc = df.groupby('Price_Bin')['volume'].sum().idxmax()

        print("🎨 Generating 4K Chart Layout...")
        # 2. Build the chart layout
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                            row_heights=[0.7, 0.3], vertical_spacing=0.03,
                            subplot_titles=('NQ Futures (1m) - Market Structure', 'Cumulative Volume Delta (CVD)'))

        fig.add_trace(go.Candlestick(x=df.index, open=df['open'], high=df['high'], low=df['low'], close=df['close'], name='Price'), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df['VWAP'], line=dict(color='blue', width=2), name='VWAP'), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df['VWAP_Upper'], line=dict(color='red', width=1, dash='dash'), name='Upper Band'), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df['VWAP_Lower'], line=dict(color='green', width=1, dash='dash'), name='Lower Band'), row=1, col=1)
        fig.add_hline(y=poc, line_dash="solid", line_color="orange", annotation_text="POC", row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df['CVD'], fill='tozeroy', line=dict(color='purple'), name='CVD'), row=2, col=1)

        fig.update_layout(template='plotly_dark', xaxis_rangeslider_visible=False, height=1080, width=1920)

        # 3. Export high-quality image
        output_image = "nq_snapshot.png"
        print(f"📸 Saving image to {output_image}...")
        fig.write_image(output_image, scale=2)
        print("✅ Done! Image created successfully.")

    except Exception as e:
        print(f"❌ Error generating snapshot: {e}")

if __name__ == "__main__":
    main()
