"""
MarketRadar - Step 0: Automated data collection
Downloads daily OHLCV bars for every asset from Yahoo Finance (REST API via the
yfinance library) and stores them in ONE raw CSV with the same 10 columns as the
original dataset: date, open, high, low, close, volume, symbol, asset_name,
asset_type, region.

Run   : pip install yfinance pandas
        python src/collect_data.py
Output: data/raw/global_financial_markets_raw.csv
Re-run any time to refresh the data (basis for scheduled retraining).
"""
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

START = "2000-01-01"
OUT = Path("data/raw/global_financial_markets_raw.csv")

ASSETS = [
    ('^GSPC', 'S&P500', 'Stock Index'),
    ('^IXIC', 'NASDAQ', 'Stock Index'),
    ('^GDAXI', 'DAX', 'Stock Index'),
    ('^FTSE', 'FTSE100', 'Stock Index'),
    ('^N225', 'Nikkei225', 'Stock Index'),
    ('^HSI', 'HSI', 'Stock Index'),
    ('000001.SS', 'Shanghai', 'Stock Index'),
    ('^BSESN', 'SENSEX', 'Stock Index'),
    ('^NSEI', 'NIFTY50', 'Stock Index'),
    ('^KS11', 'KOSPI', 'Stock Index'),
    ('EURUSD=X', 'EUR/USD', 'Currency'),
    ('GBPUSD=X', 'GBP/USD', 'Currency'),
    ('JPYUSD=X', 'JPY/USD', 'Currency'),
    ('CNYUSD=X', 'CNY/USD', 'Currency'),
    ('INRUSD=X', 'INR/USD', 'Currency'),
    ('AUDUSD=X', 'AUD/USD', 'Currency'),
    ('CADUSD=X', 'CAD/USD', 'Currency'),
    ('CHFUSD=X', 'CHF/USD', 'Currency'),
    ('CL=F', 'Crude Oil (WTI)', 'Commodity'),
    ('BZ=F', 'Brent Crude', 'Commodity'),
    ('NG=F', 'Natural Gas', 'Commodity'),
    ('GC=F', 'Gold', 'Commodity'),
    ('SI=F', 'Silver', 'Commodity'),
    ('HG=F', 'Copper', 'Commodity'),
    ('ZC=F', 'Corn', 'Commodity'),
    ('ZW=F', 'Wheat', 'Commodity'),
    ('BTC-USD', 'Bitcoin', 'Cryptocurrency'),
    ('ETH-USD', 'Ethereum', 'Cryptocurrency'),
    ('BNB-USD', 'BNB', 'Cryptocurrency'),
    ('XRP-USD', 'Ripple', 'Cryptocurrency'),
    ('ADA-USD', 'Cardano', 'Cryptocurrency'),
    ('DOGE-USD', 'Dogecoin', 'Cryptocurrency'),
    ('SOL-USD', 'Solana', 'Cryptocurrency'),
    ('LTC-USD', 'Litecoin', 'Cryptocurrency'),
]


def download(symbol, name, kind, retries=3):
    for attempt in range(retries):
        try:
            df = yf.download(symbol, start=START, interval="1d",
                             auto_adjust=False, progress=False)
            if df.empty:
                raise ValueError("empty response")
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df.reset_index().rename(columns=str.lower)
            df = df[["date", "open", "high", "low", "close", "volume"]]
            df["symbol"], df["asset_name"], df["asset_type"] = symbol, name, kind
            df["region"] = "Global"
            return df
        except Exception as err:
            print(f"  {symbol}: attempt {attempt + 1} failed ({err})")
            time.sleep(2 * (attempt + 1))
    return None


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    frames, failed = [], []
    for symbol, name, kind in ASSETS:
        print(f"Downloading {symbol} ({name})")
        df = download(symbol, name, kind)
        (frames if df is not None else failed).append(df if df is not None else symbol)
    raw = pd.concat(frames, ignore_index=True)
    raw["date"] = pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d")
    raw = raw.drop_duplicates(["date", "symbol"]).sort_values(["symbol", "date"])
    raw.to_csv(OUT, index=False)
    print(f"Saved {len(raw):,} rows for {raw.symbol.nunique()} assets to {OUT}")
    if failed:
        print("Failed symbols:", failed)


if __name__ == "__main__":
    main()
