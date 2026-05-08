import os
 
import numpy as np
import yfinance as yf
 
 
def download_ticker(ticker: str) -> None:
    t = yf.Ticker(ticker)
 
    # Raw OHLCV (unadjusted) + split factor
    raw = t.history(start="1900-01-01", auto_adjust=False, actions=True)
 
    if raw.empty:
        raise ValueError(f"No data found for ticker: {ticker}")
 
    if raw.index.tz is not None:
        raw.index = raw.index.tz_localize(None)
    raw.index = raw.index.normalize()
    raw.index.name = "Date"
 
    # --- capitalizing adjustment ---
    # Build a daily total-return multiplier:
    #   on ex-div days: reinvested return = dividend / previous close
    #   on split days:  price is already scaled by yfinance via Stock Splits column
    #
    # We forward-compound from day 0, so the FIRST price is the "true" starting
    # point and all subsequent prices reflect both price moves and distributions.
 
    close = raw["Close"].values.astype(float)
    dividends = raw["Dividends"].values.astype(float)
    splits = raw["Stock Splits"].values.astype(float)
 
    # Daily adjustment multipliers (start at 1.0 for day 0)
    multipliers = np.ones(len(close))
    for i in range(1, len(close)):
        prev_close = close[i - 1]
        # Split: scale price up (raw prices are pre-split on that day)
        split = splits[i] if splits[i] > 0 else 1.0
        # Dividend reinvested: adds div/prev_close to the daily return
        div_reinvest = 1.0 + dividends[i] / prev_close if prev_close > 0 else 1.0
        multipliers[i] = multipliers[i - 1] * split * div_reinvest
 
    # Normalise so that multipliers[0] == 1 (first price stays unchanged)
    multipliers /= multipliers[0]
 
    # Apply to OHLC
    df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
    for col in ("Open", "High", "Low", "Close"):
        df[col] = df[col].values * multipliers
 
    df["Volume"] = df["Volume"].fillna(0).astype("int64")
 
    output_path = os.path.join(os.path.dirname(__file__), "history", f"{ticker}.csv")
    df.to_csv(output_path)
    print(f"Saved {len(df)} rows to {output_path}")
    print(f"Date range: {df.index[0].date()} → {df.index[-1].date()}")
 
 
if __name__ == "__main__":
    tickers = ["^NDX"]
    for ticker in tickers:
        download_ticker(ticker)
 