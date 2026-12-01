import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    import yfinance as yf
    HAS_YFINANCE = True
except ImportError:
    HAS_YFINANCE = False


def fetch_stock_data(ticker: str = "AAPL", period: str = "2y") -> pd.DataFrame:
    """Historical stock data fetch karta hai; fail hone par synthetic data banata hai."""
    if HAS_YFINANCE:
        try:
            df = yf.download(ticker, period=period, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            if not df.empty and "Close" in df.columns:
                df = df[["Open", "High", "Low", "Close", "Volume"]].dropna().copy()
                df["Source"] = f"yfinance ({ticker})"
                return df
        except Exception as exc:
            print(f"[Info] yfinance fetch issue ({exc}). Using fallback historical data.")

    # Fallback realistic historical series if offline or ticker unavailable
    rng = np.random.default_rng(42)
    dates = pd.bdate_range(start="2024-01-01", periods=300)
    returns = rng.normal(loc=0.0008, scale=0.015, size=len(dates))
    close = 150.0 * np.cumprod(1 + returns)
    high = close * (1 + rng.uniform(0.002, 0.02, size=len(dates)))
    low = close * (1 - rng.uniform(0.002, 0.02, size=len(dates)))
    open_p = np.roll(close, 1)
    open_p[0] = close[0]
    volume = rng.integers(20_000_000, 80_000_000, size=len(dates))

    return pd.DataFrame(
        {
            "Open": open_p,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": volume,
            "Source": "Synthetic Fallback Data",
        },
        index=dates,
    )


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Time-series features aur next-day target ('Target_Next_Close') banata hai."""
    data = df.copy()
    data["Return_1d"] = data["Close"].pct_change()
    data["MA_5"] = data["Close"].rolling(window=5).mean()
    data["MA_10"] = data["Close"].rolling(window=10).mean()
    data["MA_20"] = data["Close"].rolling(window=20).mean()
    data["Volatility_10"] = data["Return_1d"].rolling(window=10).std()
    data["High_Low_Spread"] = (data["High"] - data["Low"]) / data["Close"]

    # Next trading day ka closing price predict karna hai
    data["Target_Next_Close"] = data["Close"].shift(-1)
    return data


def train_and_evaluate(data: pd.DataFrame):
    feature_cols = [
        "Close",
        "Open",
        "High",
        "Low",
        "Volume",
        "MA_5",
        "MA_10",
        "MA_20",
        "Volatility_10",
        "High_Low_Spread",
    ]

    latest_features_df = data.dropna(subset=feature_cols).tail(1)
    train_ready = data.dropna(subset=feature_cols + ["Target_Next_Close"]).copy()

    X = train_ready[feature_cols]
    y = train_ready["Target_Next_Close"]

    # Time-series ke liye chronological 80/20 split
    split_idx = int(len(train_ready) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    test_dates = train_ready.index[split_idx:]

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    next_day_pred = float(model.predict(latest_features_df[feature_cols])[0])
    last_close = float(latest_features_df["Close"].iloc[0])

    return model, test_dates, y_test, y_pred, mae, rmse, r2, last_close, next_day_pred


def plot_results(test_dates, y_test, y_pred, ticker: str, output_file: str = "stock_prediction.png"):
    plt.figure(figsize=(11, 5.5))
    plt.plot(test_dates, y_test.values, label="Actual Next Close", linewidth=2)
    plt.plot(test_dates, y_pred, label="Predicted Next Close (Linear Regression)", linewidth=2, linestyle="--")
    plt.title(f"{ticker} Stock Price Prediction (Actual vs Predicted)")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_file, dpi=150)
    plt.close()


def main():
    ticker = input("Enter Stock Ticker (default AAPL, e.g., RELIANCE.NS, TCS.NS, MSFT): ").strip().upper()
    if not ticker:
        ticker = "AAPL"

    raw_df = fetch_stock_data(ticker=ticker, period="2y")
    featured_df = build_features(raw_df)
    _, test_dates, y_test, y_pred, mae, rmse, r2, last_close, next_day_pred = train_and_evaluate(featured_df)
    plot_results(test_dates, y_test, y_pred, ticker=ticker)

    change_pct = ((next_day_pred - last_close) / last_close) * 100

    print("\n=== Stock Price Predictor Results ===")
    print(f"Data Source         : {raw_df['Source'].iloc[0]}")
    print(f"Ticker              : {ticker}")
    print(f"MAE                 : {mae:.4f}")
    print(f"RMSE                : {rmse:.4f}")
    print(f"R2 Score            : {r2:.4f}")
    print(f"Latest Close Price  : {last_close:.2f}")
    print(f"Predicted Next Close: {next_day_pred:.2f} ({change_pct:+.2f}%)")
    print("Graph saved as      : stock_prediction.png")


if __name__ == "__main__":
    main()
