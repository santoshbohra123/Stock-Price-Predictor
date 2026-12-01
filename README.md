# Stock Price Predictor

A machine learning project built using Python and Scikit-Learn to predict future stock closing prices based on historical market data and technical indicators (moving averages, daily returns, and volatility).

## Project Structure
- `stock_price_predictor.py`: Main script to fetch historical stock data, engineer features, train a Linear Regression model, evaluate accuracy, and save the prediction plot.
- `requirements.txt`: Required Python dependencies.
- `stock_prediction.png`: Generated chart comparing actual vs. predicted closing prices (created after running the script).

## How to Run in VS Code

1. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the script:
   ```bash
   python stock_price_predictor.py
   ```

4. Enter a stock ticker when prompted (e.g., `AAPL`, `MSFT`, `RELIANCE.NS`, `TCS.NS`) or press Enter to use `AAPL`.

## Disclaimer
This project is created for educational and internship purposes only and does not constitute financial advice.
