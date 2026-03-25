import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

st.set_page_config(page_title="Simple Stock Predictor", layout="wide")
st.title("📈 Simple Stock Predictor (Streamlit)")
st.write("Enter a ticker symbol, pick a date range, and the app will train a simple model to forecast closing prices.")


with st.sidebar:
    st.header("Configuration")
    ticker = st.text_input("Ticker (e.g. AAPL)", value="AAPL")
    start_date = st.date_input("Start date", value=datetime.now() - timedelta(days=365*3))
    end_date = st.date_input("End date", value=datetime.now())
    n_lags = st.slider("Number of lag days (window)", min_value=1, max_value=30, value=5)
    forecast_days = st.slider("Days to forecast into future", 1, 30, 7)
    retrain = st.button("Download & Train")

if not ticker:
    st.warning("Please enter a ticker symbol on the left sidebar.")
    st.stop()

@st.cache_data
def load_data(ticker, start, end):
    df = yf.download(ticker, start=start, end=end)
    if df.empty:
        return None
    df = df[['Close']].dropna()
    return df

if retrain:
    with st.spinner("Downloading data..."):
        df = load_data(ticker, start_date, end_date + timedelta(days=1))

    if df is None or df.empty:
        st.error("No data found for that ticker / date range. Try a different ticker or expand the range.")
        st.stop()

    st.subheader(f"Historical closing prices for {ticker}")
    st.line_chart(df['Close'])

   
    def make_lag_features(series, n_lags):
        X = []
        y = []
        for i in range(n_lags, len(series)):
            X.append(series[i - n_lags:i])
            y.append(series[i])
        X = np.array(X)
        y = np.array(y)
        return X.reshape(X.shape[0], -1), y  # reshape to 2D

    series = df['Close'].values
    X, y = make_lag_features(series, n_lags)

    # Train/test split (80/20)
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # Fit a simple linear regression
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Evaluate on test set
    y_pred_test = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred_test)
    st.write(f"Test MSE: {mse:.4f}")

    # Prepare dataframe to show predictions vs actual on the test portion
    test_index = df.index[n_lags + split: n_lags + split + len(y_test)]
    results_df = pd.DataFrame({
        'Actual': y_test.ravel(),
        'Predicted': y_pred_test.ravel(),
    }, index=test_index)

    st.subheader("Model performance on holdout (test) set")
    st.line_chart(results_df)

    # Forecast into the future by rolling predictions
    last_window = series[-n_lags:].tolist()
    future_preds = []
    for _ in range(forecast_days):
        x_in = np.array(last_window[-n_lags:]).reshape(1, -1)
        next_pred = model.predict(x_in)[0]
        future_preds.append(next_pred)
        last_window.append(next_pred)

    future_index = pd.bdate_range(start=df.index[-1] + pd.Timedelta(days=1), periods=forecast_days)
    forecast_df = pd.DataFrame({'Forecast': future_preds}, index=future_index)

    st.subheader(f"{forecast_days}-day forecast for {ticker}")
    combined = pd.concat([df['Close'], forecast_df['Forecast']], axis=0)

    # Plot historical + forecast
    fig, ax = plt.subplots()
    ax.plot(df.index, df['Close'], label='Historical Close')
    ax.plot(forecast_df.index, forecast_df['Forecast'], label='Forecast', linestyle='--')
    ax.set_xlabel('Date')
    ax.set_ylabel('Price')
    ax.legend()
    st.pyplot(fig)

    # Show tables and allow download
    st.subheader("Forecast values")
    st.dataframe(forecast_df)

    csv = forecast_df.to_csv().encode('utf-8')
    st.download_button(label="Download forecast as CSV", data=csv, file_name=f"{ticker}_forecast.csv", mime='text/csv')

    st.success("Done! You can change parameters and retrain.")
else:
    st.info("Configure the ticker, dates and options in the left sidebar, then click 'Download & Train' to run the predictor.")

# Footer / notes
st.markdown("---")
st.write("**Notes:** This is an extremely simple forecasting demo that uses lagged linear regression on past closing prices. It's for educational/demo purposes only, not financial advice. For better results consider feature engineering (volume, indicators), more advanced models (XGBoost, LSTM), or proper cross-validation.")