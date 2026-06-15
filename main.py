from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import os

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

# FLASK APP

app = Flask(__name__)

# LOAD DATASET

df = pd.read_csv("stock_prices_daily.csv")

# Handle timezones safely

df["Date"] = pd.to_datetime(
    df["Date"],
    utc=True,
    errors="coerce"
)

df["Date"] = df["Date"].dt.tz_localize(None)

df.dropna(subset=["Date"], inplace=True)

if "Adj_Close" in df.columns:
    PRICE_COL = "Adj_Close"
else:
    PRICE_COL = "Close"

# Company list

companies = sorted(
    df["Company_Name"]
    .dropna()
    .unique()
)

# CALCULATIONS

def calculate_metrics(stock_df):

    stock_df = stock_df.copy()

    stock_df.sort_values(
        "Date",
        inplace=True
    )

    stock_df["Return"] = np.log(
        stock_df[PRICE_COL]
        /
        stock_df[PRICE_COL].shift(1)
    )

    stock_df["Volatility"] = (
        stock_df["Return"]
        .rolling(
            30,
            min_periods=5
        )
        .std()
    )

    stock_df["Predicted_Volatility"] = (
        stock_df["Volatility"]
        .rolling(
            30,
            min_periods=5
        )
        .mean()
    )

    stock_df["MA20"] = (
        stock_df[PRICE_COL]
        .rolling(
            20,
            min_periods=1
        )
        .mean()
    )

    stock_df["MA50"] = (
        stock_df[PRICE_COL]
        .rolling(
            50,
            min_periods=1
        )
        .mean()
    )

    stock_df["MA200"] = (
        stock_df[PRICE_COL]
        .rolling(
            200,
            min_periods=1
        )
        .mean()
    )

    return stock_df

# RISK CLASSIFICATION

def classify_risk(vol):

    if pd.isna(vol):
        return "Unknown"

    if vol < 0.015:
        return "Low"

    elif vol < 0.03:
        return "Medium"

    return "High"

# GRAPH
def generate_graphs(stock_df):

    os.makedirs(
        "static/graphs",
        exist_ok=True
    )

    plt.style.use("dark_background")

    # PRICE TREND

    plt.figure(figsize=(10,4))

    plt.plot(
        stock_df["Date"],
        stock_df[PRICE_COL]
    )

    plt.title("Price Trend")

    plt.tight_layout()

    plt.savefig(
        "static/graphs/price.png"
    )

    plt.close()

    # VOLUME

    plt.figure(figsize=(10,4))

    plt.plot(
        stock_df["Date"],
        stock_df["Volume"]
    )

    plt.title("Volume Trend")

    plt.tight_layout()

    plt.savefig(
        "static/graphs/volume.png"
    )

    plt.close()

    # VOLATILITY

    plt.figure(figsize=(10,4))

    plt.plot(
        stock_df["Date"],
        stock_df["Volatility"]
    )

    plt.title("Volatility Trend")

    plt.tight_layout()

    plt.savefig(
        "static/graphs/volatility.png"
    )

    plt.close()

    # MOVING AVERAGES

    plt.figure(figsize=(10,4))

    plt.plot(
        stock_df["Date"],
        stock_df[PRICE_COL],
        label="Price"
    )

    plt.plot(
        stock_df["Date"],
        stock_df["MA20"],
        label="MA20"
    )

    plt.plot(
        stock_df["Date"],
        stock_df["MA50"],
        label="MA50"
    )

    plt.plot(
        stock_df["Date"],
        stock_df["MA200"],
        label="MA200"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        "static/graphs/ma.png"
    )

    plt.close()

    # RETURNS

    plt.figure(figsize=(8,4))

    sns.histplot(
        stock_df["Return"].dropna(),
        kde=True
    )

    plt.tight_layout()

    plt.savefig(
        "static/graphs/returns.png"
    )

    plt.close()

    # PREDICTION

    plt.figure(figsize=(10,4))

    plt.plot(
        stock_df["Date"],
        stock_df["Volatility"],
        label="Actual"
    )

    plt.plot(
        stock_df["Date"],
        stock_df["Predicted_Volatility"],
        label="Predicted"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        "static/graphs/prediction.png"
    )

    plt.close()

# HOME PAGE

@app.route("/")
def home():

    return render_template(
        "index.html",
        companies=companies
    )

# DASHBOARD PAGE

@app.route(
    "/dashboard",
    methods=["POST"]
)
def dashboard():

    company = request.form.get(
        "company"
    )

    stock_df = (
        df[
            df["Company_Name"] == company
        ]
        .copy()
    )

    if stock_df.empty:

        return (
            f"Company '{company}' "
            f"not found."
        )

    stock_df = calculate_metrics(
        stock_df
    )

    generate_graphs(
        stock_df
    )

    latest = stock_df.iloc[-1]

    vol_series = (
        stock_df["Volatility"]
        .dropna()
    )

    pred_series = (
        stock_df[
            "Predicted_Volatility"
        ]
        .dropna()
    )

    current_vol = (
        vol_series.iloc[-1]
        if len(vol_series)
        else 0
    )

    predicted_vol = (
        pred_series.iloc[-1]
        if len(pred_series)
        else 0
    )

    # 52 Week Stats

    high_52 = (
        stock_df["High"]
        .tail(252)
        .max()
    )

    low_52 = (
        stock_df["Low"]
        .tail(252)
        .min()
    )

    avg_volume = int(
        stock_df["Volume"]
        .tail(252)
        .mean()
    )

    return render_template(

        "dashboard.html",

        company=company,

        ticker=latest["Ticker"],

        sector=latest["Sector"],

        industry=latest["Industry"],

        price=round(
            latest[PRICE_COL],
            2
        ),

        volume=f"{int(latest['Volume']):,}",

        avg_volume=f"{avg_volume:,}",

        volatility=round(
            current_vol,
            4
        ),

        predicted=round(
            predicted_vol,
            4
        ),

        risk=classify_risk(
            predicted_vol
        ),

        high_52=round(
            high_52,
            2
        ),

        low_52=round(
            low_52,
            2
        )
    )

# PORTFOLIO PAGE

@app.route("/portfolio")
def portfolio():

    return render_template(
        "portfolio.html",
        companies=companies
    )
@app.route(
    "/compare",
    methods=["POST"]
)
def compare():

    selected = request.form.getlist(
        "companies"
    )

    if len(selected) == 0:

        return (
            "Please select at least "
            "one company."
        )

    results = []

    for company in selected:

        stock_df = (
            df[
                df["Company_Name"] == company
            ]
            .copy()
        )

        if stock_df.empty:
            continue

        stock_df = calculate_metrics(
            stock_df
        )

        latest = stock_df.iloc[-1]

        returns = (
            stock_df["Return"]
            .dropna()
        )

        volatility = (
            stock_df["Volatility"]
            .dropna()
        )

        avg_return = (
            returns.mean() * 100
            if len(returns)
            else 0
        )

        avg_volatility = (
            volatility.mean() * 100
            if len(volatility)
            else 0
        )

        results.append({

            "company": company,

            "price": round(
                latest[PRICE_COL],
                2
            ),

            "return": round(
                avg_return,
                2
            ),

            "volatility": round(
                avg_volatility,
                2
            ),

            "risk": classify_risk(
                avg_volatility / 100
            )
        })

    return render_template(
        "comparison.html",
        results=results
    )

# RUN APP

if __name__ == "__main__":

    os.makedirs(
        "static/graphs",
        exist_ok=True
    )

    app.run(
        debug=True
    )