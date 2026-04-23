import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
import math

# ======================
# TITLE
# ======================
st.title("AI Inventory Optimization & Dynamic Pricing System")
st.write("Forecasting Model Used: ARIMA")

# ======================
# FILE UPLOAD (FIXED KEY ERROR)
# ======================
uploaded_file = st.file_uploader("Upload your sales data CSV", type=["csv"], key="file1")

if uploaded_file is not None:

    data = pd.read_csv(uploaded_file)

    st.write("Columns in file:", data.columns)

    # ======================
    # COLUMN DETECTION
    # ======================
    data.columns = data.columns.str.lower()
    possible_names = ["sales", "sale", "sold", "units", "items"]

    sales_column = None
    for col in possible_names:
        if col in data.columns:
            sales_column = col
            break

    if sales_column is None:
        sales_column = data.columns[0]

    st.success(f"Using column: {sales_column}")

    sales_data = data[sales_column]

    # ======================
    # SALES VISUALIZATION
    # ======================
    st.subheader("Sales Visualization")
    st.line_chart(sales_data)
    st.bar_chart(sales_data)

    # ======================
    # FORECASTING
    # ======================
    st.subheader("Demand Forecasting")

    model = ARIMA(sales_data, order=(1,1,1))
    model_fit = model.fit()

    forecast = model_fit.forecast(steps=3)

    st.write("Forecast Values:")
    st.write(forecast)

    # Graph
    st.subheader("Forecast Graph")

    plt.figure()
    plt.plot(sales_data, label="Actual Sales")
    plt.plot(range(len(sales_data), len(sales_data)+3), forecast, label="Forecast")
    plt.legend()

    st.pyplot(plt)

    # ======================
    # MODEL EVALUATION
    # ======================
    st.subheader("Model Evaluation")

    train = sales_data[:-3]
    test = sales_data[-3:]

    model2 = ARIMA(train, order=(1,1,1)).fit()
    pred = model2.forecast(steps=3)

    mae = mean_absolute_error(test, pred)
    rmse = np.sqrt(mean_squared_error(test, pred))

    st.write(f"MAE: {round(mae,2)}")
    st.write(f"RMSE: {round(rmse,2)}")

    # ======================
    # DYNAMIC PRICING
    # ======================
    st.subheader("Dynamic Pricing")

    avg_demand = sales_data.mean()
    suggested_price = round(avg_demand * 1.2, 2)

    st.success(f"Suggested Price: {suggested_price}")

    # ======================
    # EOQ (Inventory)
    # ======================
    st.subheader("Inventory Optimization (EOQ)")

    demand = sales_data.sum()
    ordering_cost = 50
    holding_cost = 2

    eoq = math.sqrt((2 * demand * ordering_cost) / holding_cost)

    st.success(f"EOQ (Optimal Stock): {round(eoq,2)}")

    # ======================
    # CHATBOT
    # ======================
    st.subheader("AI Chatbot Explanation")

    user_query = st.text_input("Ask about demand, price, stock, model, forecast, error", key="chat1")

    if user_query:

        q = user_query.lower()

        if "demand" in q:
            st.write(f"Average demand is {round(avg_demand,2)} units.")

        elif "price" in q:
            st.write(f"Suggested price is {suggested_price} based on demand.")

        elif "stock" in q or "inventory" in q:
            st.write(f"Optimal stock level (EOQ) is {round(eoq,2)} units.")

        elif "model" in q:
            st.write("We are using ARIMA model for forecasting.")

        elif "mae" in q:
            st.write(f"MAE is {round(mae,2)} showing average error.")

        elif "rmse" in q:
            st.write(f"RMSE is {round(rmse,2)} showing squared error impact.")

        elif "forecast" in q:
            st.write("Forecast predicts future demand based on past sales.")

        elif "error" in q:
            st.write(f"MAE: {round(mae,2)}, RMSE: {round(rmse,2)}")

        else:
            st.write("I can explain demand, price, stock, model, forecast, MAE, RMSE.")