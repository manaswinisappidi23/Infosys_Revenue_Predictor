import streamlit as st
import pandas as pd
import pickle
import plotly.express as px
import plotly.graph_objects as go

# Page config
st.set_page_config(
    page_title="Infosys Revenue Predictor",
    page_icon="📈",
    layout="wide"
)

# Load data
df = pd.read_csv("quarterly_results.csv")

# Load model
model = pickle.load(open("infosys_model.pkl", "rb"))

# Title
st.title("📈 Infosys Quarterly Revenue Predictor")
st.markdown("Forecast future revenue using Machine Learning")

# Sidebar
st.sidebar.header("Project Information")
st.sidebar.write("""
This project predicts Infosys quarterly revenue
using historical financial data and Linear Regression.
""")

# Metrics
col1, col2, col3 = st.columns(3)

current_rev = df["Revenue"].iloc[-1]
avg_rev = df["Revenue"].mean()

growth = (
    (df["Revenue"].iloc[-1] -
     df["Revenue"].iloc[-2])
    / df["Revenue"].iloc[-2]
) * 100

col1.metric("Latest Revenue", f"₹ {current_rev:,.0f} Cr")
col2.metric("Average Revenue", f"₹ {avg_rev:,.0f} Cr")
col3.metric("Growth Rate", f"{growth:.2f}%")

st.divider()

# Revenue trend chart
st.subheader("Revenue Trend")

fig = px.line(
    df,
    x="Quarter",
    y="Revenue",
    markers=True,
    title="Infosys Quarterly Revenue"
)

st.plotly_chart(fig, use_container_width=True)

# Prediction Section
st.subheader("Predict Future Revenue")

quarter = st.number_input(
    "Enter Future Quarter Number",
    min_value=1,
    step=1
)

if st.button("Predict Revenue"):

    prediction = model.predict([[quarter]])[0]

    st.success(
        f"Predicted Revenue: ₹ {prediction:,.2f} Crores"
    )

    # Forecast chart
    future_df = pd.DataFrame({
        "Quarter": [quarter],
        "Revenue": [prediction]
    })

    fig2 = go.Figure()

    fig2.add_trace(
        go.Scatter(
            x=df["Quarter"],
            y=df["Revenue"],
            mode="lines+markers",
            name="Historical Revenue"
        )
    )

    fig2.add_trace(
        go.Scatter(
            x=future_df["Quarter"],
            y=future_df["Revenue"],
            mode="markers",
            marker=dict(size=15),
            name="Prediction"
        )
    )

    st.plotly_chart(fig2, use_container_width=True)

# Forecast next 4 quarters
st.subheader("Next 4 Quarter Forecast")

future_quarters = pd.DataFrame({
    "Quarter": [13, 14, 15, 16]
})

future_quarters["Predicted Revenue"] = model.predict(
    future_quarters
)

st.dataframe(future_quarters)

forecast_fig = px.bar(
    future_quarters,
    x="Quarter",
    y="Predicted Revenue",
    title="Future Revenue Forecast"
)

st.plotly_chart(
    forecast_fig,
    use_container_width=True
)

# Dataset
st.subheader("Historical Dataset")

st.dataframe(df)