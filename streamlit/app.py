import streamlit as st
import pandas as pd
import plotly.express as px
import joblib

st.set_page_config(
    page_title="Weather Condition Prediction Dashboard",
    layout="wide"
)

st.title("Real-Time Weather Condition Prediction Dashboard")

df = pd.read_csv("data/weather_data.csv")

def group_weather(condition):
    condition = str(condition).lower()

    if "sunny" in condition:
        return "Sunny"
    elif "clear" in condition:
        return "Clear"
    elif "thunder" in condition:
        return "Thunderstorm"
    elif "rain" in condition or "drizzle" in condition or "shower" in condition:
        return "Rain"
    elif "fog" in condition or "mist" in condition:
        return "Mist/Fog"
    elif "cloud" in condition or "overcast" in condition:
        return "Cloudy"
    elif "snow" in condition or "sleet" in condition or "ice" in condition:
        return "Snow"
    else:
        return "Other"

df["weather_category"] = df["condition_text"].apply(group_weather)

features = [
    "temp_c",
    "humidity",
    "cloud",
    "pressure_mb",
    "wind_kph",
    "gust_kph",
    "dewpoint_c",
    "visibility_km",
    "uv",
    "is_day"
]

# Top cards
latest = df.sort_values("localtime_ts").iloc[-1]

col1, col2, col3, col4 = st.columns(4)

col1.metric("Temperature", f"{latest['temp_c']} °C")
col2.metric("Humidity", f"{latest['humidity']}%")
col3.metric("Cloud Cover", f"{latest['cloud']}%")
col4.metric("Wind Speed", f"{latest['wind_kph']} kph")

st.divider()

# Weather category count
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("Weather Category Count")
    category_count = df["weather_category"].value_counts().reset_index()
    category_count.columns = ["weather_category", "count"]

    fig = px.bar(
        category_count,
        x="weather_category",
        y="count",
        title="Number of Records by Weather Category"
    )
    st.plotly_chart(fig, use_container_width=True)

with col_right:
    st.subheader("Weather Category Distribution")
    fig = px.pie(
        category_count,
        names="weather_category",
        values="count",
        hole=0.4,
        title="Weather Category Distribution"
    )
    st.plotly_chart(fig, use_container_width=True)

st.divider()

# Feature analysis
st.subheader("Weather Factor Analysis")

selected_feature = st.selectbox(
    "Choose weather feature",
    ["temp_c", "humidity", "cloud", "pressure_mb", "wind_kph", "dewpoint_c", "visibility_km", "uv"]
)

fig = px.box(
    df,
    x="weather_category",
    y=selected_feature,
    title=f"{selected_feature} by Weather Category"
)
st.plotly_chart(fig, use_container_width=True)

st.divider()

# Time series
st.subheader("Weather Trend Over Time")

df["localtime_ts"] = pd.to_datetime(df["localtime_ts"])

trend_feature = st.selectbox(
    "Choose trend feature",
    ["temp_c", "humidity", "cloud", "pressure_mb", "wind_kph"],
    key="trend"
)

fig = px.line(
    df.sort_values("localtime_ts"),
    x="localtime_ts",
    y=trend_feature,
    title=f"{trend_feature} Over Time"
)
st.plotly_chart(fig, use_container_width=True)

st.divider()

# Prediction section
st.subheader("Predict Weather Condition")

model = joblib.load("weather_model.pkl")

input_cols = st.columns(5)

temp_c = input_cols[0].number_input("Temperature °C", value=30.0)
humidity = input_cols[1].number_input("Humidity %", value=70)
cloud = input_cols[2].number_input("Cloud %", value=50)
pressure_mb = input_cols[3].number_input("Pressure mb", value=1008.0)
wind_kph = input_cols[4].number_input("Wind kph", value=10.0)

input_cols2 = st.columns(5)

gust_kph = input_cols2[0].number_input("Gust kph", value=15.0)
dewpoint_c = input_cols2[1].number_input("Dew Point °C", value=24.0)
visibility_km = input_cols2[2].number_input("Visibility km", value=10.0)
uv = input_cols2[3].number_input("UV", value=5.0)
is_day = input_cols2[4].selectbox("Is Day?", [1, 0])

input_data = pd.DataFrame([{
    "temp_c": temp_c,
    "humidity": humidity,
    "cloud": cloud,
    "pressure_mb": pressure_mb,
    "wind_kph": wind_kph,
    "gust_kph": gust_kph,
    "dewpoint_c": dewpoint_c,
    "visibility_km": visibility_km,
    "uv": uv,
    "is_day": is_day
}])

if st.button("Predict Weather"):
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]

    st.success(f"Predicted Weather Condition: {prediction}")

    prob_df = pd.DataFrame({
        "Weather Category": model.classes_,
        "Probability": probability
    })

    fig = px.bar(
        prob_df,
        x="Weather Category",
        y="Probability",
        title="Prediction Probability for Each Weather Category"
    )
    st.plotly_chart(fig, use_container_width=True)