import streamlit as st
import pickle
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import plotly.express as px

# Load model
model = pickle.load(open('model.pkl','rb'))
le_day = pickle.load(open('le_day.pkl','rb'))
le_weather = pickle.load(open('le_weather.pkl','rb'))
le_location = pickle.load(open('le_location.pkl','rb'))
le_demand = pickle.load(open('le_demand.pkl','rb'))

st.set_page_config(page_title="Transport Demand AI", layout="wide")

# --- Header ---
st.markdown("""
    <h1 style='text-align: center; color: #2E86C1;'>
    🚍 Public Transport Demand Predictor
    </h1>
    <p style='text-align: center;'>
    AI-based crowd prediction for smarter transport planning
    </p>
""", unsafe_allow_html=True)

st.markdown("---")

# --- Sidebar Inputs ---
locations = [
"IT Hub",
"Residential",
"Gated Community",
"Market",
"Mall",
"College",
"School Zone",
"Industrial",
"Railway Station",
"Bus Stand",
"Airport",
"Hospital Zone",
"Government Office",
"Tech Park",
"Startup Hub",
"Shopping Street",
"Tourist Area",
"Old City",
"Suburban Area",
"Highway Junction"
]
st.sidebar.header("📊 Enter Details")

hour = st.sidebar.slider("Hour of Day", 0, 23, 9)
day = st.sidebar.selectbox("Day", le_day.classes_)
weather = st.sidebar.selectbox("Weather", le_weather.classes_)
holiday = st.sidebar.selectbox("Holiday", ["No","Yes"])
location = st.sidebar.selectbox("Location", locations)

holiday = 1 if holiday == "Yes" else 0
peak = 1 if hour in [8,9,10,17,18,19] else 0

# --- Main Layout ---
col1, col2 = st.columns(2)

with col1:
    st.subheader("📍 Selected Inputs")
    st.write(f"Hour: {hour}")
    st.write(f"Day: {day}")
    st.write(f"Weather: {weather}")
    st.write(f"Holiday: {'Yes' if holiday else 'No'}")
    st.write(f"Location: {location}")

with col2:
    st.subheader("🚦 Peak Info")
    if peak:
        st.warning("Peak Hour 🚨")
    else:
        st.success("Non-Peak Hour")

st.markdown("---")

# --- Prediction Button ---
if st.button("🔮 Predict Demand"):

    day_enc = le_day.transform([day])[0]
    weather_enc = le_weather.transform([weather])[0]
    if location in le_location.classes_:
     loc_enc = le_location.transform([location])[0]
    else:
     loc_enc = le_location.transform([le_location.classes_[0]])[0]

    pred = model.predict([[hour,day_enc,weather_enc,holiday,peak,loc_enc]])
    result = le_demand.inverse_transform(pred)[0]

    demand_map = {"Low":30,"Medium":60,"High":90}
    value = demand_map[result]

    # --- Gauge ---
    st.markdown("## 📊 Demand Level")

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        title={'text': "Crowd Level"},
        gauge={
            'axis': {'range': [0,100]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [0,40], 'color': "green"},
                {'range': [40,75], 'color': "orange"},
                {'range': [75,100], 'color': "red"}
            ]
        }
    ))

    st.plotly_chart(fig, use_container_width=True)

    # --- Map ---
    st.markdown("## 🗺️ Demand Map")

    location_coords = {
    "IT Hub": [17.4435, 78.3772],
    "Residential": [17.3850, 78.4867],
    "Gated Community": [17.4100, 78.4200],
    "Market": [17.3713, 78.4804],
    "Mall": [17.4486, 78.3908],
    "College": [17.4065, 78.4772],
    "School Zone": [17.3990, 78.4560],
    "Industrial": [17.4550, 78.5000],
    "Railway Station": [17.4399, 78.4983],
    "Bus Stand": [17.3855, 78.4860],
    "Airport": [17.2403, 78.4294],
    "Hospital Zone": [17.4245, 78.4512],
    "Government Office": [17.4033, 78.4821],
    "Tech Park": [17.4483, 78.3915],
    "Startup Hub": [17.4326, 78.3865],
    "Shopping Street": [17.3760, 78.4747],
    "Tourist Area": [17.3833, 78.4011],
    "Old City": [17.3616, 78.4747],
    "Suburban Area": [17.5000, 78.5500],
    "Highway Junction": [17.4700, 78.6000]
}

    map_data = pd.DataFrame({
        'lat': [location_coords[location][0]],
        'lon': [location_coords[location][1]]
    })

    st.map(map_data)

    # --- Trend ---
    st.markdown("## 📈 Demand Trend by Time")

    hours = list(range(24))
    demand_values = []

    for h in hours:
        peak_h = 1 if h in [8,9,10,17,18,19] else 0
        pred = model.predict([[h,day_enc,weather_enc,holiday,peak_h,loc_enc]])
        result_h = le_demand.inverse_transform(pred)[0]
        demand_values.append(demand_map[result_h])

    trend_df = pd.DataFrame({
        "Hour": hours,
        "Demand Level": demand_values
    })

    fig1 = px.line(trend_df, x="Hour", y="Demand Level", markers=True)
    st.plotly_chart(fig1, use_container_width=True)

    