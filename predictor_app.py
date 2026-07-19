import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from datetime import timedelta
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# ------------------------------------------------------------
# TOP 10 FEATURES (Jupyter notebook)
# ------------------------------------------------------------
TOP10_FEATURES = [
    'age', 'SMS_received', 'appointment_hour',
    'average_temp_day', 'max_temp_day', 'appointment_month',
    'max_rain_day', 'appointment_dayofweek', 'average_rain_day',
    'specialty_psychotherapy'
]

# ------------------------------------------------------------
# 1. DATA LOADING (with auto-encoding)
# ------------------------------------------------------------
def load_and_clean_data():
    cleaned_file = 'Medical_appointment_data_clened.xls'
    df = None

    # Try reading the cleaned file (CSV or Excel)
    if os.path.exists(cleaned_file):
        try:
            df = pd.read_csv(cleaned_file)
            st.info("✅ Loaded cleaned data as CSV.")
        except Exception:
            pass

        if df is None:
            try:
                df = pd.read_excel(cleaned_file, engine='openpyxl')
                st.info("✅ Loaded cleaned data as Excel (openpyxl).")
            except Exception:
                try:
                    df = pd.read_excel(cleaned_file, engine='xlrd')
                    st.info("✅ Loaded cleaned data as Excel (xlrd).")
                except Exception:
                    st.error("Could not read the cleaned file.")

    # If file not found, show uploader
    if df is None:
        st.error("Cleaned data file not found. Please upload it.")
        uploaded = st.file_uploader("Upload Medical_appointment_data_clened.xls", type=["xls", "csv"])
        if uploaded is not None:
            if uploaded.name.endswith('.csv'):
                df = pd.read_csv(uploaded)
            else:
                try:
                    df = pd.read_excel(uploaded, engine='openpyxl')
                except Exception:
                    try:
                        df = pd.read_excel(uploaded, engine='xlrd')
                    except Exception:
                        uploaded.seek(0)
                        df = pd.read_csv(uploaded)
            if df is not None:
                st.info("✅ File loaded successfully.")
            else:
                st.stop()
        else:
            st.stop()

    # ---- ENSURE ALL TOP10 FEATURES EXIST ----

    # Convert appointment_date to datetime if exists
    if 'appointment_date' in df.columns:
        df['appointment_date'] = pd.to_datetime(df['appointment_date'], errors='coerce')
        df = df.dropna(subset=['appointment_date'])
    elif 'appointment_date_continuous' in df.columns:
        df['appointment_date'] = pd.to_datetime(df['appointment_date_continuous'], errors='coerce')
        df = df.dropna(subset=['appointment_date'])

    # Create appointment_month and appointment_dayofweek if missing
    if 'appointment_date' in df.columns:
        if 'appointment_month' not in df.columns:
            df['appointment_month'] = df['appointment_date'].dt.month
        if 'appointment_dayofweek' not in df.columns:
            df['appointment_dayofweek'] = df['appointment_date'].dt.dayofweek

    # Create specialty_psychotherapy if missing
    if 'specialty_psychotherapy' not in df.columns:
        if 'specialty' in df.columns:
            # One-hot encode the specialty column
            specialty_dummies = pd.get_dummies(df['specialty'], prefix='specialty')
            # Merge with df, but keep only the one we need (psychotherapy)
            if 'specialty_psychotherapy' in specialty_dummies.columns:
                df['specialty_psychotherapy'] = specialty_dummies['specialty_psychotherapy']
            else:
                # If psychotherapy is not present in the data, set all to 0
                st.warning("No 'Psychotherapy' specialty found in data. Setting specialty_psychotherapy to 0.")
                df['specialty_psychotherapy'] = 0
        else:
            st.warning("No 'specialty' column found. Setting specialty_psychotherapy to 0.")
            df['specialty_psychotherapy'] = 0

    # Ensure all TOP10 features exist; if missing, fill with 0 or appropriate default
    for col in TOP10_FEATURES:
        if col not in df.columns:
            st.warning(f"Column '{col}' missing. Adding with default 0.")
            df[col] = 0

    # Ensure no_show is integer
    if 'no_show' in df.columns:
        df['no_show'] = df['no_show'].astype(int)

    st.info("✅ All top 10 features are available.")
    return df


# ------------------------------------------------------------
# 2. PREDICTION MODEL (trained on TOP10 features)
# ------------------------------------------------------------
@st.cache_resource
def get_prediction_model(df):
    model_file = 'no_show_model_top10.pkl'
    
    if os.path.exists(model_file):
        model = joblib.load(model_file)
        st.info("✅ Loaded existing Top-10 model.")
    else:
        X = df[TOP10_FEATURES].fillna(0)
        y = df['no_show']
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X, y)
        joblib.dump(model, model_file)
        st.info("✅ No-Show Prediction Model (Top 10) trained and saved.")
    
    return model, TOP10_FEATURES


# ------------------------------------------------------------
# 3. FORECASTING MODEL
# ------------------------------------------------------------
@st.cache_data
def prepare_daily_data(df):
    if 'appointment_date' in df.columns:
        df['appointment_date'] = pd.to_datetime(df['appointment_date'], errors='coerce')
        df = df.dropna(subset=['appointment_date'])
    else:
        # If no date column, try appointment_date_continuous
        if 'appointment_date_continuous' in df.columns:
            df['appointment_date'] = pd.to_datetime(df['appointment_date_continuous'], errors='coerce')
            df = df.dropna(subset=['appointment_date'])
        else:
            st.error("No date column found for forecasting.")
            st.stop()
    
    daily = df.groupby('appointment_date').size().reset_index(name='count')
    daily = daily.sort_values('appointment_date')
    daily = daily.set_index('appointment_date')
    
    daily['day_of_week'] = daily.index.dayofweek
    daily['month'] = daily.index.month
    daily['day'] = daily.index.day
    daily['lag_1'] = daily['count'].shift(1)
    daily['lag_7'] = daily['count'].shift(7)
    daily['rolling_mean_7'] = daily['count'].rolling(7).mean()
    daily = daily.dropna()
    return daily

@st.cache_resource
def get_forecast_model(df):
    model_file = 'forecast_model.pkl'
    daily = prepare_daily_data(df)
    
    if os.path.exists(model_file):
        model = joblib.load(model_file)
    else:
        X = daily[['day_of_week', 'month', 'day', 'lag_1', 'lag_7', 'rolling_mean_7']]
        y = daily['count']
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X, y)
        joblib.dump(model, model_file)
        st.info("✅ Demand Forecasting Model trained and saved.")
    
    return model, daily


# ------------------------------------------------------------
# 4. FEATURE IMPORTANCE (load from notebook's saved CSV)
# ------------------------------------------------------------
@st.cache_data
def load_feature_importance():
    try:
        top10 = pd.read_csv('top10_features.csv')
        return top10
    except FileNotFoundError:
        st.warning("top10_features.csv not found. Showing sample data from notebook.")
        return pd.DataFrame({
            'feature': ['average_temp_day', 'max_temp_day', 'appointment_month', 
                        'max_rain_day', 'age', 'appointment_dayofweek', 
                        'appointment_hour', 'average_rain_day', 'SMS_received', 
                        'specialty_psychotherapy'],
            'importance': [0.148, 0.123, 0.084, 0.078, 0.075, 0.072, 0.072, 0.071, 0.022, 0.013]
        })


# ------------------------------------------------------------
# 5. STREAMLIT UI TABS
# ------------------------------------------------------------
def prediction_tab(df):
    st.title("🎯 No-Show Risk Predictor (Top 10 Features)")
    st.markdown("Enter patient information to predict the risk of missing the appointment.")
    st.info("This model uses the **top 10 most important features** identified by feature importance analysis.")
    
    model, features = get_prediction_model(df)
    
    col1, col2 = st.columns(2)
    
    with col1:
        age = st.number_input("Age", min_value=0, max_value=120, value=30)
        sms = st.selectbox("SMS Reminder Sent", ["No", "Yes"])
        appointment_hour = st.slider("Appointment Hour", 0, 23, 12)
        avg_temp = st.number_input("Average Temperature (°C)", min_value=-10, max_value=50, value=25)
        max_temp = st.number_input("Max Temperature (°C)", min_value=-10, max_value=60, value=30)
    
    with col2:
        appointment_month = st.selectbox("Appointment Month", list(range(1, 13)), index=5)
        avg_rain = st.number_input("Average Rainfall (mm)", min_value=0.0, max_value=100.0, value=5.0)
        max_rain = st.number_input("Max Rainfall (mm)", min_value=0.0, max_value=200.0, value=10.0)
        day_of_week = st.selectbox("Day of Week", [0, 1, 2, 3, 4, 5, 6], 
                                   format_func=lambda x: ['Monday', 'Tuesday', 'Wednesday', 
                                                          'Thursday', 'Friday', 'Saturday', 'Sunday'][x])
        specialty = st.selectbox("Specialty", ["Other", "Psychotherapy"])
    
    if st.button("Predict Risk", type="primary"):
        sms_val = 1 if sms == "Yes" else 0
        specialty_psychotherapy = 1 if specialty == "Psychotherapy" else 0
        
        input_data = pd.DataFrame([[
            age, sms_val, appointment_hour,
            avg_temp, max_temp, appointment_month,
            max_rain, day_of_week, avg_rain,
            specialty_psychotherapy
        ]], columns=features)
        
        risk = model.predict_proba(input_data)[0][1]
        
        st.markdown("---")
        if risk > 0.7:
            st.error(f"## ⚠️ High Risk: {risk:.1%}")
        elif risk > 0.4:
            st.warning(f"## 📊 Medium Risk: {risk:.1%}")
        else:
            st.success(f"## ✅ Low Risk: {risk:.1%}")


def demand_forecasting_tab(df):
    st.header("📈 Demand Forecasting")
    st.markdown("Predict daily appointment volume based on historical patterns.")
    
    model, daily = get_forecast_model(df)
    
    days = st.slider("Forecast Days", 7, 90, 30)
    
    last_date = daily.index.max()
    future_dates = pd.date_range(start=last_date + timedelta(days=1), periods=days)
    
    future_df = pd.DataFrame(index=future_dates)
    future_df['day_of_week'] = future_df.index.dayofweek
    future_df['month'] = future_df.index.month
    future_df['day'] = future_df.index.day
    last_vals = daily.iloc[-1][['lag_1', 'lag_7', 'rolling_mean_7']].values
    future_df['lag_1'] = last_vals[0]
    future_df['lag_7'] = last_vals[1]
    future_df['rolling_mean_7'] = last_vals[2]
    
    forecast = model.predict(future_df[['day_of_week', 'month', 'day', 'lag_1', 'lag_7', 'rolling_mean_7']])
    
    chart_data = pd.DataFrame({'Date': future_dates, 'Forecast': forecast})
    st.line_chart(chart_data.set_index('Date'))
    
    st.subheader("📊 Model Performance (Historical)")
    X_hist = daily[['day_of_week', 'month', 'day', 'lag_1', 'lag_7', 'rolling_mean_7']]
    y_hist = daily['count']
    pred_hist = model.predict(X_hist)
    mae = mean_absolute_error(y_hist, pred_hist)
    st.metric("Mean Absolute Error (MAE)", f"{mae:.1f} appointments")
    st.info("💡 Baseline model. Advanced methods (ARIMA, LSTM) could improve accuracy.")


def business_insights_tab():
    st.header("📉 Business Insights")
    st.subheader("Top 10 Most Important Features for No-Show Prediction")
    
    top10 = load_feature_importance()
    
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top10['feature'], top10['importance'], color='skyblue')
    ax.set_xlabel('Importance')
    ax.set_title('Top 10 Feature Importances')
    ax.invert_yaxis()
    st.pyplot(fig)
    
    st.subheader("Feature Importance Table")
    st.dataframe(top10.style.format({'importance': '{:.4f}'}))
    
    st.markdown("---")
    st.subheader("Key Insights from Feature Importance")
    st.write("- **Weather factors** (avg/max temperature, rainfall) are among the top predictors.")
    st.write("- **Appointment timing** (hour, day of week, month) also plays a major role.")
    st.write("- **SMS reminders** and **age** are important but less dominant than environmental factors.")
    st.write("- **Specialty (psychotherapy)** appears in the top 10, suggesting different attendance patterns.")
    
    st.subheader("💰 ROI Calculator")
    col1, col2 = st.columns(2)
    with col1:
        patients = st.number_input("Monthly Appointments", 1000, 5000, 3000)
        no_show = st.slider("Current No-Show %", 20, 50, 32)
    with col2:
        revenue = st.number_input("Avg Revenue (R$)", 50, 300, 150)
        reduction = st.slider("Expected Reduction %", 10, 80, 40)
    
    if st.button("Calculate Savings"):
        loss = patients * (no_show/100) * revenue
        new_loss = patients * ((no_show - reduction)/100) * revenue
        annual_savings = (loss - new_loss) * 12
        st.success(f"## Annual Savings: R$ {annual_savings:,.2f}")


# ------------------------------------------------------------
# 6. MAIN APP
# ------------------------------------------------------------
def main():
    st.set_page_config(
        page_title="Medical No‑Show Predictor & Forecasting",
        page_icon="🎯",
        layout="wide"
    )
    
    st.sidebar.title("Navigation")
    tab = st.sidebar.radio("Go to", ["Predictor", "Demand Forecast", "Business Insights"])
    
    with st.spinner("🔄 Loading data..."):
        df = load_and_clean_data()
    
    if tab == "Predictor":
        prediction_tab(df)
    elif tab == "Demand Forecast":
        demand_forecasting_tab(df)
    else:
        business_insights_tab()

if __name__ == "__main__":
    main()
