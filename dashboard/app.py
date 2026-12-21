import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import os
import json
import mlflow
import sys
import torch

# Add project root to path for Digital Twin imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.multi_horizon_lstm import MultiHorizonLSTM

PUMA_RED = "#e41e26"
WHITE = "#ffffff"
GRAY = "#888888"

# ==================== PAGE CONFIGURATION ====================
st.set_page_config(
    page_title="⚡ Smart Campus Energy Optimizer",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== CUSTOM CSS – DARK THEME ====================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background-color: #000000; }
[data-testid="stSidebar"] { background-color: #0a0a0a; border-right: 1px solid #1a1a1a; }
h1 { color: #ffffff; font-weight: 900; font-size: 2.8rem; letter-spacing: -1px; }
h2 { color: #ffffff; font-weight: 700; font-size: 1.8rem; border-bottom: 1px solid #222; padding-bottom: 10px; }
h3 { color: #e0e0e0; font-weight: 600; }
p, label, span { color: #cfcfcf; }
div[data-testid="stMetric"] { background: #0f0f0f; border: 1px solid #1f1f1f; border-radius: 16px; padding: 24px; transition: all 0.25s ease; }
div[data-testid="stMetric"]:hover { border: 1px solid #e41e26; transform: translateY(-4px); }
div[data-testid="stMetricValue"] { color: #ffffff; font-weight: 700; font-size: 2rem; }
.stButton > button { background-color: #e41e26; color: white; border: none; border-radius: 10px; font-weight: 600; padding: 10px 26px; transition: 0.2s ease; }
.stButton > button:hover { background-color: #ff2c35; }
.stSelectbox div { background-color: #0f0f0f; color: white; border: 1px solid #222; border-radius: 8px; }
.stRadio > div { background: #0f0f0f; padding: 12px; border-radius: 12px; border: 1px solid #1a1a1a; }
.stSlider > div { color: white; }
.stDataFrame { background-color: #0f0f0f; border-radius: 16px; border: 1px solid #222; }
.streamlit-expanderHeader { background-color: #0f0f0f; border-radius: 10px; border: 1px solid #1f1f1f; }
.section-container { background: #0f0f0f; border: 1px solid #1f1f1f; padding: 30px; border-radius: 18px; margin-bottom: 25px; }
.footer { border-top: 1px solid #222; padding: 20px; color: #777; }
::-webkit-scrollbar { width: 8px; }
::-webkit-scrollbar-thumb { background: #e41e26; border-radius: 10px; }
</style>
""", unsafe_allow_html=True)

# ==================== HELPER FUNCTIONS ====================

def get_drift_status():
    parent_dir = os.path.dirname(os.path.dirname(__file__))
    report_path = os.path.join(parent_dir, 'drift_report.json')
    if not os.path.exists(report_path):
        return None, "⚠️ No drift report available. Run drift detection first.", "drift-info"
    try:
        with open(report_path) as f:
            report = json.load(f)
        last = report.get('last_check', {})
        if last.get('drift_detected', False):
            details = last.get('details', {})
            drifted = [k for k, v in details.items() if v.get('drift_detected', False)]
            msg = f"🚨 **Drift Detected!** Features: {', '.join(drifted)}. Consider retraining."
            return True, msg, "drift-error"
        else:
            return False, "✅ No significant drift detected.", "drift-success"
    except Exception as e:
        return None, f"⚠️ Error reading drift report: {e}", "drift-warning"

@st.cache_resource
def load_production_model():
    try:
        mlflow.set_tracking_uri("http://localhost:5000")
        model = mlflow.pyfunc.load_model("models:/EnergyPredictor1/Production")
        return model
    except Exception:
        return None

@st.cache_resource
def load_lstm_model():
    """Load the Multi-Horizon LSTM model for the dashboard."""
    try:
        model = MultiHorizonLSTM(input_size=1, hidden_size=64, num_layers=2, output_size=4)
        model.load_state_dict(torch.load("models/saved/multi_horizon_lstm.pth", map_location=torch.device('cpu')))
        model.eval()
        return model
    except Exception as e:
        return None

def simulate_fallback(building, hour, temp, occupancy, weekend, event):
    base = 100 + hour * 8
    factors = {'Library': 1.2, 'Computer Lab': 1.5, 'Classroom': 1.0, 'Hostel': 0.8, 'Auditorium': 1.8}
    base *= factors.get(building, 1.0)
    if temp > 28: base *= 1.3
    if occupancy > 0.7: base *= 1.2
    if event: base *= 1.4
    if weekend: base *= 0.7
    return round(base, 2)

def predict_energy(building, hour, temp, occupancy, weekend, event):
    model = load_production_model()
    if model is not None:
        features = pd.DataFrame([{'hour_of_day': hour, 'temperature': temp, 'occupancy': occupancy}])
        try:
            pred = model.predict(features)[0]
            factors = {'Library': 1.2, 'Computer Lab': 1.5, 'Classroom': 1.0, 'Hostel': 0.8, 'Auditorium': 1.8}
            pred *= factors.get(building, 1.0)
            return round(pred, 2)
        except Exception:
            return simulate_fallback(building, hour, temp, occupancy, weekend, event)
    else:
        return simulate_fallback(building, hour, temp, occupancy, weekend, event)

@st.cache_data
def load_datasets():
    files = {
        "DPU-ALDOSKI V2 (2026)": "data/raw/DPU-ALDOSKI V2.csv",
        "MITS Campus (2025)": "data/raw/MITS_University_smart_campus_dataset.csv",
        "Madrid Building A (2019)": "data/raw/edificio_A_pro_power_2019.csv",
        "GSTU With Weather (2025)": "data/raw/GSTU_Data_Final_With_Weather.csv",
        "Research Campus Energy": "data/raw/research_based_campus_energy.csv",
        "OpenEI Building Energy": "data/raw/openei_building_energy.csv",
        "UCI Appliance Energy": "data/raw/uci_energy_data.csv",
        "Research Citations": "data/raw/research_citations.csv"
    }
    datasets = {}
    for name, path in files.items():
        if os.path.exists(path):
            try:
                if path.endswith('.csv'):
                    datasets[name] = pd.read_csv(path)
                elif path.endswith('.xlsx'):
                    datasets[name] = pd.read_excel(path)
            except Exception as e:
                print(f"Error loading {name}: {e}")
    return datasets

# ==================== DIGITAL TWIN SIMULATOR FUNCTION ====================
def run_digital_twin_simulation(building_name, outside_temp, setpoint, days, strategy):
    from digital_twin.building_sim import BuildingSimulation
    
    building = BuildingSimulation(building_name)
    building.outside_temperature = outside_temp
    building.setpoint = setpoint
    
    def rule_based_policy(hour, temp, occ):
        if occ > 0.3 and temp > 24: return 1
        elif occ > 0.1 and temp > 26: return 2
        else: return 0
    
    rl_model = None
    if strategy == "RL Agent (PPO)":
        try:
            from stable_baselines3 import PPO
            rl_model = PPO.load("models/ppo_energy_agent")
        except Exception as e:
            st.error(f"Could not load RL model: {e}. Ensure models/ppo_energy_agent.zip exists.")
            return pd.DataFrame()

    def rl_policy(hour, temp, occ):
        obs = np.array([
            temp, outside_temp, occ,
            np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24), 0.0
        ], dtype=np.float32)
        action, _ = rl_model.predict(obs, deterministic=True)
        return action[0] 
    
    all_results = []
    for day in range(days):
        if strategy == "Rule-Based":
            results = building.simulate_day(rule_based_policy)
        else:
            results = building.simulate_day(rl_policy)
        results['day'] = day + 1
        all_results.append(results)
    
    return pd.concat(all_results)

# ==================== MAIN APP ====================

st.markdown("""
<h1>SMART CAMPUS ENERGY</h1>
<p style="color:#777; font-size:18px; margin-top:-10px;">
AI-Powered Energy Optimization Platform
</p>
""", unsafe_allow_html=True)

datasets = load_datasets()

# ==================== SIDEBAR ====================
with st.sidebar:
    st.markdown("## 🌌 Data Explorer")
    if datasets:
        selected = st.selectbox("📁 Choose Dataset", list(datasets.keys()))
        df = datasets[selected].copy()

        st.markdown(f"""
        <div style="background:#1e2632; border-left:4px solid #4f9cf7; padding:12px; border-radius:8px; margin:10px 0;">
            <b style="color:#e0e8f0;">{selected}</b><br>
            <span style="color:#9aa8b9;">Records: {len(df):,} | Columns: {len(df.columns)}</span>
        </div>
        """, unsafe_allow_html=True)

        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            min_d, max_d = df['timestamp'].min().date(), df['timestamp'].max().date()
            dr = st.date_input("📅 Date Range", (min_d, max_d), min_value=min_d, max_value=max_d)
            if len(dr) == 2:
                df = df[(df['timestamp'].dt.date >= dr[0]) & (df['timestamp'].dt.date <= dr[1])]
    else:
        st.error("❌ No datasets found.")
        st.stop()

    drift_detected, drift_msg, drift_class = get_drift_status()
    st.markdown(f'<div class="{drift_class}">{drift_msg}</div>', unsafe_allow_html=True)

    st.markdown("---")
    mode = st.radio(
        "🔮 Analysis Mode",
        [
            "📊 Multi-Horizon Forecast",  # NEW TAB
            "📈 Energy Patterns",
            "🏢 Building Comparison",
            "💰 Savings Analysis",
            "🌱 Environmental Impact",
            "⚡ Live Prediction",
            "🧠 Digital Twin Simulator"
        ]
    )

# ==================== UTILITY ====================
energy_cols = [c for c in df.columns if 'energy' in c.lower() or 'kwh' in c.lower() or 'meter' in c.lower()]
if not energy_cols:
    energy_cols = df.select_dtypes(include=[np.number]).columns[:1]

# ==================== DATASET PREVIEW ====================
with st.expander("🔍 Dataset Preview", expanded=False):
    st.dataframe(df.head(10), use_container_width=True)
    cols = st.columns(3)
    cols[0].metric("Records", len(df))
    cols[1].metric("Columns", len(df.columns))
    cols[2].metric("Numeric Features", len(df.select_dtypes(include=[np.number]).columns))


# ==================== NEW: MULTI-HORIZON FORECAST ====================
if mode == "📊 Multi-Horizon Forecast":
    st.markdown("<h2>📊 Multi-Horizon Energy Forecast (LSTM)</h2>", unsafe_allow_html=True)
    st.write("This tab uses our PyTorch LSTM model to predict energy for the next hour, day, week, and month simultaneously.")
    
    model = load_lstm_model()
    
    if model is None:
        st.error("⚠️ LSTM Model not found. Please run `python -m models.train_multi_horizon` first.")
    else:
        st.markdown("### Input: Past 24 Hours")
        st.write("Enter the last 24 hours of energy data (comma-separated). We will feed this into the LSTM.")
        
        default_input = ", ".join([str(round(50 + np.random.randn() * 10, 2)) for _ in range(24)])
        user_input = st.text_area("Past 24 Hours Energy (kWh):", default_input, height=100)
        
        if st.button("🔮 Generate Multi-Horizon Forecast", type="primary"):
            try:
                past_energy = [float(x.strip()) for x in user_input.split(",")]
                if len(past_energy) != 24:
                    st.error("Please enter exactly 24 values.")
                else:
                    with st.spinner("Running LSTM Model..."):
                        input_array = np.array(past_energy, dtype=np.float32).reshape(1, 24, 1)
                        tensor_input = torch.tensor(input_array)
                        
                        with torch.no_grad():
                            predictions = model(tensor_input).numpy().flatten()
                            
                        scaled_preds = predictions * 100 
                        
                        st.success("Forecast Generated!")
                        c1, c2, c3, c4 = st.columns(4)
                        c1.metric("Next Hour", f"{scaled_preds[0]:.1f} kWh")
                        c2.metric("Next Day", f"{scaled_preds[1]:.1f} kWh")
                        c3.metric("Next Week", f"{scaled_preds[2]:.1f} kWh")
                        c4.metric("Next Month", f"{scaled_preds[3]:.1f} kWh")
                        
                        fig = go.Figure()
                        
                        fig.add_trace(go.Scatter(
                            x=list(range(1, 25)), y=past_energy,
                            mode='lines+markers', name='Past 24 Hours',
                            line=dict(color='#888888', width=2)
                        ))
                        
                        future_x = [25, 48, 192, 744] 
                        future_labels = ["+1 Hour", "+1 Day", "+1 Week", "+1 Month"]
                        
                        fig.add_trace(go.Scatter(
                            x=future_x, y=scaled_preds,
                            mode='markers+text', name='Predictions',
                            text=future_labels, textposition="top center",
                            marker=dict(color=PUMA_RED, size=12, symbol='star')
                        ))
                        
                        fig.update_layout(
                            title="Energy Forecast Curve",
                            xaxis_title="Time (Hours)",
                            yaxis_title="Energy (kWh)",
                            template="plotly_dark",
                            paper_bgcolor="#000000",
                            plot_bgcolor="#000000",
                            font=dict(color="white", family="Inter")
                        )
                        
                        st.plotly_chart(fig, use_container_width=True)
                        
            except ValueError:
                st.error("Invalid input. Please ensure all 24 values are numbers separated by commas.")


# ==================== EXISTING TABS ====================
elif mode == "📈 Energy Patterns":
    st.markdown("<h2>📈 Energy Consumption Patterns</h2>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        energy_col = st.selectbox("Energy Column", energy_cols, key="pat_eng")
        if 'hour_of_day' in df.columns or 'hour' in df.columns:
            hour_col = 'hour_of_day' if 'hour_of_day' in df.columns else 'hour'
            daily = df.groupby(hour_col)[energy_col].mean().reset_index()
            fig = px.line(daily, x=hour_col, y=energy_col, title="Daily Pattern", markers=True, color_discrete_sequence=[PUMA_RED])
            fig.update_layout(template="plotly_dark", paper_bgcolor="#000000", plot_bgcolor="#000000")
            st.plotly_chart(fig, use_container_width=True)
        if 'day_of_week' in df.columns:
            weekly = df.groupby('day_of_week')[energy_col].mean().reset_index()
            days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
            fig = px.bar(weekly, x='day_of_week', y=energy_col, title="Weekly Pattern", color=energy_col, color_continuous_scale='Blues')
            fig.update_xaxes(ticktext=days, tickvals=list(range(7)))
            fig.update_layout(template="plotly_dark", paper_bgcolor="#000000", plot_bgcolor="#000000")
            st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig = px.histogram(df, x=energy_cols[0], title="Energy Distribution", nbins=50, color_discrete_sequence=[PUMA_RED])
        fig.update_layout(template="plotly_dark", paper_bgcolor="#000000", plot_bgcolor="#000000")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(df[energy_cols[0]].describe().round(2), use_container_width=True)

elif mode == "🏢 Building Comparison":
    st.markdown("<h2>🏢 Building Energy Comparison</h2>", unsafe_allow_html=True)
    building_cols = [c for c in df.columns if 'building' in c.lower() or 'site' in c.lower()]
    if building_cols and energy_cols:
        col1, col2 = st.columns(2)
        with col1:
            building_col = st.selectbox("Building Column", building_cols)
            energy_col = st.selectbox("Energy Column", energy_cols, key="build_eng")
            stats = df.groupby(building_col)[energy_col].agg(['mean', 'std', 'count']).round(2)
            stats = stats.sort_values('mean', ascending=False)
            fig = px.bar(stats.reset_index(), x=building_col, y='mean', error_y='std', title="Average Energy by Building", color='mean', color_continuous_scale='Viridis')
            fig.update_layout(template="plotly_dark", paper_bgcolor="#000000", plot_bgcolor="#000000")
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            st.dataframe(stats.head(10), use_container_width=True)
            avg = df[energy_col].mean()
            st.metric("Overall Average", f"{avg:.1f} kWh")
            st.metric("Potential Savings (15%)", f"{avg * 0.15:.1f} kWh/day")
    else:
        st.warning("Building or energy column not found.")

elif mode == "💰 Savings Analysis":
    st.markdown("<h2>💰 Cost & Savings Analysis</h2>", unsafe_allow_html=True)
    if len(energy_cols) > 0:
        energy_col = energy_cols[0]
        avg = df[energy_col].mean()
        percent = st.slider("Optimization %", 5, 25, 15, 1) / 100
        current = avg
        optimized = current * (1 - percent)
        saved = current - optimized
        rate = st.number_input("Electricity Rate (₹/kWh)", 5.0, 15.0, 8.0, 0.5)
        cost_saved = saved * rate
        co2_saved = saved * 0.82

        cols = st.columns(4)
        cols[0].metric("Current", f"{current:.1f} kWh/day")
        cols[1].metric("Optimized", f"{optimized:.1f} kWh/day", delta=f"-{percent * 100:.0f}%")
        cols[2].metric("Energy Saved", f"{saved:.1f} kWh/day")
        cols[3].metric("Daily Savings", f"₹{cost_saved:.0f}")

        data = pd.DataFrame({
            'Period': ['Daily', 'Monthly', 'Annual'],
            'Energy Saved (kWh)': [saved, saved * 30, saved * 365],
            'Cost Saved (₹)': [cost_saved, cost_saved * 30, cost_saved * 365],
            'CO₂ Reduced (kg)': [co2_saved, co2_saved * 30, co2_saved * 365]
        })
        st.dataframe(data, use_container_width=True)

        fig = go.Figure()
        fig.add_trace(go.Bar(name='Current', x=['Usage'], y=[current], marker_color='#e07b7b', text=[f"{current:.1f}"]))
        fig.add_trace(go.Bar(name='Optimized', x=['Usage'], y=[optimized], marker_color='#4f9cf7', text=[f"{optimized:.1f}"]))
        fig.update_layout(template="plotly_dark", paper_bgcolor="#000000", plot_bgcolor="#000000")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("No energy column.")

elif mode == "🌱 Environmental Impact":
    st.markdown("<h2>🌱 Environmental Impact</h2>", unsafe_allow_html=True)
    if energy_cols:
        energy_col = energy_cols[0]
        total = df[energy_col].sum()
        co2_total = total * 0.82
        trees = co2_total / 20
        cars = co2_total / 4200

        cols = st.columns(4)
        cols[0].metric("Total Energy", f"{total:,.0f} kWh")
        cols[1].metric("CO₂ Emissions", f"{co2_total:,.0f} kg")
        cols[2].metric("Trees Needed", f"{trees:.0f}")
        cols[3].metric("Car Equivalent", f"{cars:.1f} years")

        env_df = pd.DataFrame({'Scenario': ['Current', 'With 15% Optimization'], 'CO₂ (tons)': [co2_total / 1000, co2_total * 0.85 / 1000]})
        fig = px.bar(env_df, x='Scenario', y='CO₂ (tons)', text='CO₂ (tons)', color='Scenario', color_discrete_sequence=[PUMA_RED])
        fig.update_traces(texttemplate='%{text:.1f}', textposition='outside')
        fig.update_layout(template="plotly_dark", paper_bgcolor="#000000", plot_bgcolor="#000000")
        st.plotly_chart(fig, use_container_width=True)

        if os.path.exists("data/raw/research_citations.csv"):
            with st.expander("📚 Research Basis"):
                citations = pd.read_csv("data/raw/research_citations.csv")
                for _, row in citations.iterrows():
                    st.markdown(f"**{row['study']}** ({row['year']}) – {row['key_finding']}")
    else:
        st.warning("No energy column.")

elif mode == "⚡ Live Prediction":
    st.markdown("<h2>⚡ Live Energy Prediction</h2>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        building = st.selectbox("Building", ["Library", "Computer Lab", "Classroom", "Hostel", "Auditorium"])
        hour = st.slider("Hour", 0, 23, 14)
        temp = st.slider("Temperature (°C)", 0, 45, 32)
    with col2:
        occ = st.slider("Occupancy %", 0, 100, 75) / 100
        weekend = st.checkbox("Weekend")
        event = st.checkbox("Special Event")

    if st.button("🔮 Predict Energy", type="primary"):
        with st.spinner("Calling FastAPI Backend..."):
            import requests
            api_url = "http://localhost:8000/predict"
            payload = {"building": building, "hour": hour, "temperature": temp, "occupancy": occ, "weekend": weekend, "event": event}
            
            try:
                response = requests.post(api_url, json=payload)
                if response.status_code == 200:
                    data = response.json()
                    pred = data['predicted_energy']
                    opt = data['optimized_energy']
                    saved = data['savings_kwh']
                    cost = data['savings_cost']
                    co2 = data['co2_reduction']
                else:
                    st.error(f"API Error: {response.text}")
                    st.stop()
            except Exception as e:
                st.warning(f"Could not reach FastAPI. Using local fallback.")
                pred = predict_energy(building, hour, temp, occ, weekend, event)
                opt = pred * 0.85
                saved = pred - opt
                cost = saved * 8
                co2 = saved * 0.82

            cols = st.columns(4)
            cols[0].metric("Predicted", f"{pred:.1f} kWh")
            cols[1].metric("Optimized", f"{opt:.1f} kWh", delta=f"-{saved:.1f}")
            cols[2].metric("Cost Savings", f"₹{cost:.0f}/day")
            cols[3].metric("CO₂ Reduction", f"{co2:.1f} kg/day")

            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=pred,
                title={"text": "Predicted Energy (kWh)"},
                domain={'x': [0, 1], 'y': [0, 1]},
                gauge={
                    'axis': {'range': [0, max(100, pred * 1.5)]},
                    'bar': {'color': PUMA_RED},
                    'steps': [{'range': [0, opt], 'color': '#2e6b4e'}, {'range': [opt, pred], 'color': '#a55e5e'}],
                    'threshold': {'line': {'color': 'white', 'width': 4}, 'thickness': 0.75, 'value': pred}
                }
            ))
            fig.update_layout(height=420, paper_bgcolor="#000000", font=dict(color="white", family="Inter", size=14), margin=dict(l=40, r=40, t=70, b=40))
            st.plotly_chart(fig, use_container_width=True)

elif mode == "🧠 Digital Twin Simulator":
    st.markdown("<h2>🧠 Digital Twin Simulator</h2>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    with col1:
        building_name = st.selectbox("🏢 Building", ["Library", "Computer Lab", "Classroom", "Hostel", "Auditorium"])
        outside_temp = st.slider("🌡️ Outside Temperature (°C)", 10, 45, 28)
        setpoint = st.slider("🎯 Desired Temperature (°C)", 20, 28, 24)
        days_to_simulate = st.slider("📅 Days to Simulate", 1, 7, 1)
    
    with col2:
        st.markdown("### 🎮 Control Strategy")
        strategy = st.radio("Select Strategy", ["Rule-Based", "RL Agent (PPO)"], index=0)
        st.markdown("---")
        st.markdown("**💡 About the Digital Twin:**")
        st.markdown("""
        This is a virtual replica of a campus building that simulates:
        - Energy consumption (kWh)
        - Electricity cost (₹)
        - Temperature changes
        - Occupancy patterns
        - Peak/off-peak tariff effects
        """)
        run_simulation = st.button("▶️ Run Simulation", type="primary", use_container_width=True)
    
    if run_simulation:
        with st.spinner("🔄 Simulating the Digital Twin..."):
            try:
                df_sim = run_digital_twin_simulation(building_name, outside_temp, setpoint, days_to_simulate, strategy)
                total_energy = df_sim['energy_consumption'].sum()
                total_cost = df_sim['cost'].sum()
                avg_temp = df_sim['temperature'].mean()
                peak_energy = df_sim['energy_consumption'].max()
                peak_hour = df_sim[df_sim['energy_consumption'] == peak_energy]['hour'].iloc[0]
                
                st.markdown("### 📊 Simulation Results")
                col_a, col_b, col_c, col_d = st.columns(4)
                col_a.metric("⚡ Total Energy", f"{total_energy:.1f} kWh")
                col_b.metric("💰 Total Cost", f"₹{total_cost:.2f}")
                col_c.metric("🌡️ Avg Temperature", f"{avg_temp:.1f}°C")
                col_d.metric("📈 Peak Energy", f"{peak_energy:.1f} kWh at {int(peak_hour)}:00")
                
                fig = px.line(df_sim, x=df_sim.index, y='energy_consumption', title=f"Energy Consumption - {building_name} ({days_to_simulate} day(s))", color_discrete_sequence=[PUMA_RED])
                fig.update_layout(template="plotly_dark", paper_bgcolor="#000000", plot_bgcolor="#000000")
                st.plotly_chart(fig, use_container_width=True)
                
                fig2 = px.line(df_sim, x=df_sim.index, y='temperature', title=f"Temperature - {building_name}", color_discrete_sequence=['#4f9cf7'])
                fig2.update_layout(template="plotly_dark", paper_bgcolor="#000000", plot_bgcolor="#000000")
                st.plotly_chart(fig2, use_container_width=True)
                
                peak_data = df_sim[df_sim['is_peak'] == True]
                off_peak_data = df_sim[df_sim['is_peak'] == False]
                
                if len(peak_data) > 0:
                    st.markdown("### ⚡ Peak vs Off-Peak Analysis")
                    col_e, col_f, col_g = st.columns(3)
                    col_e.metric("🔴 Peak Energy", f"{peak_data['energy_consumption'].sum():.1f} kWh")
                    col_f.metric("🟢 Off-Peak Energy", f"{off_peak_data['energy_consumption'].sum():.1f} kWh")
                    col_g.metric("💰 Peak Cost", f"₹{peak_data['cost'].sum():.2f}")
                    
                    fig4 = px.bar(
                        x=['Peak Hours', 'Off-Peak Hours'],
                        y=[peak_data['energy_consumption'].sum(), off_peak_data['energy_consumption'].sum()],
                        title="Energy Consumption: Peak vs Off-Peak",
                        color=['#e41e26', '#4f9cf7'],
                        labels={'x': 'Time', 'y': 'Energy (kWh)'}
                    )
                    fig4.update_layout(template="plotly_dark", paper_bgcolor="#000000", plot_bgcolor="#000000", showlegend=False)
                    st.plotly_chart(fig4, use_container_width=True)
                
                st.markdown("### 💡 Potential Savings")
                optimized_energy = total_energy * 0.85
                optimized_cost = total_cost * 0.85
                
                col_h, col_i, col_j = st.columns(3)
                col_h.metric("📉 Current Energy", f"{total_energy:.1f} kWh")
                col_i.metric("✅ Optimized Energy", f"{optimized_energy:.1f} kWh", delta=f"-{(total_energy - optimized_energy):.1f} kWh")
                col_j.metric("💰 Optimized Cost", f"₹{optimized_cost:.2f}", delta=f"-₹{(total_cost - optimized_cost):.2f}")
                
                st.info(f"""
                💡 **Recommendation:** 
                Based on the simulation, you could save approximately **₹{(total_cost - optimized_cost):.2f}** by implementing 
                pre-cooling strategies and shifting 15% of energy consumption to off-peak hours.
                """)
                
            except Exception as e:
                st.error(f"❌ Error running simulation: {e}")
                st.info("💡 Make sure you have created the `digital_twin/building_sim.py` file.")

# ==================== FOOTER ====================
st.markdown("""
<div class="footer">
    <b>⚡ Smart Campus Energy Optimizer</b> – AI‑Powered MLOps Pipeline | Data: ASHRAE, UCI, OpenEI
</div>
""", unsafe_allow_html=True)