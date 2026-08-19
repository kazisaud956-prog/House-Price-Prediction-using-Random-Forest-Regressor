import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor

# 1. Page Configuration
st.set_page_config(
    page_title="Aurora Estate Engine",
    page_icon="✨",
    layout="wide"
)

# 2. Aurora Glassmorphism & Smooth VFX CSS
st.markdown("""
    <style>
    /* Deep Purple/Black Gradient Background */
    .stApp {
        background: linear-gradient(135deg, #090514 0%, #1a0b2e 50%, #0c0518 100%);
        color: #f8f9fa;
        font-family: 'Inter', 'Segoe UI', sans-serif;
    }
    
    /* Smooth Frosted Glass Hero Container */
    .hero-container {
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 30px;
        padding: 40px;
        text-align: center;
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        box-shadow: 0 10px 40px rgba(0, 0, 0, 0.4), inset 0 0 20px rgba(187, 134, 252, 0.03);
        margin-bottom: 40px;
        position: relative;
        overflow: hidden;
    }

    /* Ambient Glowing Orb VFX behind the hero text */
    .hero-container::before {
        content: '';
        position: absolute;
        top: -50%; left: 25%; width: 50%; height: 200%;
        background: radial-gradient(circle, rgba(255,121,198,0.15) 0%, transparent 70%);
        animation: ambient-pulse 6s infinite alternate ease-in-out;
        z-index: 0;
        pointer-events: none;
    }
    
    @keyframes ambient-pulse {
        0% { transform: scale(0.9); opacity: 0.6; }
        100% { transform: scale(1.3); opacity: 1; }
    }

    .title-text {
        font-size: 3.2rem;
        font-weight: 900;
        background: linear-gradient(to right, #bb86fc, #ff79c6, #8be9fd);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 10px;
        position: relative;
        z-index: 1;
    }
    
    /* Soft Glass Cards for Layout */
    .glass-card {
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 24px;
        padding: 35px;
        backdrop-filter: blur(12px);
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
        height: 100%;
    }
    
    .glass-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 15px 40px rgba(187, 134, 252, 0.15);
        border-color: rgba(187, 134, 252, 0.3);
    }

    /* Price Output VFX */
    .price-value {
        font-size: 4rem;
        font-weight: 900;
        color: #ffffff;
        text-shadow: 0 0 25px rgba(255, 121, 198, 0.6);
        margin: 15px 0;
        line-height: 1.1;
    }

    .badge-label {
        background: linear-gradient(90deg, #bb86fc, #ff79c6);
        padding: 6px 18px;
        border-radius: 30px;
        font-size: 0.9rem;
        font-weight: 800;
        color: #120822;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        display: inline-block;
        margin-bottom: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# 3. Model & Data Initialization
@st.cache_resource
def load_and_train():
    df = pd.read_csv('housing_dataset.csv')
    X = df.drop(columns=['Price_USD'])
    y = df['Price_USD']
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    return model

model = load_and_train()

# 4. Premium Hero Header
st.markdown("""
    <div class="hero-container">
        <div class="title-text">✨ Property Valuation AI</div>
        <p style="color: #aeb6bf; font-size: 1.15rem; margin: 0; position: relative; z-index: 1;">
            Intelligent market analysis powered by Ensemble Learning
        </p>
    </div>
""", unsafe_allow_html=True)

# 5. UI Layout (Fluid 2-Column)
col_left, col_right = st.columns([1, 1.2], gap="large")

with col_left:
    st.markdown("""
        <div class="glass-card" style="margin-bottom: 15px;">
            <div class="badge-label" style="background: rgba(255,255,255,0.1); color: #bb86fc;">Property Specs</div>
        </div>
    """, unsafe_allow_html=True)
    
    sqft = st.slider("Total Area (Sq. Ft.)", 800, 4500, 2200, step=50)
    bedrooms = st.slider("Bedrooms", 1, 5, 3)
    bathrooms = st.slider("Bathrooms", 1, 4, 2)
    age = st.slider("Property Age (Years)", 0.0, 40.0, 5.0, step=0.5)
    distance = st.slider("Distance to City Center (km)", 1.0, 25.0, 8.0, step=0.5)

with col_right:
    # Model Prediction
    input_df = pd.DataFrame([{
        'Square_Feet': sqft,
        'Bedrooms': bedrooms,
        'Bathrooms': bathrooms,
        'Age_Years': age,
        'Distance_City_Km': distance
    }])
    
    predicted_price = model.predict(input_df)[0]
    
    # Elegant Output Card
    st.markdown(f"""
        <div class="glass-card" style="text-align: center; display: flex; flex-direction: column; justify-content: center; align-items: center;">
            <div class="badge-label">Predicted Value</div>
            <div class="price-value">
                ${predicted_price:,.0f}
            </div>
            <div style="color: #aeb6bf; font-size: 0.95rem; margin-top: 10px;">
                Confidence Metric: <span style="color: #8be9fd;">Optimal</span>
            </div>
        </div>
    """, unsafe_allow_html=True)
    
    st.write("")
    
    # Plotly Elegant Gauge
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=predicted_price,
        number={'prefix': "$", 'font': {'color': "#ffffff", 'size': 24}},
        domain={'x': [0, 1], 'y': [0, 1]},
        gauge={
            'axis': {'range': [100000, 1000000], 'tickwidth': 0, 'tickcolor': "rgba(0,0,0,0)", 'tickfont': {'color': '#aeb6bf'}},
            'bar': {'color': "#ff79c6", 'thickness': 0.6},
            'bgcolor': "rgba(255,255,255,0.05)",
            'bordercolor': "rgba(0,0,0,0)",
            'steps': [
                {'range': [100000, 1000000], 'color': "rgba(187, 134, 252, 0.1)"}
            ],
            'threshold': {
                'line': {'color': "#8be9fd", 'width': 4},
                'thickness': 0.8,
                'value': predicted_price
            }
        }
    ))
    
    fig.update_layout(
        height=220,
        margin=dict(l=20, r=20, t=20, b=10),
        paper_bgcolor='rgba(0,0,0,0)',
        font={'color': "#f8f9fa", 'family': 'Inter, sans-serif'}
    )
    
    st.plotly_chart(fig, use_container_width=True)