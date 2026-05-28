"""
Streamlit frontend dashboard for the Pakistani clothing size recommendation system.
Interfaces with the FastAPI backend, implements Render wake-up handling,
displays prediction inputs and results using premium brand styling, and provides sidebar analytics.
"""

import sys
import time
from pathlib import Path
import requests
import streamlit as st
import pandas as pd

# Set up page configurations FIRST before any other streamlit API calls
st.set_page_config(
    page_title="Pakistani Brand Size Predictor",
    page_icon="👚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Check if a secrets.toml file exists locally or if running on Streamlit Cloud
# This prevents Streamlit from showing a warning banner at the top of the local app
import os
secrets_exist = (
    Path(".streamlit/secrets.toml").exists() or 
    Path("~/.streamlit/secrets.toml").expanduser().exists() or
    os.getenv("STREAMLIT_SHARING") is not None
)

if secrets_exist:
    try:
        API_URL: str = st.secrets.get("API_URL", "http://127.0.0.1:8000")
    except Exception:
        API_URL = "http://127.0.0.1:8000"
else:
    API_URL = "http://127.0.0.1:8000"

# ==========================================
# CUSTOM THEME & CSS STYLING
# ==========================================

# Premium Brand Colors:
# Primary:    #8B2252 (Rich Plum / Burgundy)
# Secondary:  #D4AF37 (Warm Gold / Antique Gold)
# Background: #FDF6EC (Warm Cream / Linen)
# Text:      #2C2C2C (Deep Charcoal)
CUSTOM_CSS = """
<style>
    /* Background adjustments */
    .stApp {
        background-color: #FDF6EC;
        color: #2C2C2C;
        font-family: 'Inter', 'Outfit', sans-serif;
    }
    
    /* Header customizations */
    h1, h2, h3 {
        color: #8B2252 !important;
        font-weight: 700;
    }
    
    /* Buttons custom styling */
    div.stButton > button:first-child {
        background-color: #8B2252;
        color: white;
        border-radius: 8px;
        border: 2px solid #D4AF37;
        font-size: 1.1rem;
        font-weight: bold;
        padding: 0.5rem 2rem;
        transition: all 0.3s ease;
    }
    div.stButton > button:first-child:hover {
        background-color: #D4AF37;
        color: #8B2252;
        border-color: #8B2252;
    }
    
    /* Input field borders styling */
    .stNumberInput input, .stSelectbox select, .stSlider > div {
        border-color: #8B2252;
    }
    
    /* Custom info card styling */
    .results-card {
        background-color: #FFFFFF;
        border: 2px solid #D4AF37;
        border-radius: 12px;
        padding: 24px;
        box-shadow: 0 4px 6px rgba(139, 34, 82, 0.08);
    }

    /* 3D Rotating Size Cube scene */
    .scene {
        width: 160px;
        height: 160px;
        perspective: 600px;
        margin: 40px auto;
    }

    .cube {
        width: 100%;
        height: 100%;
        position: relative;
        transform-style: preserve-3d;
        animation: rotateCube 16s infinite linear;
    }

    @keyframes rotateCube {
        0% { transform: rotateX(0deg) rotateY(0deg) rotateZ(0deg); }
        100% { transform: rotateX(360deg) rotateY(360deg) rotateZ(360deg); }
    }

    .cube__face {
        position: absolute;
        width: 160px;
        height: 160px;
        border: 2px solid #D4AF37;
        line-height: 160px;
        font-size: 2.8rem;
        font-weight: 800;
        color: white;
        text-align: center;
        border-radius: 12px;
        background: linear-gradient(135deg, rgba(139, 34, 82, 0.9) 0%, rgba(94, 20, 53, 0.9) 100%);
        backdrop-filter: blur(5px);
        box-shadow: inset 0 0 20px rgba(255, 255, 255, 0.2), 0 0 15px rgba(139, 34, 82, 0.3);
    }

    /* Cube face positions */
    .cube__face--front  { transform: rotateY(  0deg) translateZ(80px); }
    .cube__face--back   { transform: rotateY(180deg) translateZ(80px); }
    .cube__face--right  { transform: rotateY( 90deg) translateZ(80px); }
    .cube__face--left   { transform: rotateY(-90deg) translateZ(80px); }
    .cube__face--top    { transform: rotateX( 90deg) translateZ(80px); }
    .cube__face--bottom { transform: rotateX(-90deg) translateZ(80px); }

    /* 3D Card flip entrance */
    @keyframes flipEntrance {
        0% {
            transform: rotateY(-90deg) rotateX(15deg) scale(0.85);
            opacity: 0;
        }
        100% {
            transform: rotateY(0deg) rotateX(0deg) scale(1);
            opacity: 1;
        }
    }

    .results-card-3d {
        background: linear-gradient(135deg, #8B2252 0%, #5E1435 100%);
        border: 2px solid #D4AF37;
        border-radius: 15px;
        padding: 30px;
        text-align: center;
        color: white;
        box-shadow: 0 15px 30px rgba(139, 34, 82, 0.25), 0 0 15px rgba(212, 175, 55, 0.1);
        transform-style: preserve-3d;
        perspective: 1000px;
        animation: flipEntrance 0.8s cubic-bezier(0.175, 0.885, 0.32, 1.275) forwards;
        transition: transform 0.4s cubic-bezier(0.25, 0.8, 0.25, 1), box-shadow 0.4s ease;
    }

    .results-card-3d:hover {
        transform: translateY(-8px) rotateX(8deg) rotateY(-8deg);
        box-shadow: 0 25px 40px rgba(139, 34, 82, 0.35), 0 0 25px rgba(212, 175, 55, 0.25);
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ==========================================
# RENDER WAKE-UP HANDLER
# ==========================================

def wake_up_backend() -> bool:
    """
    Pings the health endpoint of the API backend.
    On Render free tier, server spins down after 15m.
    Tries 3 times with 10s intervals using st.spinner.
    """
    health_url = f"{API_URL}/api/v1/health"
    
    # Check if we already verified connection in this session
    if st.session_state.get("backend_online", False):
        return True

    with st.spinner("Waking up server... (first load takes ~30 sec on free tier)"):
        for attempt in range(1, 4):
            try:
                # Perform health ping
                response = requests.get(health_url, timeout=6)
                if response.status_code == 200:
                    st.session_state["backend_online"] = True
                    return True
            except requests.RequestException:
                pass
            
            # Wait for 10 seconds before next attempt (except on last iteration)
            if attempt < 3:
                time.sleep(10)
                
    return False

# Initialize backend online session state
if "backend_online" not in st.session_state:
    st.session_state["backend_online"] = False

# ==========================================
# MAIN INTERFACE IMPLEMENTATION
# ==========================================

# Brand Header Banner
st.markdown(
    """
    <div style="text-align: center; padding: 1.5rem 0; margin-bottom: 2rem; border-bottom: 3px double #D4AF37;">
        <h1 style="margin: 0; font-size: 3rem; letter-spacing: 1px;">PoshakFit AI</h1>
        <p style="margin: 5px 0 0 0; font-size: 1.2rem; color: #8B2252; font-style: italic;">
            Clothing Size Recommendation System for Pakistani Fashion Brands
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

# Trigger backend wake-up ping
is_online = wake_up_backend()

if not is_online:
    st.error(
        f"Unable to connect to the backend server at {API_URL}. "
        "The Render API service might be starting up or experiencing high traffic. "
        "Please refresh the page in a few moments."
    )
    st.stop()

# ==========================================
# FETCH DATA FROM API
# ==========================================

# Fetch supported brands
@st.cache_data(ttl=3600)
def fetch_brands() -> list:
    """Fetch list of brands and descriptions from API."""
    try:
        res = requests.get(f"{API_URL}/api/v1/brands")
        if res.status_code == 200:
            return res.json()
    except requests.RequestException:
        pass
    # Fallback to local configs if endpoint fails
    return [
        {"name": "Sapphire", "offset": -1, "description": "Runs small."},
        {"name": "Khaadi", "offset": 0, "description": "True to size."},
        {"name": "Limelight", "offset": -1, "description": "Runs small."},
        {"name": "Ethnic", "offset": 0, "description": "True to size."},
        {"name": "Zellbury", "offset": 1, "description": "Runs large."},
        {"name": "Gul Ahmed", "offset": 1, "description": "Runs large."}
    ]

brands_data = fetch_brands()
brand_names = [b["name"] for b in brands_data]

# Fetch historical analytics
def fetch_analytics() -> dict:
    """Fetch aggregated prediction analytics from API database."""
    try:
        res = requests.get(f"{API_URL}/api/v1/analytics")
        if res.status_code == 200:
            return res.json()
    except requests.RequestException:
        pass
    return {}

# ==========================================
# TWO-COLUMN LAYOUT
# ==========================================

col_input, col_result = st.columns([1, 1], gap="large")

with col_input:
    st.subheader("👕 Your Measurements & Fit")
    
    with st.form("size_predictor_form"):
        # Gender Selection
        gender = st.radio("Gender", ["Female", "Male"], horizontal=True)
        
        # Height & Weight Sliders
        # Setup dynamic defaults and bounds depending on gender choice
        if gender == "Male":
            min_h, max_h, def_h = 150, 195, 175
            min_w, max_w, def_w = 50, 110, 75
        else:
            min_h, max_h, def_h = 140, 185, 160
            min_w, max_w, def_w = 35, 95, 58

        height_cm = st.slider("Height (cm)", min_value=min_h, max_value=max_h, value=def_h)
        weight_kg = st.slider("Weight (kg)", min_value=min_w, max_value=max_w, value=def_w)
        age = st.slider("Age", min_value=16, max_value=60, value=28)
        
        # Fit Adjustments
        body_shape = st.selectbox(
            "Body Shape", 
            ["Hourglass", "Pear", "Apple", "Athletic", "Rectangle"],
            help="Select the shape that best matches your silhouette."
        )
        
        fit_preference = st.selectbox(
            "Fit Preference", 
            ["Regular", "Slim", "Loose"],
            help="Do you prefer clothing snug, standard, or roomy?"
        )
        
        # Brand & Sizing Category
        st.subheader("🛍️ Brand Choice")
        brand = st.selectbox("Fashion Brand", brand_names)
        
        # Display selected brand characteristics
        selected_brand_info = next((b for b in brands_data if b["name"] == brand), None)
        if selected_brand_info:
            st.caption(f"**Brand Sizing Detail**: {selected_brand_info['description']}")
            
        category = st.selectbox(
            "Clothing Category", 
            ["Kurta", "Shalwar Kameez", "Lawn Suit", "Formal Shirt", "Casual Top", "Trousers"]
        )

        submit_btn = st.form_submit_button("Recommend My Size")

# ==========================================
# RECOMMENDATION DISPLAY SECTION
# ==========================================

with col_result:
    st.subheader("✨ Recommendation Result")
    
    if submit_btn:
        # Formulate API Request
        payload = {
            "gender": gender,
            "height_cm": float(height_cm),
            "weight_kg": float(weight_kg),
            "age": int(age),
            "body_shape": body_shape,
            "fit_preference": fit_preference,
            "brand": brand,
            "category": category
        }
        
        # Query predict endpoint
        try:
            res = requests.post(f"{API_URL}/api/v1/predict", json=payload)
            if res.status_code == 200:
                result = res.json()
                
                # Extract response parameters
                size = result["predicted_size"]
                confidence = result["confidence"]
                risk = result["return_risk"]
                alts = result["alternative_sizes"]
                note = result["brand_note"]

                # Render recommendation card
                st.markdown(
                    f"""
                    <div class="results-card-3d">
                        <span style="margin: 0; font-size: 1rem; color: #D4AF37; text-transform: uppercase; letter-spacing: 2px; font-weight: bold; display: block;">RECOMMENDED SIZE</span>
                        <span style="margin: 10px 0 15px 0; font-size: 5rem; font-weight: 800; color: white; display: block; line-height: 1; text-shadow: 0 4px 10px rgba(0,0,0,0.3);">{size}</span>
                        <div style="border-top: 1px solid rgba(212, 175, 55, 0.3); padding-top: 15px; margin-top: 15px;">
                            <p style="font-size: 1rem; color: #FDF6EC; margin: 0; font-style: italic;">
                                <b>Fitting Note:</b> {note}
                            </p>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                
                # Confidence Progress Meter
                st.markdown(f"<div style='margin-top: 20px;'><b>Model Confidence:</b> {confidence:.0%}</div>", unsafe_allow_html=True)
                st.progress(confidence)

                # Return Sizing Risk Meter
                if risk < 30.0:
                    risk_color = "#2E7D32"  # Green
                    risk_lvl = "Low Risk"
                elif risk < 60.0:
                    risk_color = "#EF6C00"  # Orange
                    risk_lvl = "Moderate Risk"
                else:
                    risk_color = "#C62828"  # Red
                    risk_lvl = "High Risk"
                    
                st.markdown(
                    f"""
                    <div style='margin-top: 15px;'>
                        <b>Sizing Return Risk:</b> 
                        <span style='color: {risk_color}; font-weight: bold;'>{risk:.1f}% ({risk_lvl})</span>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                st.progress(risk / 100.0)

                # Alternative sizes
                if alts:
                    st.markdown("<div style='margin-top: 25px; border-top: 1px solid #D4AF37; padding-top: 15px;'></div>", unsafe_allow_html=True)
                    st.markdown("### 🔄 Alternative Sizing Matches")
                    for alt in alts:
                        st.markdown(
                            f"""
                            * **{alt['size']}** ({alt['fit_type']}) — *{alt['reason']}*
                            """
                        )
            else:
                st.error(f"Error from API server: {res.text}")
        except Exception as e:
            st.error(f"Failed to communicate with prediction service: {e}")
            
    else:
        # Welcoming header and 3D rotating size box cube intro
        st.markdown(
            """
            <div style="text-align: center; margin-top: 20px;">
                <p style="font-size: 1.1rem; color: #2C2C2C; font-weight: 500;">
                    Your personalized fit analysis will appear here.
                </p>
                <p style="font-size: 0.9rem; color: #8B2252; margin-bottom: 20px;">
                    Fill in your measurements and click "Recommend My Size"
                </p>
            </div>
            <div class="scene">
                <div class="cube">
                    <div class="cube__face cube__face--front">M</div>
                    <div class="cube__face cube__face--back">S</div>
                    <div class="cube__face cube__face--right">L</div>
                    <div class="cube__face cube__face--left">XS</div>
                    <div class="cube__face cube__face--top">XL</div>
                    <div class="cube__face cube__face--bottom">XXL</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

# ==========================================
# SIDEBAR HISTORICAL ANALYTICS
# ==========================================

with st.sidebar:
    st.image(
        "https://images.unsplash.com/photo-1544816155-12df9643f363?q=80&w=200&auto=format&fit=crop", 
        caption="Pakistani Fashion Analytics",
        use_column_width=True
    )
    
    st.markdown("## 📊 Global Usage Metrics")
    
    # Query database statistics
    stats = fetch_analytics()
    
    if stats and stats.get("total_predictions", 0) > 0:
        st.metric("Total Recommendations Made", f"{stats['total_predictions']:,}")
        
        col_side_a, col_side_b = st.columns(2)
        with col_side_a:
            st.metric("Avg Confidence", f"{stats['average_confidence']:.0%}")
        with col_side_b:
            st.metric("Avg Return Risk", f"{stats['average_return_risk']:.1f}%")
            
        # Size distribution plot
        st.markdown("### Recommended Size Spread")
        size_counts = stats["size_counts"]
        # Convert dictionary to DataFrame with order preserved
        ordered_sizes = ["XS", "S", "M", "L", "XL", "XXL"]
        chart_data = {sz: size_counts.get(sz, 0) for sz in ordered_sizes}
        df_chart = pd.DataFrame(list(chart_data.items()), columns=["Size", "Count"]).set_index("Size")
        st.bar_chart(df_chart)

        # Brand usage
        st.markdown("### Top Brands Checked")
        brand_counts = stats["brand_counts"]
        df_brands = pd.DataFrame(list(brand_counts.items()), columns=["Brand", "Checks"]).set_index("Brand")
        st.bar_chart(df_brands)
    else:
        st.caption("No recommendations logged in database yet. Be the first to try out the classifier!")
