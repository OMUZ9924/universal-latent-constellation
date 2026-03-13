import streamlit as st
import folium
from streamlit_folium import folium_static
import numpy as np

# Set page config
st.set_page_config(page_title="TERRALERT: FR-Alert Simulator", layout="wide")

# Sidebar Controls (Shows you understand the telecom physics)
st.sidebar.header("📡 FR-Alert Antenna Parameters")
frequency = st.sidebar.slider("Frequency Band (MHz)", 700, 2600, 800)
tx_power = st.sidebar.slider("Transmit Power (dBm)", 20, 60, 43)
antenna_height = st.sidebar.slider("Antenna Height (m)", 10, 50, 25)

st.sidebar.markdown("---")
st.sidebar.header("🏔️ Environmental Friction (st-GNN Mock)")
urban_density = st.sidebar.slider("Urban Density Friction", 0.1, 1.0, 0.5)

# Main Dashboard Title
st.title("🚨 TERRALERT: Cell Broadcast Spatialization Engine")
st.markdown("""
*Prototype developed by Maamar Arbouz.* This dashboard simulates the discrepancy between **Administrative Boundaries** (Target Zone) and **Actual RF Propagation** (Spillover / Effets de bord).
""")

# Base Map centered on Avignon (The Professor's City!)
avignon_coords = [43.9493, 4.8055]
m = folium.Map(location=avignon_coords, zoom_start=13, tiles="CartoDB dark_matter")

# 1. Plot the Cell Tower
folium.Marker(
    avignon_coords,
    popup="FR-Alert Base Station",
    icon=folium.Icon(color="red", icon="info-sign")
).add_to(m)

# 2. Draw the "Administrative Boundary" (What the prefecture wants to alert)
# We mock this as a perfect circle (Radius = 2.5 km)
TARGET_RADIUS_M = 2500  # administrative alert zone radius in metres
target_radius = TARGET_RADIUS_M
folium.Circle(
    radius=target_radius,
    location=avignon_coords,
    color="#00FF00",
    fill=True,
    fill_opacity=0.2,
    popup="Target Administrative Zone"
).add_to(m)

# 3. Simulate the "Actual Signal Footprint" with Spillover (bavage)
# The signal propagates beyond the administrative boundary due to RF physics.
# POWER_DISTANCE_FACTOR: empirical metres of extra range per dBm of transmit power
# FREQUENCY_ATTENUATION_FACTOR: higher frequencies attenuate faster (metres lost per MHz)
POWER_DISTANCE_FACTOR = 30      # m / dBm
FREQUENCY_ATTENUATION_FACTOR = 0.5  # m / MHz
spillover_radius = (
    target_radius
    + (tx_power * POWER_DISTANCE_FACTOR)
    - (frequency * FREQUENCY_ATTENUATION_FACTOR) * urban_density
)
if spillover_radius < target_radius:
    spillover_radius = target_radius + 500

folium.Circle(
    radius=spillover_radius,
    location=avignon_coords,
    color="#FF0000",
    dash_array="10",
    fill=False,
    weight=3,
    popup="Actual RF Spillover (Over-alerting)"
).add_to(m)

# Display the map in Streamlit
folium_static(m, width=1000, height=500)

# Display Analytics (To show you understand crisis management metrics)
st.subheader("📊 Spatial Inaccuracy Metrics")
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Targeted Area (km²)", f"{np.pi * (target_radius/1000)**2:.2f}")
with col2:
    st.metric("Actual Broadcast Area (km²)", f"{np.pi * (spillover_radius/1000)**2:.2f}")
with col3:
    # Calculating the difference
    spill_area = (np.pi * (spillover_radius/1000)**2) - (np.pi * (target_radius/1000)**2)
    st.metric("⚠️ Spillover Zone (Over-Alerted km²)", f"+{spill_area:.2f}", delta_color="inverse")

st.info("💡 **Architectural Note:** In the final production version, this simple radii simulation will be replaced by a **Spatio-Temporal Graph Neural Network (st-GNN)** integrating dynamic building footprints (BD TOPO) and Digital Elevation Models (DEM) for hyper-precise friction mapping.")
