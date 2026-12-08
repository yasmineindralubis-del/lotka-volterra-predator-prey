
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.integrate import solve_ivp

# PAGE CONFIGURATION
st.set_page_config(
    page_title="Marine Predator-Prey Model",
    page_icon="🐟",
    layout="wide"
)

# PASTEL THEME
PINK = "#E8AFC2"
LAVENDER = "#B98ACB"
BABY_PINK = "#F4C6D7"
TEXT = "#5B4B58"

st.markdown("""
<style>
.stApp {
    background-color: #FFFCFE;
    color: #5B4B58;
}
h1, h2, h3 {
    color: #A65F82;
}
div[data-testid="stMetric"] {
    background: #FFF3F8;
    border: 1px solid #F4C6D7;
    padding: 15px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

# MODEL FUNCTION
def ecosystem_model(t, y, alpha, beta, delta, gamma, F_N, F_P):
    N, P = y
    dNdt = alpha * N - beta * N * P - F_N * N
    dPdt = delta * N * P - gamma * P - F_P * P
    return [dNdt, dPdt]

# SIDEBAR PARAMETERS
st.sidebar.header("⚙️ Model Parameters")

alpha = st.sidebar.slider("Prey growth rate (α)", 0.1, 1.5, 0.8, 0.05)
beta = st.sidebar.slider("Predation rate (β)", 0.001, 0.05, 0.02, 0.001)
delta = st.sidebar.slider("Predator growth rate (δ)", 0.001, 0.02, 0.005, 0.001)
gamma = st.sidebar.slider("Predator decline rate (γ)", 0.1, 1.0, 0.4, 0.05)

st.sidebar.header("🎣 Harvesting")

F_N = st.sidebar.slider("Small fish harvesting rate", 0.0, 0.5, 0.15, 0.01)
F_P = st.sidebar.slider("Grouper harvesting rate", 0.0, 0.3, 0.05, 0.01)

st.sidebar.header("Initial Conditions")

N0 = st.sidebar.slider("Initial small fish biomass", 10, 200, 100)
P0 = st.sidebar.slider("Initial grouper biomass", 5, 100, 15)
T = st.sidebar.slider("Simulation period (years)", 5, 50, 30)

# SIMULATION
time = np.linspace(0, T, 1500)

result_no = solve_ivp(
    ecosystem_model, [0, T], [N0, P0],
    args=(alpha, beta, delta, gamma, 0.0, 0.0),
    t_eval=time
)

result_harvest = solve_ivp(
    ecosystem_model, [0, T], [N0, P0],
    args=(alpha, beta, delta, gamma, F_N, F_P),
    t_eval=time
)

N_no, P_no = result_no.y
N_h, P_h = result_harvest.y

# HEADER
st.title("🐟 Marine Predator–Prey Model")
st.markdown(
    "### Lotka–Volterra Simulation: Small Fish and Grouper"
)
st.write(
    "An interactive simulation of predator–prey biomass dynamics "
    "under different harvesting conditions."
)

st.info(
    "Model parameters are hypothetical assumptions for simulation, "
    "not direct field measurements."
)

# METRICS
c1, c2, c3 = st.columns(3)

c1.metric("Initial Small Fish", f"{N0} ton/km²")
c2.metric("Initial Grouper", f"{P0} ton/km²")
c3.metric("Simulation Period", f"{T} years")

# TIME SERIES
st.subheader("📈 Population Dynamics")

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=time, y=N_no, name="Small Fish — No Harvest",
    line=dict(color=PINK, width=2.5)
))
fig.add_trace(go.Scatter(
    x=time, y=P_h, name="Grouper — With Harvest",
    line=dict(color=LAVENDER, width=2.5, dash="dash")
))
fig.add_trace(go.Scatter(
    x=time, y=N_h, name="Small Fish — With Harvest",
    line=dict(color=BABY_PINK, width=2.5)
))
fig.add_trace(go.Scatter(
    x=time, y=P_no, name="Grouper — No Harvest",
    line=dict(color="#A78BC5", width=2.5, dash="dash")
))

fig.update_layout(
    xaxis_title="Time (Years)",
    yaxis_title="Biomass (ton/km²)",
    template="plotly_white",
    height=500,
    legend=dict(orientation="h", y=-0.2)
)
st.plotly_chart(fig, use_container_width=True)

# PHASE DIAGRAM
st.subheader("🔄 Predator–Prey Phase Diagram")

phase = go.Figure()

phase.add_trace(go.Scatter(
    x=N_no, y=P_no, mode="lines",
    name="Without Harvesting",
    line=dict(color=PINK, width=2.5)
))
phase.add_trace(go.Scatter(
    x=N_h, y=P_h, mode="lines",
    name="With Harvesting",
    line=dict(color=LAVENDER, width=2.5)
))
phase.add_trace(go.Scatter(
    x=[N0], y=[P0], mode="markers",
    name="Initial Biomass",
    marker=dict(color=TEXT, size=10)
))

phase.update_layout(
    xaxis_title="Small Fish Biomass (ton/km²)",
    yaxis_title="Grouper Biomass (ton/km²)",
    template="plotly_white",
    height=450
)
st.plotly_chart(phase, use_container_width=True)

# STATISTICS
st.subheader("📊 Statistical Summary")

summary = pd.DataFrame({
    "Organism": ["Small Fish", "Small Fish", "Grouper", "Grouper"],
    "Scenario": [
        "Without Harvesting", "With Harvesting",
        "Without Harvesting", "With Harvesting"
    ],
    "Minimum": [
        np.min(N_no), np.min(N_h),
        np.min(P_no), np.min(P_h)
    ],
    "Maximum": [
        np.max(N_no), np.max(N_h),
        np.max(P_no), np.max(P_h)
    ],
    "Mean": [
        np.mean(N_no), np.mean(N_h),
        np.mean(P_no), np.mean(P_h)
    ]
})

st.dataframe(
    summary.round(2),
    use_container_width=True,
    hide_index=True
)

# EQUILIBRIUM
st.subheader("⚖️ Equilibrium Analysis")

if alpha > F_N:
    N_eq = (gamma + F_P) / delta
    P_eq = (alpha - F_N) / beta

    st.write(
        f"**With harvesting:** Small fish = {N_eq:.2f} ton/km² "
        f"and grouper = {P_eq:.2f} ton/km²."
    )
else:
    st.warning(
        "No positive coexistence equilibrium exists for the selected "
        "harvesting parameters."
    )

st.caption(
    "Equilibrium values are mathematical results, not necessarily "
    "the final values of the simulated trajectories."
)

# FOOTER
st.divider()
st.caption(
    "Marine Predator–Prey Model | Modified Lotka–Volterra | Python"
)
