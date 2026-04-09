import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta

st.set_page_config(page_title="Anomaly Detection", page_icon="🚨", layout="wide")
st.title("🚨 Anomaly Detection — Insurance Traffic & Lead Monitor")
st.markdown("**Z-score + IQR based detection** on daily website traffic and lead generation metrics.")

# ── Sidebar controls ──────────────────────────────────────────────────────────
st.sidebar.header("Detection Settings")
sensitivity   = st.sidebar.select_slider("Sensitivity", options=["Low","Medium","High"], value="Medium")
metric_choice = st.sidebar.selectbox("Metric to monitor", ["Website Sessions", "Leads Generated", "Bounce Rate (%)"])
days          = st.sidebar.slider("Days of data", 30, 120, 60)
spike_seed    = st.sidebar.slider("Data seed (reshuffle)", 1, 50, 7)

# ── Generate time-series ──────────────────────────────────────────────────────
@st.cache_data
def generate_ts(n_days, seed, metric):
    np.random.seed(seed)
    dates = [datetime(2024, 9, 1) + timedelta(days=i) for i in range(n_days)]

    if metric == "Website Sessions":
        base = 420
        noise_scale = 60
        spike_up, spike_down = 780, -320
    elif metric == "Leads Generated":
        base = 28
        noise_scale = 5
        spike_up, spike_down = 52, -18
    else:
        base = 48
        noise_scale = 6
        spike_up, spike_down = 30, -20

    values = base + np.random.normal(0, noise_scale, n_days)

    spike_positions = sorted(np.random.choice(range(5, n_days-5), 4, replace=False))
    values[spike_positions[0]] += spike_up
    values[spike_positions[1]] += spike_down
    values[spike_positions[2]] += spike_up * 0.75
    values[spike_positions[3]] += spike_down * 0.6

    values = np.round(values.clip(1), 1)
    return pd.DataFrame({'date': dates, 'value': values})

df = generate_ts(days, spike_seed, metric_choice)

# ── Detect anomalies ──────────────────────────────────────────────────────────
z_thresh = {"Low": 2.8, "Medium": 2.0, "High": 1.5}[sensitivity]
mean_val = df['value'].mean()
std_val  = df['value'].std()
Q1, Q3   = df['value'].quantile(0.25), df['value'].quantile(0.75)
IQR      = Q3 - Q1

upper_z   = mean_val + z_thresh * std_val
lower_z   = mean_val - z_thresh * std_val
upper_iqr = Q3 + 1.5 * IQR
lower_iqr = Q1 - 1.5 * IQR

upper_bound = min(upper_z, upper_iqr)
lower_bound = max(lower_z, lower_iqr)

df['is_anomaly'] = (df['value'] > upper_bound) | (df['value'] < lower_bound)
df['direction']  = np.where(df['value'] > upper_bound, 'Spike', 'Drop')
df['pct_dev']    = np.round((df['value'] - mean_val) / mean_val * 100, 1)

anomalies = df[df['is_anomaly']]

# ── Metrics ───────────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
c1.metric("Anomalies found",   len(anomalies),                "flagged points")
c2.metric("Baseline mean",     f"{mean_val:.1f}",             metric_choice.split()[0])
c3.metric("Upper bound",       f"{upper_bound:.1f}",          f"z={z_thresh}")
c4.metric("Lower bound",       f"{lower_bound:.1f}",          "IQR+Z hybrid")

# ── Alert boxes ───────────────────────────────────────────────────────────────
if len(anomalies) > 0:
    st.error(f"**{len(anomalies)} anomalies detected** — review the flagged dates below")
    for _, row in anomalies.iterrows():
        direction_emoji = "⬆️" if row['direction'] == 'Spike' else "⬇️"
        st.warning(f"{direction_emoji} **{row['date'].strftime('%b %d, %Y')}** — {row['direction']}: "
                   f"{row['value']:.1f} ({row['pct_dev']:+.1f}% vs baseline of {mean_val:.1f})")
else:
    st.success("No anomalies detected at current sensitivity level.")

st.divider()

# ── Main chart ────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["Time Series", "Distribution", "Anomaly Table"])

with tab1:
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df['date'], y=[upper_bound]*len(df),
        mode='lines', line=dict(color='#E24B4A', dash='dash', width=1.5),
        name='Upper bound', opacity=0.6
    ))
    fig.add_trace(go.Scatter(
        x=df['date'], y=[lower_bound]*len(df),
        mode='lines', line=dict(color='#E24B4A', dash='dash', width=1.5),
        name='Lower bound', opacity=0.6,
        fill='tonexty', fillcolor='rgba(226,75,74,0.06)'
    ))
    fig.add_trace(go.Scatter(
        x=df['date'], y=[mean_val]*len(df),
        mode='lines', line=dict(color='#888780', dash='dot', width=1),
        name='Baseline mean'
    ))
    fig.add_trace(go.Scatter(
        x=df['date'], y=df['value'],
        mode='lines+markers',
        line=dict(color='#378ADD', width=2),
        marker=dict(size=4, color='#378ADD'),
        name=metric_choice
    ))
    if len(anomalies) > 0:
        fig.add_trace(go.Scatter(
            x=anomalies['date'], y=anomalies['value'],
            mode='markers',
            marker=dict(color='#E24B4A', size=12, symbol='circle',
                        line=dict(color='#A32D2D', width=2)),
            name='Anomaly'
        ))

    fig.update_layout(
        title=f"{metric_choice} — Anomaly Detection ({sensitivity} sensitivity)",
        xaxis_title="Date", yaxis_title=metric_choice,
        height=420, template="simple_white", hovermode='x unified'
    )
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    fig2 = go.Figure()
    fig2.add_trace(go.Histogram(
        x=df[~df['is_anomaly']]['value'],
        name='Normal', marker_color='#378ADD', opacity=0.7, nbinsx=25
    ))
    fig2.add_trace(go.Histogram(
        x=df[df['is_anomaly']]['value'],
        name='Anomaly', marker_color='#E24B4A', opacity=0.9, nbinsx=10
    ))
    fig2.add_vline(x=mean_val, line_dash='dot', line_color='#888780',
                   annotation_text=f"Mean: {mean_val:.1f}")
    fig2.add_vline(x=upper_bound, line_dash='dash', line_color='#E24B4A',
                   annotation_text=f"Upper: {upper_bound:.1f}")
    fig2.update_layout(
        title="Value Distribution — Normal vs Anomaly",
        xaxis_title=metric_choice, yaxis_title="Count",
        barmode='overlay', height=380, template='simple_white'
    )
    st.plotly_chart(fig2, use_container_width=True)

with tab3:
    if len(anomalies) > 0:
        display = anomalies[['date','value','direction','pct_dev']].copy()
        display.columns = ['Date', metric_choice, 'Direction', '% Deviation from Mean']
        display['Date'] = display['Date'].dt.strftime('%b %d, %Y')
        st.dataframe(display, use_container_width=True, hide_index=True)
    else:
        st.info("No anomalies detected. Try increasing sensitivity in the sidebar.")

st.divider()
st.markdown("**How it works:** This detector flags points outside `mean ± Z×std` AND `Q3/Q1 ± 1.5×IQR`. "
            "Using both methods reduces false positives from skewed distributions — important for real insurance data.")
