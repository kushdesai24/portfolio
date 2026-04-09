import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import LabelEncoder

st.set_page_config(page_title="Statistical Modeling", page_icon="📈", layout="wide")
st.title("📈 Statistical Modeling — Insurance Claim Cost Predictor")
st.markdown("**Multivariate OLS Regression** trained on insurance data to predict annual claim costs.")

# ── Generate dataset ──────────────────────────────────────────────────────────
@st.cache_data
def generate_data(n=1000):
    np.random.seed(42)
    age        = np.random.randint(18, 75, n)
    bmi        = np.round(np.random.normal(30, 6, n).clip(15, 50), 1)
    smoker     = np.random.choice([0, 1], n, p=[0.80, 0.20])
    children   = np.random.randint(0, 6, n)
    region     = np.random.choice(['northeast','northwest','southeast','southwest'], n)
    region_enc = LabelEncoder().fit_transform(region)

    noise = np.random.normal(0, 2500, n)
    charges = (3500
               + 280  * age
               + 400  * bmi
               + 14000 * smoker
               + 600  * children
               + 300  * region_enc
               + noise).clip(500)

    return pd.DataFrame({
        'age': age, 'bmi': bmi, 'smoker': smoker,
        'children': children, 'region': region,
        'region_enc': region_enc, 'charges': np.round(charges, 2)
    })

df = generate_data()

# ── Train model ───────────────────────────────────────────────────────────────
features = ['age', 'bmi', 'smoker', 'children', 'region_enc']
X = df[features]
y = df['charges']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

r2   = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

# ── Metrics row ───────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
c1.metric("R² Score",        f"{r2:.3f}",          "model fit quality")
c2.metric("RMSE",            f"${rmse:,.0f}",      "avg prediction error")
c3.metric("Training samples", f"{len(X_train):,}", "80% split")
c4.metric("Features",        len(features),         "multivariate")

st.divider()

# ── Live prediction sidebar ───────────────────────────────────────────────────
st.sidebar.header("Try a live prediction")
age_in      = st.sidebar.slider("Age",        18, 74, 35)
bmi_in      = st.sidebar.slider("BMI",        15.0, 50.0, 26.0, 0.1)
smoker_in   = st.sidebar.selectbox("Smoker",  ["No","Yes"])
children_in = st.sidebar.slider("Children",   0, 5, 1)
region_in   = st.sidebar.selectbox("Region",  ['northeast','northwest','southeast','southwest'])

region_map  = {'northeast':0,'northwest':1,'southeast':2,'southwest':3}
smoker_val  = 1 if smoker_in == "Yes" else 0
region_val  = region_map[region_in]

user_input  = np.array([[age_in, bmi_in, smoker_val, children_in, region_val]])
prediction  = model.predict(user_input)[0]

st.sidebar.divider()
st.sidebar.markdown(f"### Predicted cost")
st.sidebar.markdown(f"## ${prediction:,.2f}")
risk = "High risk" if prediction > 20000 else "Medium risk" if prediction > 10000 else "Low risk"
color = "🔴" if prediction > 20000 else "🟡" if prediction > 10000 else "🟢"
st.sidebar.markdown(f"{color} {risk}")

# ── Tabs: charts + coefficients + raw data ────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["Actual vs Predicted", "Feature Impact", "Coefficients", "Raw Data"])

with tab1:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=y_test, y=y_pred, mode='markers',
        marker=dict(color='#378ADD', opacity=0.5, size=5),
        name='Predictions'
    ))
    mn, mx = int(y_test.min()), int(y_test.max())
    fig.add_trace(go.Scatter(
        x=[mn, mx], y=[mn, mx],
        mode='lines', line=dict(color='#E24B4A', dash='dash', width=2),
        name='Perfect fit'
    ))
    fig.update_layout(
        title="Actual vs Predicted Claim Costs",
        xaxis_title="Actual ($)", yaxis_title="Predicted ($)",
        height=420, template="simple_white"
    )
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    fig2 = px.scatter(df, x='age', y='charges', color='smoker',
                      color_discrete_map={0:'#378ADD', 1:'#E24B4A'},
                      labels={'charges':'Annual Claim Cost ($)', 'age':'Age', 'smoker':'Smoker'},
                      title="Claim Cost vs Age (colored by smoking status)",
                      opacity=0.5, height=420)
    st.plotly_chart(fig2, use_container_width=True)

    fig3 = px.box(df, x='children', y='charges',
                  title="Claim Cost Distribution by Number of Children",
                  labels={'charges':'Claim Cost ($)', 'children':'Children'},
                  color='children', height=380)
    st.plotly_chart(fig3, use_container_width=True)

with tab3:
    coef_df = pd.DataFrame({
        'Feature': ['Age', 'BMI', 'Smoker', 'Children', 'Region'],
        'Coefficient ($)': np.round(model.coef_, 2),
        'Interpretation': [
            'Each additional year adds ~$280/yr',
            'Each BMI unit adds ~$400/yr',
            'Smoking adds ~$14,000/yr',
            'Each child adds ~$600/yr',
            'Region effect'
        ]
    })
    st.dataframe(coef_df, use_container_width=True, hide_index=True)
    st.info(f"**Intercept:** ${model.intercept_:,.2f}  |  Formula: `cost = {model.intercept_:.0f} + 280×age + 400×bmi + 14000×smoker + 600×children`")

with tab4:
    st.dataframe(df.drop(columns=['region_enc']).head(100), use_container_width=True, hide_index=True)
    st.caption("Showing first 100 of 1,000 records")
