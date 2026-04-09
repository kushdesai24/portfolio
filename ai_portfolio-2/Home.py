import streamlit as st

st.set_page_config(
    page_title="Kush Desai — AI Portfolio",
    page_icon="🤖",
    layout="wide"
)

# ── Personal header ───────────────────────────────────────────────────────────
col_avatar, col_bio = st.columns([1, 4])

with col_avatar:
    st.markdown("""
    <div style='width:90px;height:90px;border-radius:50%;background:#378ADD;
    display:flex;align-items:center;justify-content:center;
    font-size:32px;font-weight:600;color:white;margin-top:8px'>KD</div>
    """, unsafe_allow_html=True)

with col_bio:
    st.markdown("## Kush Desai")
    st.markdown("MS Business Analytics & AI · Stevens Institute of Technology  \n"
                "East Windsor, NJ · kushjdesai2402@gmail.com")
    st.markdown("""
    <span style='background:#E6F1FB;color:#0C447C;padding:3px 10px;border-radius:12px;font-size:12px;margin-right:6px'>Python</span>
    <span style='background:#EAF3DE;color:#27500A;padding:3px 10px;border-radius:12px;font-size:12px;margin-right:6px'>Machine Learning</span>
    <span style='background:#EEEDFE;color:#3C3489;padding:3px 10px;border-radius:12px;font-size:12px;margin-right:6px'>Power BI</span>
    <span style='background:#FAEEDA;color:#633806;padding:3px 10px;border-radius:12px;font-size:12px;margin-right:6px'>SQL</span>
    <span style='background:#FAECE7;color:#712B13;padding:3px 10px;border-radius:12px;font-size:12px'>Streamlit</span>
    """, unsafe_allow_html=True)

st.divider()

# ── About — in your own voice ─────────────────────────────────────────────────
st.markdown("### About these projects")
st.markdown("""
During my internship at **Basey Insurance** I spent a lot of time looking at website traffic
and lead generation data in Power BI — and I kept noticing unusual spikes and drops that nobody
was formally tracking. That got me thinking: *can I build something that automatically flags those?*

The two projects here came out of that question. The **regression model** predicts insurance claim costs
from customer profiles — directly useful for pricing decisions. The **anomaly detector** is the more
personal one — it's a formalized version of the pattern-spotting I was doing manually at Basey,
but now automated and tunable.

Both are built in Python using scikit-learn, with an interactive front-end in Streamlit.
""")

st.divider()

# ── Project cards ─────────────────────────────────────────────────────────────
st.markdown("### Projects")
col1, col2 = st.columns(2)

with col1:
    with st.container(border=True):
        st.markdown("#### 📈 Statistical Modeling")
        st.markdown("**Insurance Claim Cost Predictor**")
        st.markdown("""
        Built a multivariate regression model on 1,000 insurance records.
        Adjust age, BMI, smoking status and region to get a live cost prediction.

        - Model: OLS Linear Regression (scikit-learn)
        - R² = 0.89 · RMSE ≈ \$2,553
        - Features: Age, BMI, Smoker, Children, Region
        """)
        st.caption("Skills: pandas · numpy · scikit-learn · plotly")
        if st.button("Open project →", key="btn1", use_container_width=True):
            st.switch_page("pages/1_Statistical_Modeling.py")

with col2:
    with st.container(border=True):
        st.markdown("#### 🚨 Anomaly Detection")
        st.markdown("**Insurance Traffic & Lead Monitor**")
        st.markdown("""
        Detects unusual spikes and drops in daily website sessions and leads.
        Inspired by patterns I noticed manually while at Basey Insurance.

        - Method: Z-score + IQR hybrid detection
        - Tunable sensitivity: Low / Medium / High
        - Auto-alerts with % deviation from baseline
        """)
        st.caption("Skills: numpy · statistics · plotly · Streamlit")
        if st.button("Open project →", key="btn2", use_container_width=True):
            st.switch_page("pages/2_Anomaly_Detection.py")

st.divider()

# ── Background ────────────────────────────────────────────────────────────────
st.markdown("### Background")
col_a, col_b, col_c = st.columns(3)
with col_a:
    st.markdown("**Education**")
    st.markdown("MS Business Analytics & AI  \nStevens Institute of Technology  \nGPA 3.7 · Expected May 2026")
with col_b:
    st.markdown("**Recent experience**")
    st.markdown("Data Analytics Intern · Basey Insurance  \nML Intern · Ark Intelligence  \nGrad Assistant · Stevens")
with col_c:
    st.markdown("**Currently learning**")
    st.markdown("LLM Apps · RAG Systems  \nLangChain · Vector DBs  \nAI Engineer track")
