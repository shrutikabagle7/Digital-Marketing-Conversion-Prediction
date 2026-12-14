import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Conversion Studio | Digital Marketing AI",
    page_icon="⚡",
    layout="wide",
)

# ----------------------------------------------------------------- styling
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Plus Jakarta Sans', sans-serif; }
.stApp { background: linear-gradient(180deg, #090d16 0%, #0d1322 100%); color: #f1f5f9; }
.hero-box { background: linear-gradient(135deg, #131b2e, #0f172a);
    border: 1px solid rgba(148,163,184,.2); border-radius: 18px;
    padding: 24px 28px; margin-bottom: 20px; }
.hero-badge { display:inline-block; padding:4px 12px; border-radius:999px;
    font-size:.75rem; font-weight:700; color:#fbbf24;
    background:rgba(245,158,11,.15); margin-bottom:10px; }
.hero-title { font-size:2rem; font-weight:800; color:#fff; margin:0 0 6px 0; }
.hero-sub { color:#94a3b8; margin:0; }
.result-card { border-radius:16px; padding:22px 26px; margin:12px 0;
    border:1px solid rgba(148,163,184,.25); background:#111a2e; }
.result-label { color:#94a3b8; font-size:.8rem; font-weight:700; letter-spacing:.06em; }
.result-big { font-size:2.6rem; font-weight:800; margin:2px 0; }
.bar-bg { background:#1e293b; border-radius:999px; height:14px; overflow:hidden; position:relative; }
.bar-fill { height:100%; border-radius:999px; }
.bar-mark { position:absolute; top:-3px; width:3px; height:20px; background:#fff; }
.stButton > button[kind="primary"] { width:100%;
    background:linear-gradient(135deg,#f59e0b,#ea580c); color:#090d16;
    font-weight:800; border:none; border-radius:12px; padding:.7rem 1rem; }
</style>
<div class="hero-box">
    <div class="hero-badge">AI & DS CAPSTONE PROJECT</div>
    <div class="hero-title">Digital Marketing Conversion Studio</div>
    <p class="hero-sub">Predict conversion likelihood, test what-if scenarios and score whole campaigns in bulk.</p>
</div>
""",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------ load model
ARTIFACTS_DIR = Path(__file__).resolve().parent / "capstone_artifacts"
MODEL_PATH = ARTIFACTS_DIR / "conversion_pipeline.joblib"
META_PATH = ARTIFACTS_DIR / "model_meta.json"

if not MODEL_PATH.exists() or not META_PATH.exists():
    st.error(
        f"Model files not found in {ARTIFACTS_DIR}.\n\n"
        "Run `python train_model.py <your_dataset.csv>` first."
    )
    st.stop()


@st.cache_resource
def load_artifacts():
    return joblib.load(MODEL_PATH), json.loads(META_PATH.read_text())


model, meta = load_artifacts()
FEATURES = meta["features"]
THRESHOLD = meta["threshold"]
STATS = meta["num_stats"]
CATS = meta["categories"]


def score(df: pd.DataFrame):
    """Return probability of conversion for every row of df."""
    return model.predict_proba(df[FEATURES])[:, 1]


def risk_tier(p):
    if p >= 0.80:
        return "High likelihood", "#22c55e"
    if p >= THRESHOLD:
        return "Moderate likelihood", "#f59e0b"
    return "Low likelihood", "#ef4444"


def num_input(label, key, step, integer=False):
    s = STATS[key]
    cast = int if integer else float
    return st.number_input(
        label, min_value=cast(s["min"]), max_value=cast(s["max"]),
        value=cast(round(s["median"], 3)), step=cast(step), key=key,
    )


# ------------------------------------------------------------------ tabs
tab_predict, tab_whatif, tab_batch, tab_model = st.tabs(
    ["🎯 Predict", "🔬 What-if Lab", "📂 Batch Scoring", "📊 Model Insights"]
)

# ----------------------------------------------------------- 1. predict
with tab_predict:
    st.subheader("1. Customer & Campaign")
    c1, c2, c3 = st.columns(3)
    with c1:
        age = num_input("Age", "Age", 1, integer=True)
        gender = st.selectbox("Gender", CATS["Gender"])
    with c2:
        income = num_input("Income", "Income", 1000, integer=True)
        channel = st.selectbox("CampaignChannel", CATS["CampaignChannel"])
    with c3:
        ctype = st.selectbox("CampaignType", CATS["CampaignType"])
        ad_spend = num_input("AdSpend", "AdSpend", 100.0)

    st.subheader("2. Engagement Metrics")
    n1, n2, n3, n4 = st.columns(4)
    with n1:
        ctr = num_input("ClickThroughRate", "ClickThroughRate", 0.01)
        visits = num_input("WebsiteVisits", "WebsiteVisits", 1, integer=True)
    with n2:
        pages = num_input("PagesPerVisit", "PagesPerVisit", 0.5)
        tos = num_input("TimeOnSite", "TimeOnSite", 0.5)
    with n3:
        shares = num_input("SocialShares", "SocialShares", 1, integer=True)
        opens = num_input("EmailOpens", "EmailOpens", 1, integer=True)
    with n4:
        clicks = num_input("EmailClicks", "EmailClicks", 1, integer=True)
        prev = num_input("PreviousPurchases", "PreviousPurchases", 1, integer=True)
        loyalty = num_input("LoyaltyPoints", "LoyaltyPoints", 50, integer=True)

    customer = {
        "Age": age, "Gender": gender, "Income": income,
        "CampaignChannel": channel, "CampaignType": ctype, "AdSpend": ad_spend,
        "ClickThroughRate": ctr, "WebsiteVisits": visits,
        "PagesPerVisit": pages, "TimeOnSite": tos, "SocialShares": shares,
        "EmailOpens": opens, "EmailClicks": clicks,
        "PreviousPurchases": prev, "LoyaltyPoints": loyalty,
    }
    st.session_state["customer"] = customer

    if st.button("Predict Conversion", type="primary"):
        p = float(score(pd.DataFrame([customer]))[0])
        label, color = risk_tier(p)
        decision = "Likely to Convert (1)" if p >= THRESHOLD else "Unlikely to Convert (0)"
        base = meta["base_rate"]
        st.markdown(
            f"""
<div class="result-card">
  <div class="result-label">CONVERSION PROBABILITY</div>
  <div class="result-big" style="color:{color}">{p:.1%}</div>
  <div style="margin-bottom:14px;color:#cbd5e1"><b>{decision}</b> · {label}</div>
  <div class="bar-bg">
    <div class="bar-fill" style="width:{p*100:.1f}%;background:{color}"></div>
    <div class="bar-mark" style="left:{THRESHOLD*100:.1f}%"></div>
  </div>
  <div style="color:#64748b;font-size:.75rem;margin-top:8px">
    White marker = decision threshold ({THRESHOLD:.0%}) · dataset average conversion = {base:.1%}
  </div>
</div>""",
            unsafe_allow_html=True,
        )
        delta = p - base
        st.caption(
            f"This customer is {abs(delta):.1%} points "
            f"{'above' if delta >= 0 else 'below'} the average conversion rate."
        )

# ----------------------------------------------------------- 2. what-if
with tab_whatif:
    st.subheader("How does one metric change the prediction?")
    st.write("Uses the customer entered in the **Predict** tab and sweeps one feature.")
    base_customer = st.session_state.get("customer")
    if base_customer is None:
        st.info("Open the Predict tab first.")
    else:
        feat = st.selectbox("Feature to vary", meta["numeric"],
                            index=meta["numeric"].index("WebsiteVisits"))
        s = STATS[feat]
        grid = pd.Series([s["min"] + (s["max"] - s["min"]) * i / 29 for i in range(30)])
        sweep = pd.DataFrame([base_customer] * len(grid))
        sweep[feat] = grid.values
        probs = score(sweep)
        chart = pd.DataFrame({feat: grid.round(2).values, "Conversion probability": probs})
        st.line_chart(chart, x=feat, y="Conversion probability")
        lo, hi = probs.min(), probs.max()
        st.caption(f"Varying {feat} across its range moves the probability from {lo:.1%} to {hi:.1%}.")

# ----------------------------------------------------------- 3. batch
with tab_batch:
    st.subheader("Score many customers at once")
    st.write("Upload a CSV with these columns: " + ", ".join(FEATURES))
    template = pd.DataFrame([base for base in [st.session_state.get("customer")] if base])
    if not template.empty:
        st.download_button("Download template (current customer)",
                           template.to_csv(index=False), "template.csv", "text/csv")
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        data = pd.read_csv(up)
        missing = [c for c in FEATURES if c not in data.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            data["ConversionProbability"] = score(data).round(4)
            data["Prediction"] = (data["ConversionProbability"] >= THRESHOLD).astype(int)
            m1, m2, m3 = st.columns(3)
            m1.metric("Customers scored", f"{len(data):,}")
            m2.metric("Predicted to convert", f"{data['Prediction'].mean():.1%}")
            m3.metric("Avg probability", f"{data['ConversionProbability'].mean():.1%}")
            st.dataframe(data.head(200), use_container_width=True)
            st.download_button("Download results", data.to_csv(index=False),
                               "predictions.csv", "text/csv")

# ----------------------------------------------------------- 4. insights
with tab_model:
    st.subheader("Model Insights")
    tm = meta["test_metrics"]
    st.write(
        f"**Selected model:** {meta['best_model']} · trained on {meta['n_rows']:,} customers · "
        f"decision threshold {THRESHOLD:.2f}"
    )
    k = st.columns(5)
    k[0].metric("ROC-AUC", f"{tm['roc_auc']:.3f}")
    k[1].metric("Accuracy", f"{tm['accuracy']:.1%}")
    k[2].metric("Precision", f"{tm['precision']:.1%}")
    k[3].metric("Recall", f"{tm['recall']:.1%}")
    k[4].metric("Non-converters caught", f"{tm['recall_non_converters']:.1%}")

    left, right = st.columns(2)
    with left:
        st.markdown("**Model comparison (5-fold CV, ROC-AUC)**")
        st.dataframe(pd.DataFrame(meta["cv_results"]), hide_index=True,
                     use_container_width=True)
        st.markdown("**Confusion matrix (test set)**")
        cm = tm["confusion_matrix"]
        st.dataframe(pd.DataFrame(cm, index=["Actual 0", "Actual 1"],
                                  columns=["Predicted 0", "Predicted 1"]),
                     use_container_width=True)
    with right:
        st.markdown("**What drives conversion (permutation importance)**")
        imp = pd.Series(meta["importances"]).sort_values()
        st.bar_chart(imp, horizontal=True)

    st.caption(
        "ConversionRate, CustomerID and constant columns are excluded to avoid "
        "target leakage and noise."
    )
