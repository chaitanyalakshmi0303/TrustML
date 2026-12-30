"""Dashboard. Run: streamlit run app/dashboard.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from trustml import core
from trustml.csv_io import read_csv_bytes
from trustml.data import compare, match_features, profile, usable_rows
from app.theme import CSS, badge, card, chart, html, metrics

st.set_page_config(page_title="TrustML", page_icon="🛡️", layout="wide")
html(CSS)
PAGES = {"Dashboard": "◈", "Predict": "◎", "Reliability": "◔", "Monitoring": "∿", "About": "ⓘ"}
TARGET = 1 - core.ALPHA

@st.cache_resource
def artifacts():
    try:
        return core.load()
    except FileNotFoundError:
        return core.train()

@st.cache_data(show_spinner="Scoring rows…")
def score_rows(features):
    """Run the unchanged core.decide on every row."""
    out = []
    for row in features.to_dict("records"):
        r = core.decide(bundle, row)
        out.append({"prediction": r["prediction"], "probability_benign": r["probability_benign"],
                    "confidence": r["confidence"], "out_of_distribution": r["out_of_distribution"],
                    "decision": "Review" if r["abstain"] else "Accepted", "reasons": "; ".join(r["reasons"])})
    return pd.DataFrame(out)

def go_to(page):
    st.session_state["page"] = page

def coverage_warning():
    if m["conformal_coverage"] < TARGET:
        st.warning(f"Conformal coverage is {m['conformal_coverage']:.1%}, below the {TARGET:.0%} target.")
    if m["ood_flag_rate_test"] > 0.01:
        st.warning(f"{m['ood_flag_rate_test']:.1%} of normal test rows were flagged as unfamiliar "
                   "(the limit was set for about 1%).")

def dashboard():
    html(badge("● Model loaded", "good") + badge(m["model"].replace("_", " "), "info"))
    cal = m["calibrated"]
    metrics([("🎯", "Accuracy", f"{cal['accuracy']:.1%}", "Correct predictions on the test split"),
             ("📈", "ROC AUC", f"{cal['roc_auc']:.3f}", "How well the two classes are ranked"),
             ("⚖️", "Calibration error", f"{cal['ece']:.3f}", "ECE: lower is better"),
             ("🧩", "Conformal coverage", f"{m['conformal_coverage']:.1%}", f"Target is {TARGET:.0%}")])
    accuracy = m["selective_accuracy"]
    card("Reliability summary",
         f"On {m['rows']['test']} test rows the model answered {m['selective_coverage']:.1%} and sent the rest "
         f"to review. Accuracy on answered rows: {'n/a' if accuracy is None else f'{accuracy:.1%}'}.")
    coverage_warning()
    for col, (page, text) in zip(st.columns(3), [("Predict", "Check one sample and see whether to trust it."),
            ("Reliability", "Calibration, coverage and error analysis."), ("Monitoring", "Upload a batch and look for drift.")]):
        with col:
            card(f"{PAGES[page]} {page}", text)
            st.button(f"Open {page}", on_click=go_to, args=(page,))

def keep(key, default):
    """Widget values survive page changes."""
    st.session_state[key] = st.session_state.get(key, default)
    return key

def predict():
    left, right = st.columns([1, 2], gap="large")
    with left:
        st.subheader("Input")
        i = st.number_input("Test-set sample", 0, len(bundle["examples"]) - 1, key=keep("keep_i", 0))
        scale = st.slider("Stress test: multiply all features", 0.5, 2.5, step=0.1, key=keep("keep_scale", 1.0))
        row = bundle["examples"].iloc[int(i)] * scale
        with st.expander("Edit feature values"):
            values = {f: st.number_input(f, 0.0, format="%.4f", key=keep(f"keep_{f}-{i}-{scale}", float(row[f])))
                      for f in bundle["features"]}
    r = core.decide(bundle, values)
    with right:
        if r["abstain"]:
            card("⚠️ Uncertain: send to human review", ". ".join(r["reasons"]) + ".", "warn")
        else:
            card("✅ Passed all reliability checks", "Familiar input, one plausible class, enough confidence.", "ok")
        kind = "good" if r["prediction"] == "benign" else "bad"
        label = "Model output (not accepted)" if r["abstain"] else "Prediction"
        html(badge(f"{label}: {r['prediction']}", kind)
             + badge(f"Conformal set: {', '.join(r['prediction_set']) or 'empty'}", "info"))
        p = r["probability_benign"]
        st.progress(p, text=f"Benign {p:.1%} | Malignant {1 - p:.1%}")
        ratio = r["distance"] / r["distance_limit"]
        metrics([("🌀", "Entropy", f"{r['entropy']:.3f}", "Bits. 0 is certain, 1 is a coin flip"),
                 ("📏", "Distance / limit", f"{ratio:.2f}", "Above 1 means unfamiliar input")])
        chart(go.Figure(go.Indicator(mode="gauge+number", value=r["confidence"] * 100, number={"suffix": "%"},
              gauge={"axis": {"range": [50, 100]}, "bar": {"color": "#8b5cf6"},
                     "threshold": {"line": {"color": "#fbbf24", "width": 4}, "value": core.MIN_CONFIDENCE * 100}})),
              f"Confidence (marker: {core.MIN_CONFIDENCE:.0%} minimum)", 280)

def reliability():
    cal = m["calibrated"]
    metrics([("🎯", "Accuracy", f"{cal['accuracy']:.3f}", "Share correct"),
             ("📈", "ROC AUC", f"{cal['roc_auc']:.3f}", "Class ranking quality"),
             ("⚖️", "ECE", f"{cal['ece']:.3f}", "Confidence gap, lower is better"),
             ("🎲", "Brier", f"{cal['brier']:.3f}", "Probability error, lower is better"),
             ("🧩", "Coverage", f"{m['conformal_coverage']:.3f}", f"Target {TARGET:.2f}")])
    coverage_warning()
    a, b = st.columns(2)
    with a:
        fig = go.Figure(go.Scatter(x=m["reliability"]["predicted"], y=m["reliability"]["observed"],
                                   name="Model", line={"color": "#8b5cf6", "width": 3}))
        fig.add_scatter(x=[0, 1], y=[0, 1], name="Perfect", line={"dash": "dash", "color": "#60a5fa"})
        fig.update_layout(xaxis_title="Predicted probability of benign", yaxis_title="Observed share benign")
        chart(fig, "Reliability curve")
    with b:
        fig = go.Figure(go.Scatter(x=m["risk_coverage"]["coverage"], y=m["risk_coverage"]["error"],
                                   fill="tozeroy", line={"color": "#60a5fa"}))
        fig.update_layout(xaxis_title="Share of cases accepted, most confident first", yaxis_title="Error rate")
        chart(fig, "Error rate vs coverage")
    st.subheader("Calibration comparison")
    st.dataframe(pd.DataFrame({"Uncalibrated": m["raw"], "Deployed": cal}))
    st.caption(f"Calibration chosen on training data: {m.get('calibration', 'n/a')}. "
               "With 'none', both columns are the same.")
    st.subheader("Model comparison")
    st.dataframe(pd.DataFrame({"Cross-validated log loss (lower is better)": m["cv_log_loss"]}))

def store_upload():
    f = st.session_state["upload"]
    st.session_state["file"] = (f.name, f.getvalue()) if f else None

def general(batch, missing):
    st.info(f"This is not the model's schema ({len(missing)} of {len(bundle['features'])} features absent, "
            f"for example {', '.join(missing[:3])}), so no predictions are made. Data checks still work.")
    baseline = st.file_uploader("Optional: upload a baseline CSV with the same columns to measure drift",
                                type="csv", key="baseline")
    if baseline is None:
        return
    reference, _ = read_csv_bytes(baseline.getvalue())
    psi, skipped = compare(reference, batch)
    if skipped:
        st.warning(f"Not compared (under 50 values, type mismatch or too many categories): {', '.join(skipped)}")
    if psi.empty:
        st.error("No shared column could be compared.")
        return
    fig = go.Figure(go.Bar(x=psi.values, y=psi.index, orientation="h", marker_color="#8b5cf6"))
    fig.add_vline(x=0.25, line_dash="dash", line_color="#fbbf24")
    chart(fig, "Drift against your baseline (PSI)", max(330, 24 * len(psi)))

def monitoring():
    st.file_uploader("Drag and drop any CSV. Predictions need the model's 30 features; other data gets "
                     "quality and drift checks.", type="csv", key="upload", on_change=store_upload)
    stored = st.session_state.get("file")
    if stored:
        st.button("Clear file and use test set", on_click=lambda: st.session_state.pop("file"))
    try:
        batch, info = bundle["examples"], None
        if stored:
            batch, info = read_csv_bytes(stored[1])
            names = {",": "comma", ";": "semicolon", "\t": "tab", "|": "pipe"}
            st.info(f"Read as {info['encoding']}, {names.get(info['delimiter'], info['delimiter'])} delimited.")
            for note in info["notes"][:10]:
                st.warning(note)
        metrics([("🗂️", "Dataset", "Loaded" if stored else "Baseline", "Source shown below"),
                 ("↕️", "Rows", len(batch), "In this batch"), ("↔️", "Columns", batch.shape[1], "Including extras")])
        st.caption(f"Source: {stored[0] if stored else 'Built-in test set'}")
        with st.expander("Preview and column profile"):
            st.dataframe(batch.head(20))
            st.dataframe(profile(batch))
        rows, missing = match_features(batch, bundle["features"])
        if rows is None:
            general(batch, missing)
            return
        valid = usable_rows(rows)
        if (~valid).any():
            st.warning(f"{int((~valid).sum())} row(s) have missing, non-numeric, infinite or negative feature "
                       "values. They are excluded from drift and predictions, not filled in.")
        features = rows[valid].reset_index(drop=True)
        psi = pd.Series(core.drift(bundle["reference"], features)).sort_values()
    except ValueError as e:
        st.error(f"Could not process this file: {e}")
        return
    if len(features) > 5000:
        st.info("Predictions cover the first 5,000 usable rows. Drift uses all usable rows.")
        features = features.head(5000)
    try:
        results = score_rows(features)
    except ValueError as e:
        results = None
        st.error(f"Predictions could not be scored: {e}. Drift is still shown below.")
    else:
        st.success("Validation passed. Drift and predictions are ready.")
    drifted = int((psi > 0.25).sum())
    def drift_chart():
        fig = go.Figure(go.Bar(x=psi.values, y=psi.index, orientation="h", marker_color="#8b5cf6"))
        fig.add_vline(x=0.25, line_dash="dash", line_color="#fbbf24")
        chart(fig, "Feature drift (PSI)", 720)

    if results is None:
        metrics([("∿", "Drifted features", drifted, "PSI above 0.25")])
        drift_chart()
        return
    counts = results["prediction"].value_counts().reindex(core.CLASSES, fill_value=0)
    metrics([("🔴", "Malignant", counts["malignant"], "Model outputs, including reviews"),
             ("🟢", "Benign", counts["benign"], "Model outputs, including reviews"),
             ("⚠️", "Needs review", int((results["decision"] == "Review").sum()), "Failed a reliability check"),
             ("∿", "Drifted features", drifted, "PSI above 0.25")])
    a, b = st.columns(2)
    with a:
        chart(go.Figure(go.Bar(x=counts.index, y=counts.values, marker_color=["#f87171", "#34d399"])),
              "Predicted class distribution", 720)
    with b:
        drift_chart()
    table = pd.concat([results, features], axis=1)
    st.dataframe(table)
    st.download_button("Download results CSV", table.to_csv(index=False).encode("utf-8-sig"),
                       "trustml_results.csv", "text/csv")

def about():
    card("What TrustML does", "Predicts, then checks whether the prediction deserves trust: confidence, "
         "conformal prediction sets, out-of-distribution distance and drift monitoring.")
    card("Data and limits", "Wisconsin Diagnostic Breast Cancer, 569 rows. A research and portfolio demo, "
         "not for medical use.", "warn")

bundle, m = artifacts()
for k in list(st.session_state):
    if k.startswith("keep_"):
        st.session_state[k] = st.session_state[k]
with st.sidebar:
    html('<div class="brand"><span class="logo">🛡️</span><h2>TrustML</h2></div>')
    page = st.radio("Navigation", list(PAGES), format_func=lambda p: f"{PAGES[p]}  {p}",
                    key="page", label_visibility="collapsed")
    st.caption("Research demo. Not for medical use.")
if page == "Dashboard":
    st.title("TrustML")
    st.caption("Reliable Machine Learning Intelligence")
else:
    st.title(page)
{"Dashboard": dashboard, "Predict": predict, "Reliability": reliability,
 "Monitoring": monitoring, "About": about}[page]()
