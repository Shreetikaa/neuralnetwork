"""
FraudLens: real-time card fraud monitoring (DCS 410 group project).

Start: double-click "Start Fraud Checker.command" (Mac) / ".bat" (Windows),
or run:  python -m streamlit run app/app.py
Needs only: pip install -r app/requirements.txt   (no TensorFlow)
"""
import json
import sys
import time
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fraud.data import V_COLS                      # noqa: E402
from fraud.features import build_features         # noqa: E402
from fraud.preprocessing import Preprocessor       # noqa: E402

# ---------------------------------------------------------------- branding
APP_NAME = "FraudLens"                     # change the name here
TAGLINE = "Real-time card fraud monitoring with a deep neural network"
TEAM = "Prasikshya Karki · Shreetika Sharma · Sanskriti Acharya · Sweta Sharma"
MODELS = ROOT / "models"

BG, PANEL, PANEL2, LINE = "#0B1220", "#111A2E", "#16223B", "#24314F"
TEXT, MUTED = "#E6ECF5", "#8C9BB5"
TEAL, CORAL, AMBER, GREEN = "#2DD4BF", "#FF6B6B", "#FBBF24", "#34D399"
LEVELS = {  # level -> (label, colour, action)
    "HIGH": ("FRAUD ALERT", CORAL, "Block the payment or verify with the cardholder"),
    "MEDIUM": ("REVIEW", AMBER, "Send to an analyst for manual review"),
    "LOW": ("CLEAR", GREEN, "Approve the payment"),
}

st.set_page_config(page_title=APP_NAME, page_icon="🔎", layout="wide", initial_sidebar_state="expanded")

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@500&display=swap');
html, body, [class*="css"], .stMarkdown, p, li, label, input {{ font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif; }}
.stApp {{ background: radial-gradient(1200px 600px at 85% -10%, #16304A 0%, {BG} 55%); color: {TEXT}; }}
h1, h2, h3, h4 {{ font-family: 'Space Grotesk', 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif !important; letter-spacing: -0.01em; color: {TEXT} !important; }}
[data-testid="stSidebar"] {{ background: {PANEL}; border-right: 1px solid {LINE}; }}
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.6rem; max-width: 1250px; }}
.brand {{ font-family: 'Space Grotesk', 'Inter', system-ui, -apple-system, sans-serif; font-size: 26px; font-weight: 700; color: {TEXT}; }}
.brand span {{ color: {TEAL}; }}
.sub {{ color: {MUTED}; font-size: 13px; }}
.hero {{ border: 1px solid {LINE}; border-radius: 20px; padding: 26px 30px; margin-bottom: 18px;
        background: linear-gradient(120deg, rgba(45,212,191,.12), rgba(255,107,107,.08) 70%, transparent); }}
.hero h1 {{ margin: 0; font-size: 34px; }}
.hero p {{ color: {MUTED}; margin: 6px 0 0; font-size: 15px; }}
.kpi {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 16px; padding: 16px 18px; height: 100%; }}
.kpi .v {{ font-family: 'Space Grotesk', 'Inter', system-ui, -apple-system, sans-serif; font-size: 30px; font-weight: 700; color: {TEXT}; }}
.kpi .l {{ font-size: 12.5px; color: {MUTED}; text-transform: uppercase; letter-spacing: .06em; }}

.kpi.sm .v {{ font-size: 22px; }}
.kpi .d {{ font-size: 13px; color: {MUTED}; margin-top: 4px; }}
.panel {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 18px; padding: 20px 22px; }}
.tag {{ display:inline-block; padding: 3px 10px; border-radius: 6px; font-family: 'JetBrains Mono', ui-monospace, Menlo, Consolas, monospace; font-size: 12px; font-weight: 500; }}
.feed-row {{ display:flex; justify-content:space-between; align-items:center; padding: 9px 12px; border-radius: 10px;
            border: 1px solid {LINE}; margin-bottom: 6px; background: {PANEL2}; font-size: 14px; }}
.feed-row.cur {{ border-color: {TEAL}; box-shadow: 0 0 0 1px {TEAL} inset; }}
.mono {{ font-family: 'JetBrains Mono', ui-monospace, Menlo, Consolas, monospace; }}
.factor {{ display:flex; gap:12px; padding: 10px 0; border-bottom: 1px dashed {LINE}; }}
.factor .ic {{ font-size: 18px; width: 26px; }}
.factor b {{ color: {TEXT}; }} .factor div {{ color: {MUTED}; font-size: 14px; }}
.layer {{ border: 1px solid {LINE}; border-radius: 12px; padding: 10px 14px; text-align:center; background:{PANEL2};
          font-size: 14px; margin: 0 auto 6px; }}
div.stButton > button {{ border-radius: 10px; border: 1px solid {LINE}; background: {PANEL2}; color: {TEXT}; }}
div.stButton > button:hover {{ border-color: {TEAL}; color: {TEAL}; }}
div.stButton > button[kind="primary"] {{ background: {TEAL}; color: #05201C; border: none; font-weight: 600; }}
[data-testid="stMetricValue"] {{ font-family: 'Space Grotesk', 'Inter', system-ui, -apple-system, sans-serif; }}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- data + model
@st.cache_resource(show_spinner="Loading model...")
def load_model():
    from fraud.numpy_mlp import NumpyMLP
    return (NumpyMLP(MODELS / "mlp_weights.npz"), Preprocessor.load(MODELS / "preprocessor.json"),
            json.loads((MODELS / "model_config.json").read_text()))


@st.cache_data(show_spinner="Scoring the transaction stream...")
def load_stream():
    s = pd.read_parquet(MODELS / "app_stream.parquet").sort_values("Time", kind="mergesort").reset_index(drop=True)
    s = build_features(s)
    model, pre, _ = load_model()
    s["risk"] = model.predict(pre.transform(s))
    return s


if not (MODELS / "mlp_weights.npz").exists():
    st.error("The trained model is missing from the models folder.")
    st.stop()

model, pre, cfg = load_model()
stream = load_stream()
THR = float(cfg["threshold"])
n_test = int(cfg.get("n_test", 42559))
test = stream.iloc[-n_test:]
test_idx = test.index.to_numpy()
fraud_idx, legit_idx = test_idx[test.Class.to_numpy() == 1], test_idx[test.Class.to_numpy() == 0]


def level_of(p):
    return "HIGH" if p >= THR else ("MEDIUM" if p >= THR / 2 else "LOW")


def clock(seconds):
    h = int(seconds // 3600); m = int(seconds % 3600 // 60); s = int(seconds % 60)
    return f"D{h // 24 + 1} {h % 24:02d}:{m:02d}:{s:02d}"


def tag(level):
    label, col, _ = LEVELS[level]
    return f"<span class='tag' style='background:{col}22;color:{col};border:1px solid {col}55'>{label}</span>"


def gauge(p, col):
    L = 251.33  # length of the semicircle path
    return f"""
<svg viewBox="0 0 200 120" width="100%" style="max-width:330px;display:block;margin:auto">
  <path d="M20 105 A80 80 0 0 1 180 105" fill="none" stroke="{LINE}" stroke-width="16" stroke-linecap="round"/>
  <path d="M20 105 A80 80 0 0 1 180 105" fill="none" stroke="{col}" stroke-width="16" stroke-linecap="round"
        stroke-dasharray="{max(p, 0.005) * L:.1f} {L}"/>
  <text x="100" y="92" text-anchor="middle" font-family="Space Grotesk, Inter, system-ui, -apple-system, sans-serif" font-size="34" font-weight="700" fill="{TEXT}">{p:.0%}</text>
  <text x="100" y="113" text-anchor="middle" font-family="Inter, system-ui, -apple-system, sans-serif" font-size="10" fill="{MUTED}">FRAUD RISK</text>
</svg>"""


def factors(r, amount):
    """Plain-language observations about the payment (from the data, not the network's internals)."""
    out, avg, hour, per_min = [], r.Avg_Amount_Last_1h, int(r.Hour), int(r.Txn_Count_Last_1min)
    if amount < 2:
        out.append(("💳", "Micro-payment", f"€{amount:,.2f}: stolen cards are often tested with tiny charges first."))
    elif avg and amount > 5 * avg:
        out.append(("📈", "Large spike", f"€{amount:,.2f} is {amount / avg:.0f}× the last hour's average (€{avg:,.2f})."))
    elif avg and amount < 0.1 * avg:
        out.append(("📉", "Unusually small", f"€{amount:,.2f} vs. a last-hour average of €{avg:,.2f}."))
    else:
        out.append(("〰️", "Typical amount", f"€{amount:,.2f}, close to the last-hour average of €{avg:,.2f}."))
    out.append(("🌙", "Night-time", f"{hour:02d}:00. Fraud is about 3× more common between 00:00 and 06:00.")
               if hour <= 5 else ("🕑", "Daytime", f"{hour:02d}:00, when most genuine shopping happens."))
    out.append(("🔇", "Quiet stream", f"{per_min} payments in the previous minute. Fraud rates were higher in quiet minutes.")
               if per_min <= 104 else ("📶", "Busy stream", f"{per_min} payments in the previous minute, typical of normal traffic."))
    out.append(("🔐", "Bank signals", "28 anonymised bank features (V1–V28) also feed the network."))
    return out


ALT_CFG = dict(background="transparent")


def styled(chart):
    return (chart.configure(**ALT_CFG).configure_view(strokeWidth=0)
            .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor=LINE, domainColor=LINE, tickColor=LINE)
            .configure_legend(labelColor=MUTED, titleColor=MUTED))


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    brand = "Fraud<span>Lens</span>" if APP_NAME == "FraudLens" else APP_NAME
    st.markdown(f"<div class='brand'>🔎 {brand}</div><div class='sub'>{TAGLINE}</div>", unsafe_allow_html=True)
    st.write("")
    page = st.radio("Navigate", ["Overview", "Live monitor", "Batch scan", "Model insights", "About"],
                    label_visibility="collapsed")
    st.write("")
    st.markdown(f"<div class='sub'>Model: <b style='color:{TEXT}'>MLP · focal loss</b><br>"
                f"Decision threshold: <b style='color:{TEXT}'>{THR:.3f}</b><br>"
                f"Test window: last 6 h · {n_test:,} payments</div>", unsafe_allow_html=True)
    st.write("")
    st.markdown(f"<div class='sub'>DCS 410 · Westcliff University<br>{TEAM}</div>", unsafe_allow_html=True)

m = cfg["test_metrics"]

# ================================================================= OVERVIEW
if page == "Overview":
    st.markdown(f"<div class='hero'><h1>Every payment, scored in under a millisecond</h1>"
                f"<p>{APP_NAME} replays the final 6 hours of the ULB card dataset, payments the network never saw "
                f"during training, and flags fraud as it happens.</p></div>", unsafe_allow_html=True)
    k = st.columns(4)
    tiles = [("Frauds caught", f"{m['tp']}/{m['tp'] + m['fn']}", f"recall {m['recall']:.1%}"),
             ("Alert precision", f"{m['precision']:.1%}", f"{m['tp']} of {m['tp'] + m['fp']} alerts were fraud"),
             ("False alarms", f"{m['fp']}", f"among {m['tn'] + m['fp']:,} genuine payments"),
             ("AUPRC", f"{m['auprc']:.3f}", "random guessing ≈ 0.001")]
    for col, (l, v, d) in zip(k, tiles):
        col.markdown(f"<div class='kpi'><div class='l'>{l}</div><div class='v'>{v}</div><div class='d'>{d}</div></div>",
                     unsafe_allow_html=True)
    st.write("")
    c1, c2 = st.columns([1.7, 1], gap="large")
    with c1:
        st.markdown("#### Test window, every 10 minutes")
        t = test.assign(minute=(test.Time // 600) * 600)
        agg = t.groupby("minute").agg(payments=("Class", "size"), flagged=("risk", lambda r: int((r >= THR).sum())),
                                      fraud=("Class", "sum")).reset_index()
        agg["time"] = [clock(x)[:-3] for x in agg.minute]
        base = alt.Chart(agg).encode(x=alt.X("minute:Q", title="time (10-minute bins)",
                                             axis=alt.Axis(labelExpr="format(floor(datum.value/3600)%24,'02') + ':' + format(floor(datum.value%3600/60),'02')")))
        bars = base.mark_bar(color=TEAL, opacity=.35).encode(y=alt.Y("payments:Q", title="payments per 10 min"),
                                                             tooltip=["time", "payments", "fraud", "flagged"])
        pts = base.mark_circle(color=CORAL, size=90).encode(y=alt.Y("fraud:Q", title="frauds (dots)"))
        st.altair_chart(styled(alt.layer(bars, pts).resolve_scale(y="independent").properties(height=280)),
                        width="stretch")
        st.caption("Bars: payment volume. Coral dots: real frauds in each 10-minute bin.")
    with c2:
        st.markdown("#### Decisions vs. truth")
        cm = pd.DataFrame({"truth": ["Fraud", "Fraud", "Genuine", "Genuine"],
                           "decision": ["Flagged", "Passed", "Flagged", "Passed"],
                           "n": [m["tp"], m["fn"], m["fp"], m["tn"]]})
        cm["label"] = cm.n.map(lambda x: f"{x:,}")
        heat = alt.Chart(cm).mark_rect(cornerRadius=8).encode(
            x=alt.X("decision:N", title=None, axis=alt.Axis(orient="top", labelAngle=0, labelFontSize=13)),
            y=alt.Y("truth:N", title=None, axis=alt.Axis(labelFontSize=13)),
            color=alt.Color("n:Q", scale=alt.Scale(type="log", range=[PANEL2, TEAL]), legend=None))
        txt = alt.Chart(cm).mark_text(font="Inter", fontSize=22, color=TEXT).encode(
            x="decision:N", y="truth:N", text="label:N")
        st.altair_chart(styled((heat + txt).properties(height=280)), width="stretch")
        st.caption(f"At threshold {THR:.3f}: {m['tp']} caught, {m['fn']} missed, {m['fp']} false alarm.")

# ================================================================= LIVE MONITOR
elif page == "Live monitor":
    st.markdown("## Live monitor")
    st.markdown(f"<span class='sub'>Step through the test window like a fraud analyst. "
                f"Each payment is scored the moment it arrives.</span>", unsafe_allow_html=True)
    if "pos" not in st.session_state:
        st.session_state.pos = int(fraud_idx[0])
    rng = np.random.default_rng()
    b = st.columns([1, 1, 1, 1])
    if b[0].button("⏭  Next payment", type="primary", width="stretch"):
        nxt = test_idx[test_idx > st.session_state.pos]
        st.session_state.pos = int(nxt[0]) if len(nxt) else int(test_idx[0])
    if b[1].button("🎯  Jump to next fraud", width="stretch"):
        nxt = fraud_idx[fraud_idx > st.session_state.pos]
        st.session_state.pos = int(nxt[0]) if len(nxt) else int(fraud_idx[0])
    if b[2].button("🧾  Random genuine", width="stretch"):
        st.session_state.pos = int(rng.choice(legit_idx))
    if b[3].button("🎲  Random any", width="stretch"):
        st.session_state.pos = int(rng.choice(test_idx))

    i = st.session_state.pos
    row = stream.loc[i]
    left, mid, right = st.columns([1.05, 1.1, 1.1], gap="medium")

    with left:
        st.markdown("#### Incoming feed")
        recent = stream.loc[max(test_idx[0], i - 7): i]
        html = ""
        for j, r in recent[::-1].iterrows():
            html += (f"<div class='feed-row {'cur' if j == i else ''}'><span class='mono' style='color:{MUTED}'>"
                     f"{clock(r.Time)[3:]}</span><span class='mono'>€{r.Amount:,.2f}</span>{tag(level_of(r.risk))}</div>")
        st.markdown(html, unsafe_allow_html=True)
        st.caption("Newest at the top; the highlighted row is the payment being inspected.")

    with mid:
        st.markdown("#### Inspection")
        amount = st.number_input("What-if amount (€)", min_value=0.0, value=float(row.Amount), step=10.0,
                                 key=f"amt_{i}", help="Re-score the same payment with a different amount.")
        hist = stream[(stream.Time >= row.Time - 3600) & (stream.index <= i)][["Time"] + V_COLS + ["Amount", "Class"]].copy()
        hist.loc[i, "Amount"] = amount
        f = build_features(hist).loc[[i]]
        t0 = time.perf_counter(); prob = float(model.predict(pre.transform(f))[0]); ms = (time.perf_counter() - t0) * 1000
        lvl = level_of(prob); label, col, action = LEVELS[lvl]
        st.markdown(f"<div class='panel' style='border-color:{col}66'>{gauge(prob, col)}"
                    f"<div style='text-align:center;margin-top:4px'>{tag(lvl)}</div>"
                    f"<div style='text-align:center;color:{MUTED};font-size:14px;margin-top:8px'>{action}</div>"
                    f"<div style='text-align:center;color:{MUTED};font-size:12px;margin-top:6px' class='mono'>"
                    f"scored in {ms:.2f} ms · threshold {THR:.3f}</div></div>", unsafe_allow_html=True)
        st.write("")
        if amount == row.Amount:
            truth = "fraud" if row.Class == 1 else "genuine"
            if (prob >= THR) == bool(row.Class):
                st.success(f"Ground truth: **{truth}**. The model's call is correct.")
            else:
                st.error(f"Ground truth: **{truth}**. The model's call is wrong "
                         f"({'missed fraud' if row.Class == 1 else 'false alarm'}).")
        else:
            st.info("What-if mode: the true label only applies to the original amount.")

    with right:
        st.markdown("#### Context signals")
        r = f.iloc[0]
        st.markdown("".join(f"<div class='factor'><span class='ic'>{ic}</span><span><b>{t}</b><div>{d}</div></span></div>"
                            for ic, t, d in factors(r, amount)), unsafe_allow_html=True)
        st.caption("Observations from the data that help a human reviewer; the network itself weighs all 41 inputs.")

    with st.expander("Velocity windows and the last 30 minutes"):
        vc = st.columns(3)
        for c, (lab, n, s) in zip(vc, [("1 minute", r.Txn_Count_Last_1min, r.Spend_Last_1min),
                                      ("10 minutes", r.Txn_Count_Last_10min, r.Spend_Last_10min),
                                      ("1 hour", r.Txn_Count_Last_1h, r.Spend_Last_1h)]):
            c.markdown(f"<div class='kpi'><div class='l'>last {lab}</div><div class='v'>{int(n):,}</div>"
                       f"<div class='d'>payments · €{s:,.0f} spent</div></div>", unsafe_allow_html=True)
        win = stream[(stream.Time > row.Time - 1800) & (stream.index <= i)]
        ch = pd.DataFrame({"minutes ago": (row.Time - win.Time) / 60, "amount": win.Amount, "risk": win.risk,
                           "fraud": np.where(win.Class == 1, "yes", "no")})
        st.altair_chart(styled(alt.Chart(ch).mark_circle(opacity=.85).encode(
            x=alt.X("minutes ago:Q", scale=alt.Scale(reverse=True)),
            y=alt.Y("amount:Q", title="amount (€, symlog)", scale=alt.Scale(type="symlog")),
            color=alt.Color("risk:Q", scale=alt.Scale(domain=[0, THR / 2, THR, 1], range=[GREEN, AMBER, CORAL, CORAL])),
            size=alt.condition(alt.datum.fraud == "yes", alt.value(160), alt.value(22)),
            tooltip=["amount", alt.Tooltip("risk:Q", format=".1%"), "fraud"]).properties(height=240)), width="stretch")

# ================================================================= BATCH SCAN
elif page == "Batch scan":
    st.markdown("## Batch scan")
    st.markdown("<span class='sub'>Score a whole file at once. Columns needed: Time, V1–V28, Amount (Class optional).</span>",
                unsafe_allow_html=True)
    c = st.columns([1, 2])
    if c[0].button("Scan the 42,559 test payments", type="primary", width="stretch"):
        st.session_state.batch = "sample"
    up = c[1].file_uploader("Upload CSV", type="csv", label_visibility="collapsed")
    if up is not None:
        st.session_state.batch = "upload"
    data = None
    if st.session_state.get("batch") == "upload" and up is not None:
        data = pd.read_csv(up)
    elif st.session_state.get("batch") == "sample":
        data = stream[["Time"] + V_COLS + ["Amount", "Class"]]
    if data is not None:
        miss = [x for x in ["Time"] + V_COLS + ["Amount"] if x not in data.columns]
        if miss:
            st.error(f"Missing columns: {', '.join(miss[:6])}{'…' if len(miss) > 6 else ''}")
        else:
            with st.spinner("Scanning..."):
                feats = build_features(data.sort_values("Time", kind="mergesort").reset_index(drop=True))
                if st.session_state.batch == "sample":
                    feats = feats.iloc[-n_test:]
                t0 = time.perf_counter(); p = model.predict(pre.transform(feats)); secs = time.perf_counter() - t0
            lv = np.array([level_of(x) for x in p])
            k = st.columns(4)
            for col, (l, v) in zip(k, [("Scanned", f"{len(p):,}"), ("Fraud alerts", f"{(lv == 'HIGH').sum():,}"),
                                       ("For review", f"{(lv == 'MEDIUM').sum():,}"), ("Model time", f"{secs:.2f} s")]):
                col.markdown(f"<div class='kpi'><div class='l'>{l}</div><div class='v'>{v}</div></div>",
                             unsafe_allow_html=True)
            st.write("")
            out = pd.DataFrame({"time": [clock(t) for t in feats.Time], "amount €": feats.Amount.round(2),
                                "risk %": (p * 100).round(1), "decision": [LEVELS[l][0] for l in lv]})
            if "Class" in feats and feats.Class.notna().all():
                y = feats.Class.astype(int).to_numpy(); fl = lv == "HIGH"
                out["actual"] = np.where(y == 1, "fraud", "genuine")
                st.success(f"Caught **{int((fl & (y == 1)).sum())} of {int(y.sum())}** frauds with "
                           f"**{int((fl & (y == 0)).sum())}** false alarm(s).")
            st.dataframe(out.sort_values("risk %", ascending=False).head(300), hide_index=True, width="stretch",
                         column_config={"risk %": st.column_config.ProgressColumn("risk %", format="%.1f%%",
                                                                                   min_value=0, max_value=100)})
            st.download_button("Download full results (CSV)", out.to_csv(index=False), "fraudlens_scan.csv", "text/csv")

# ================================================================= MODEL INSIGHTS
elif page == "Model insights":
    st.markdown("## Model insights")
    c1, c2 = st.columns([1, 1.6], gap="large")
    with c1:
        st.markdown("#### Network architecture")
        for txt, w, hl in [("Input · 41 features (30 base + 11 velocity)", 100, False),
                           ("Dense 128 · BatchNorm · ReLU · Dropout 0.2", 96, False),
                           ("Dense 64 · BatchNorm · ReLU · Dropout 0.2", 92, False),
                           ("Dense 32 · BatchNorm · ReLU · Dropout 0.3", 88, False),
                           ("Dense 1 · Sigmoid → fraud risk", 70, True)]:
            st.markdown(f"<div class='layer' style='width:{w}%;{'border-color:' + TEAL + ';color:' + TEAL if hl else ''}'>"
                        f"{txt}</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='sub' style='margin-top:10px'>{cfg['n_params']:,} parameters · Adam (lr 0.001) · "
                    f"focal loss (γ = 2, α = 0.75) · early stopping on validation AUPRC</div>", unsafe_allow_html=True)
    with c2:
        st.markdown("#### Threshold explorer")
        st.markdown("<span class='sub'>Move the decision threshold and watch the trade-off between catching fraud "
                    "and raising false alarms on the test window.</span>", unsafe_allow_html=True)
        thr = st.slider("Decision threshold", 0.05, 0.95, float(round(THR, 2)), 0.01)
        y = test.Class.to_numpy().astype(int); p = test.risk.to_numpy()
        tp = int(((p >= thr) & (y == 1)).sum()); fp = int(((p >= thr) & (y == 0)).sum()); fn = int(y.sum()) - tp
        prec = tp / (tp + fp) if tp + fp else 0.0; rec = tp / (tp + fn); f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
        k = st.columns(4)
        for col, (l, v) in zip(k, [("Caught", f"{tp}/{tp + fn}"), ("False alarms", f"{fp}"),
                                   ("Precision", f"{prec:.1%}"), ("F1", f"{f1:.3f}")]):
            col.markdown(f"<div class='kpi sm'><div class='l'>{l}</div><div class='v'>{v}</div></div>", unsafe_allow_html=True)
        grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
        rows = []
        for g in grid:
            t_ = int(((p >= g) & (y == 1)).sum()); f_ = int(((p >= g) & (y == 0)).sum())
            pr = t_ / (t_ + f_) if t_ + f_ else np.nan; rc = t_ / y.sum()
            rows += [{"threshold": g, "metric": "precision", "value": pr}, {"threshold": g, "metric": "recall", "value": rc}]
        lines = alt.Chart(pd.DataFrame(rows)).mark_line(strokeWidth=2.5).encode(
            x=alt.X("threshold:Q"), y=alt.Y("value:Q", scale=alt.Scale(domain=[0, 1]), title=None),
            color=alt.Color("metric:N", scale=alt.Scale(range=[TEAL, CORAL]), legend=alt.Legend(orient="bottom")))
        rule = alt.Chart(pd.DataFrame({"t": [thr]})).mark_rule(color=TEXT, strokeDash=[4, 4]).encode(x="t:Q")
        model_rule = alt.Chart(pd.DataFrame({"t": [THR]})).mark_rule(color=AMBER, opacity=.7).encode(x="t:Q")
        st.altair_chart(styled((lines + model_rule + rule).properties(height=280)), width="stretch")
        st.caption(f"Amber line: the model's threshold ({THR:.3f}, chosen on validation data). Dashed: your setting.")

# ================================================================= ABOUT
else:
    st.markdown("## About this project")
    st.markdown(f"""
<div class='panel'>
<b>{APP_NAME}</b> is the DCS 410 group project at Westcliff University: <i>Real-Time Credit Card Fraud Detection
using a Deep Feedforward Neural Network and Transaction Velocity Analysis</i>.<br><br>
<b>Team:</b> {TEAM}<br><br>
<b>Data:</b> ULB Credit Card Fraud dataset (Kaggle): 284,807 European card payments over 48 hours in September 2013,
492 frauds. The network learned from the first 36.9 hours; everything in this app comes from the final 6 hours.<br><br>
<b>How a payment is scored:</b> (1) hour of day and 11 velocity features from the payments just before it;
(2) log-scaling and standardisation with training statistics; (3) a 128-64-32 neural network outputs a fraud risk;
(4) risk ≥ {THR:.3f} raises a fraud alert, {THR / 2:.3f}–{THR:.3f} goes to review.<br><br>
<b>Honest limits:</b> the data has no card ID, so velocity is measured over the whole payment stream;
the test window holds only 52 frauds, so every percentage has wide uncertainty.
</div>""", unsafe_allow_html=True)
