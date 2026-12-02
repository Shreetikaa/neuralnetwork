"""
Fraud Checker: a friendly web app for the DCS 410 fraud detection project.

Start it by double-clicking "Start Fraud Checker.command" (Mac) or
"Start Fraud Checker.bat" (Windows), or run:  python -m streamlit run app/app.py
Needs only: pip install -r app/requirements.txt   (no TensorFlow)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fraud.data import V_COLS                      # noqa: E402
from fraud.features import build_features         # noqa: E402
from fraud.preprocessing import Preprocessor       # noqa: E402

MODELS = ROOT / "models"
st.set_page_config(page_title="Fraud Checker", page_icon="🛡️", layout="wide",
                   initial_sidebar_state="collapsed")

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.verdict {border-radius: 18px; padding: 26px 30px; margin-bottom: 8px;}
.verdict .big {font-size: 34px; font-weight: 800; line-height: 1.15;}
.verdict .sub {font-size: 17px; margin-top: 6px; opacity: .85;}
.meter {height: 16px; border-radius: 10px; background: #e9e6df; overflow: hidden; margin: 14px 0 6px;}
.meter > div {height: 100%; border-radius: 10px;}
.pill {display:inline-block; padding: 3px 12px; border-radius: 999px; font-size: 14px; font-weight: 600;}
.fact {background:#f6f5f1; border-radius:14px; padding:16px 18px; height:100%;}
.fact .n {font-size: 28px; font-weight: 800;}
.fact .l {font-size: 14px; opacity:.75;}
div.stButton > button {border-radius: 12px; padding: 0.7rem 0.8rem; font-size: 16px;}
</style>
""", unsafe_allow_html=True)

STYLE = {  # level -> (emoji, title, action, colour, background)
    "HIGH":   ("🚫", "Likely fraud", "Block this payment or ask the cardholder to confirm it.", "#B3261E", "#FCEBEA"),
    "MEDIUM": ("⚠️", "Needs a closer look", "Send this payment to a person for review.", "#9A5B00", "#FFF4DC"),
    "LOW":    ("✅", "Looks safe", "Approve the payment.", "#1E7B46", "#E8F5EC"),
}


# ------------------------------------------------------------------ loading
@st.cache_resource(show_spinner="Starting the fraud checker...")
def load_model():
    from fraud.numpy_mlp import NumpyMLP
    model = NumpyMLP(MODELS / "mlp_weights.npz")
    pre = Preprocessor.load(MODELS / "preprocessor.json")
    cfg = json.loads((MODELS / "model_config.json").read_text())
    return model, pre, cfg


@st.cache_data(show_spinner="Loading transactions...")
def load_stream():
    s = pd.read_parquet(MODELS / "app_stream.parquet").sort_values("Time", kind="mergesort").reset_index(drop=True)
    return build_features(s)


if not (MODELS / "mlp_weights.npz").exists():
    st.error("The trained model is missing from the **models** folder. Please re-copy the project folder.")
    st.stop()

model, pre, cfg = load_model()
stream = load_stream()
THR = float(cfg["threshold"])
n_test = int(cfg.get("n_test", 42559))
test_idx = stream.index[-n_test:].to_numpy()
labels = stream.loc[test_idx, "Class"].to_numpy()
fraud_idx, legit_idx = test_idx[labels == 1], test_idx[labels == 0]


def level_of(p):
    return "HIGH" if p >= THR else ("MEDIUM" if p >= THR / 2 else "LOW")


def friendly_time(seconds):
    h = int(seconds // 3600); m = int(seconds % 3600 // 60)
    return f"Day {h // 24 + 1}, {h % 24:02d}:{m:02d}"


def score_rows(df):
    t0 = time.perf_counter()
    p = model.predict(pre.transform(df))
    return p, (time.perf_counter() - t0) * 1000


def reasons(r, amount):
    """Plain-English observations about the transaction (what the data shows, not the model's internals)."""
    out = []
    avg = r.Avg_Amount_Last_1h
    if amount < 2:
        out.append(f"💳 **Very small amount (€{amount:,.2f}).** Fraudsters often test a stolen card with tiny payments first.")
    elif avg and amount > 5 * avg:
        out.append(f"💶 **Unusually large amount.** €{amount:,.2f} is {amount / avg:.0f}× the recent average of €{avg:,.2f}.")
    elif avg and amount < 0.1 * avg:
        out.append(f"💶 **Much smaller than usual.** €{amount:,.2f} vs a recent average of €{avg:,.2f}.")
    else:
        out.append(f"💶 **Normal-looking amount.** €{amount:,.2f} is close to the recent average of €{avg:,.2f}.")
    hour = int(r.Hour)
    if hour <= 5:
        out.append(f"🌙 **Night-time payment ({hour:02d}:00).** In this data, fraud is about 3× more common between midnight and 6 am.")
    else:
        out.append(f"☀️ **Daytime payment ({hour:02d}:00).** Most genuine shopping happens at this time.")
    per_min = int(r.Txn_Count_Last_1min)
    if per_min <= 104:
        out.append(f"🔇 **Quiet period** ({per_min} payments in the last minute). Fraud rates were higher in quiet periods.")
    else:
        out.append(f"🔊 **Busy period** ({per_min} payments in the last minute), which is typical of normal activity.")
    out.append("🔐 The AI also uses 28 confidential bank signals that cannot be shown in plain words.")
    return out


# ------------------------------------------------------------------ header
st.markdown("# 🛡️ Fraud Checker")
st.markdown("An AI that spots suspicious card payments in real time. "
            "Pick a payment below and see what the AI decides, and why.")

m = cfg["test_metrics"]
c1, c2, c3, c4 = st.columns(4)
for col, n, l in [(c1, f"{m['tp']} of {m['tp'] + m['fn']}", "frauds caught in payments it had never seen"),
                  (c2, f"{m['fp']}", f"false alarm among {m['tn'] + m['fp']:,} genuine payments"),
                  (c3, f"{m['precision']:.0%}", "of its fraud alerts were real fraud"),
                  (c4, "< 1 ms", "to check one payment")]:
    col.markdown(f"<div class='fact'><div class='n'>{n}</div><div class='l'>{l}</div></div>", unsafe_allow_html=True)
st.write("")

tab1, tab2, tab3 = st.tabs(["🔍  Check a payment", "📂  Check a file of payments", "❓  How does it work?"])

# ------------------------------------------------------------------ tab 1
with tab1:
    if "pos" not in st.session_state:
        st.session_state.pos = int(fraud_idx[0])
    rng = np.random.default_rng()
    b1, b2, b3, b4 = st.columns(4)
    if b1.button("🚨  Show a real fraud", width="stretch", type="primary"):
        st.session_state.pos = int(rng.choice(fraud_idx))
    if b2.button("🙂  Show a normal payment", width="stretch"):
        st.session_state.pos = int(rng.choice(legit_idx))
    if b3.button("🎲  Surprise me", width="stretch"):
        st.session_state.pos = int(rng.choice(test_idx))
    if b4.button("➡️  Next payment", width="stretch"):
        nxt = test_idx[test_idx > st.session_state.pos]
        st.session_state.pos = int(nxt[0]) if len(nxt) else int(test_idx[0])

    i = st.session_state.pos
    row = stream.loc[i]
    st.write("")
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        st.markdown("#### The payment")
        st.markdown(f"🕒 **When:** {friendly_time(row.Time)}  \n💶 **Original amount:** €{row.Amount:,.2f}")
        amount = st.number_input("✏️ Try a different amount (€)", min_value=0.0, value=float(row.Amount),
                                 step=10.0, key=f"amt_{i}",
                                 help="Change the amount and the AI re-checks the payment instantly.")
    hist = stream[(stream.Time >= row.Time - 3600) & (stream.index <= i)][["Time"] + V_COLS + ["Amount", "Class"]].copy()
    hist.loc[i, "Amount"] = amount
    f = build_features(hist).loc[[i]]
    p, ms = score_rows(f)
    prob = float(p[0]); lvl = level_of(prob)
    emoji, title, action, colour, bg = STYLE[lvl]
    with right:
        st.markdown(
            f"<div class='verdict' style='background:{bg};border:2px solid {colour}'>"
            f"<div class='big' style='color:{colour}'>{emoji} {title}</div>"
            f"<div class='meter'><div style='width:{max(prob, 0.02) * 100:.1f}%;background:{colour}'></div></div>"
            f"<div style='font-size:18px'><b>Fraud risk: {prob:.0%}</b></div>"
            f"<div class='sub'>{action}</div></div>", unsafe_allow_html=True)
        if amount == row.Amount:
            truth = "fraud" if row.Class == 1 else "genuine"
            right_call = (prob >= THR) == bool(row.Class)
            if right_call:
                st.success(f"✔️ **The AI got it right.** This payment really was {truth}.")
            else:
                st.error(f"✖️ **The AI got this one wrong.** This payment was actually {truth}. "
                         "No model is perfect: it misses about 3 in 10 frauds.")
        else:
            st.info("You changed the amount, so this is a what-if check. The real answer isn't known.")

    st.markdown("#### Why might this payment look the way it does?")
    for line in reasons(f.iloc[0], amount):
        st.markdown(line)

    with st.expander("🔧 Technical details (for the curious)"):
        r = f.iloc[0]
        st.markdown(f"Model: **{cfg['model_name']}** · fraud threshold **{THR:.3f}** · checked in {ms:.1f} ms")
        st.dataframe(pd.DataFrame({
            "Window": ["last 1 minute", "last 10 minutes", "last hour"],
            "Payments": [int(r.Txn_Count_Last_1min), int(r.Txn_Count_Last_10min), int(r.Txn_Count_Last_1h)],
            "Total spent (€)": [round(r.Spend_Last_1min, 2), round(r.Spend_Last_10min, 2), round(r.Spend_Last_1h, 2)]}),
            hide_index=True, width="stretch")
        win = stream[(stream.Time > row.Time - 1800) & (stream.index <= i)]
        wp, _ = score_rows(win)
        import altair as alt
        chart = pd.DataFrame({"minutes ago": (row.Time - win.Time) / 60, "amount (€)": win.Amount, "fraud risk": wp,
                              "really fraud": np.where(win.Class == 1, "yes", "no")})
        st.caption("Every payment in the last 30 minutes. Darker = higher fraud risk; big dots were real frauds.")
        st.altair_chart(alt.Chart(chart).mark_circle(opacity=0.8).encode(
            x=alt.X("minutes ago:Q", scale=alt.Scale(reverse=True)),
            y=alt.Y("amount (€):Q", scale=alt.Scale(type="symlog")),
            color=alt.Color("fraud risk:Q", scale=alt.Scale(scheme="orangered", domain=[0, 1])),
            size=alt.condition(alt.datum["really fraud"] == "yes", alt.value(150), alt.value(25)),
            tooltip=["amount (€)", alt.Tooltip("fraud risk:Q", format=".0%"), "really fraud"]).properties(height=240),
            width="stretch")

# ------------------------------------------------------------------ tab 2
with tab2:
    st.markdown("Check many payments at once. Use our sample file, or upload your own in the Kaggle "
                "`creditcard.csv` format.")
    cA, cB = st.columns([1, 2])
    use_sample = cA.button("▶️  Check the 42,559 test payments", type="primary", width="stretch")
    up = cB.file_uploader("…or upload a CSV file", type="csv", label_visibility="collapsed")
    if use_sample:
        st.session_state.batch = "sample"
    if up is not None:
        st.session_state.batch = "upload"
    data = None
    if st.session_state.get("batch") == "upload" and up is not None:
        data = pd.read_csv(up)
    elif st.session_state.get("batch") == "sample":
        data = stream[["Time"] + V_COLS + ["Amount", "Class"]]
    if data is not None:
        need = ["Time"] + V_COLS + ["Amount"]
        miss = [c for c in need if c not in data.columns]
        if miss:
            st.error("This file doesn't have the expected columns (Time, V1 … V28, Amount). "
                     f"Missing: {', '.join(miss[:6])}{'…' if len(miss) > 6 else ''}")
        else:
            with st.spinner("Checking payments..."):
                feats = build_features(data.sort_values("Time", kind="mergesort").reset_index(drop=True))
                if st.session_state.batch == "sample":
                    feats = feats.iloc[-n_test:]
                p, ms = score_rows(feats)
            lv = np.array([level_of(x) for x in p])
            out = pd.DataFrame({"When": [friendly_time(t) for t in feats.Time], "Amount (€)": feats.Amount.round(2),
                                "Fraud risk": (p * 100).round(1),
                                "Verdict": [f"{STYLE[l][0]} {STYLE[l][1]}" for l in lv]})
            if "Class" in feats and feats.Class.notna().all():
                out["Really fraud?"] = np.where(feats.Class == 1, "yes", "no")
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Payments checked", f"{len(out):,}")
            k2.metric("🚫 Likely fraud", f"{(lv == 'HIGH').sum():,}")
            k3.metric("⚠️ Needs a look", f"{(lv == 'MEDIUM').sum():,}")
            k4.metric("Time taken", f"{ms / 1000:.2f} s")
            if "Really fraud?" in out:
                y = feats.Class.astype(int).to_numpy(); flagged = lv == "HIGH"
                caught = int((flagged & (y == 1)).sum()); total = int(y.sum()); false = int((flagged & (y == 0)).sum())
                st.success(f"The AI caught **{caught} of {total}** real frauds, with **{false}** false alarm"
                           f"{'s' if false != 1 else ''}.")
            st.markdown("**Riskiest payments first**")
            st.dataframe(out.sort_values("Fraud risk", ascending=False).head(300), hide_index=True, width="stretch",
                         column_config={"Fraud risk": st.column_config.ProgressColumn(
                             "Fraud risk", format="%.0f%%", min_value=0, max_value=100)})
            st.download_button("⬇️  Download all results", out.to_csv(index=False), "fraud_check_results.csv",
                               "text/csv")

# ------------------------------------------------------------------ tab 3
with tab3:
    st.markdown(f"""
### In one sentence
The app looks at a card payment and its surroundings, and a neural network trained on real
past payments estimates how likely it is to be fraud.

### Step by step
1. **The payment arrives**: its amount, its time and 28 confidential signals from the bank.
2. **We look at what just happened**: how many payments went through in the last minute,
   10 minutes and hour, and whether this amount is unusual compared with them.
3. **The neural network scores it**: a fraud risk between 0% and 100%.
4. **A decision is made**:
   * **{STYLE['HIGH'][0]} Likely fraud** when the risk is {THR:.0%} or more
   * **{STYLE['MEDIUM'][0]} Needs a closer look** between {THR / 2:.0%} and {THR:.0%}
   * **{STYLE['LOW'][0]} Looks safe** below {THR / 2:.0%}

### Where the data comes from
284,807 real card payments made in Europe over two days in September 2013 (public ULB dataset on Kaggle),
492 of them fraud. The AI learned from the first 36 hours. Everything you can check in this app comes from the
**last 6 hours, which the AI never saw while learning**.

### Good to know
* It catches about **7 in 10** frauds and is almost never wrong when it raises an alarm.
* The decision line was chosen to balance missed frauds against false alarms.
  A bank could move it to catch more fraud, at the cost of more false alarms.

*DCS 410 project · Westcliff University · Prasikshya Karki, Shreetika Sharma, Sanskriti Acharya, Sweta Sharma*
""")
