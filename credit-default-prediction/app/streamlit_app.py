"""Streamlit frontend for the Credit Default Prediction System.

Run from the project root:  streamlit run app/streamlit_app.py

The app only collects input and displays results. Every prediction is made by
the FastAPI backend (POST /predict); no model is loaded here.
"""

import html

import streamlit as st

import api_client as api

st.set_page_config(page_title="Credit Default Prediction", page_icon="💳", layout="centered")

# --------------------------------------------------------------------------- #
# Styling
# --------------------------------------------------------------------------- #
st.markdown(
    """
<style>
html, body, [class*="css"], .stApp {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, "Helvetica Neue", Arial, sans-serif;
}
.block-container { max-width: 960px; padding-top: 2.2rem; padding-bottom: 3rem; }
header[data-testid="stHeader"] { background: transparent; }

/* Form wrapper: no frame, cards provide the structure */
[data-testid="stForm"] { border: none; padding: 0; background: transparent; }

/* Cards */
[data-testid="stVerticalBlockBorderWrapper"] {
  background: #FFFFFF; border: 1px solid #E3E8F2 !important; border-radius: 16px;
  box-shadow: 0 1px 2px rgba(20,30,60,.04), 0 6px 18px rgba(20,30,60,.05);
}
[data-testid="stForm"] [data-testid="stVerticalBlockBorderWrapper"] { padding: .4rem .5rem .2rem; }

.app-title { font-size: 2rem; font-weight: 700; letter-spacing: -.02em; color: #16203A; margin: 0; }
.app-sub { color: #5B667F; font-size: 1rem; margin: .35rem 0 0; line-height: 1.5; }
.pill { display: inline-block; padding: .3rem .75rem; border-radius: 999px; font-size: .8rem; font-weight: 600; white-space: nowrap; }
.pill.ok { background: #E6F6EC; color: #166B3F; }
.pill.warn { background: #FFF4DB; color: #8A5A00; }
.pill.bad { background: #FDECEA; color: #A12622; }
.sec-title { font-size: 1.05rem; font-weight: 650; color: #16203A; margin: .1rem 0 .1rem; }
.sec-sub { font-size: .87rem; color: #6A7590; margin-bottom: .6rem; line-height: 1.45; }
.legend { display: flex; flex-wrap: wrap; gap: .4rem; margin: .2rem 0 .9rem; }
.chip { background: #EEF2FF; color: #2F43A8; border-radius: 8px; padding: .22rem .6rem; font-size: .78rem; font-weight: 550; }

/* Primary button */
.stButton > button, [data-testid="stFormSubmitButton"] > button { border-radius: 10px; font-weight: 600; padding: .6rem 1rem; }

/* Result card */
.result { border-radius: 16px; padding: 1.4rem 1.5rem 1.2rem; border: 1px solid; }
.result.low  { background: #F1FAF5; border-color: #BFE3CD; }
.result.high { background: #FEF3F2; border-color: #F3C1BC; }
.result .top { display: flex; justify-content: space-between; align-items: flex-end; flex-wrap: wrap; gap: .6rem; }
.result .label { font-size: .78rem; text-transform: uppercase; letter-spacing: .08em; color: #5B667F; font-weight: 600; }
.result .pct { font-size: 3rem; font-weight: 750; line-height: 1.05; letter-spacing: -.03em; }
.result.low .pct { color: #166B3F; } .result.high .pct { color: #A12622; }
.badge { font-weight: 650; font-size: .95rem; padding: .4rem .9rem; border-radius: 999px; color: #fff; }
.result.low .badge { background: #1E8A52; } .result.high .badge { background: #C4332D; }

.gauge { margin: 1.2rem 0 .2rem; }
.gauge-track { position: relative; height: 14px; border-radius: 999px; background: #E3E8F2; overflow: visible; }
.gauge-fill { height: 100%; border-radius: 999px; }
.gauge-tick { position: absolute; top: -6px; width: 2px; height: 26px; background: #16203A; border-radius: 2px; }
.gauge-labels { position: relative; height: 1.6rem; margin-top: .55rem; font-size: .78rem; color: #6A7590; }
.gauge-labels .l { position: absolute; left: 0; } .gauge-labels .r { position: absolute; right: 0; }
.gauge-labels .t { position: absolute; transform: translateX(-50%); color: #16203A; font-weight: 600; white-space: nowrap; }

.note { font-size: .9rem; color: #3C4763; line-height: 1.6; }
.disclaimer { background: #F3F5FA; border: 1px solid #E3E8F2; border-radius: 12px; padding: .9rem 1.1rem;
  font-size: .85rem; color: #4A5570; line-height: 1.55; margin-top: 1rem; }
</style>
""",
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- #
# Form definition
# --------------------------------------------------------------------------- #
GENDER_LABELS = {1: "Male", 2: "Female"}
EDUCATION_LABELS = {1: "Graduate school", 2: "University", 3: "High school", 4: "Other", 0: "Unknown / not recorded"}
MARITAL_LABELS = {1: "Married", 2: "Single", 3: "Other"}
REPAY_LABELS = {
    -2: "-2 · No consumption",
    -1: "-1 · Paid duly",
    0: "0 · Revolving credit",
    **{n: f"{n} · {n} month{'s' if n > 1 else ''} delay" for n in range(1, 9)},
}

_default_bills = [18000, 17000, 16000, 15000, 14000, 13000]
_default_pays = [2000, 2000, 1500, 1500, 1500, 1000]
DEFAULTS: dict = {
    "credit_limit": 50000,
    "gender": 1,
    "education": 2,
    "marital_status": 2,
    "age": 35,
    **{f"repayment_status_{m}": 0 for m, _ in api.MONTHS},
    **{f"bill_amount_{m}": v for (m, _), v in zip(api.MONTHS, _default_bills)},
    **{f"payment_amount_{m}": v for (m, _), v in zip(api.MONTHS, _default_pays)},
}


def reset_form() -> None:
    """Callback: restore default inputs and clear any result or error."""
    for key, value in DEFAULTS.items():
        st.session_state[key] = value
    st.session_state["result"] = None
    st.session_state["error"] = None


for _key, _value in DEFAULTS.items():
    st.session_state.setdefault(_key, _value)
st.session_state.setdefault("result", None)
st.session_state.setdefault("error", None)


@st.cache_data(ttl=10, show_spinner=False)
def cached_health(base_url: str) -> api.HealthStatus:
    """Backend status, cached briefly so UI reruns stay fast."""
    return api.fetch_health(base_url)


def section(title: str, subtitle: str) -> None:
    st.markdown(f"<div class='sec-title'>{title}</div><div class='sec-sub'>{subtitle}</div>", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
status = cached_health(api.API_BASE_URL)
if status.reachable and status.model_loaded:
    pill = "<span class='pill ok'>● Backend connected · model ready</span>"
elif status.reachable:
    pill = "<span class='pill warn'>● Backend reachable · model not loaded</span>"
else:
    pill = "<span class='pill bad'>● Backend offline</span>"

left, right = st.columns([3, 1.4], vertical_alignment="center")
with left:
    st.markdown(
        "<div class='app-title'>Credit Default Prediction</div>"
        "<div class='app-sub'>Estimate the probability that a credit card customer will default on next "
        "month's payment, based on their profile, six months of repayment behaviour, bills and payments.</div>",
        unsafe_allow_html=True,
    )
with right:
    st.markdown(f"<div style='text-align:right'>{pill}</div>", unsafe_allow_html=True)
if not status.reachable:
    st.warning(
        f"The prediction backend at `{api.API_BASE_URL}` is not responding. "
        "Start it from the project root with `uvicorn api.main:app --reload`, then refresh this page."
    )
st.write("")

# --------------------------------------------------------------------------- #
# Form
# --------------------------------------------------------------------------- #
with st.form("customer_form"):
    with st.container(border=True):
        section("1 · Customer information", "Basic profile and approved credit limit.")
        c1, c2 = st.columns(2)
        c1.number_input("Credit limit", min_value=1, step=1000, key="credit_limit",
                        help="Total credit limit granted to the customer (including family credit).")
        c2.number_input("Age (years)", min_value=18, max_value=100, step=1, key="age")
        c3, c4, c5 = st.columns(3)
        c3.selectbox("Gender", list(GENDER_LABELS), format_func=GENDER_LABELS.get, key="gender")
        c4.selectbox("Education", list(EDUCATION_LABELS), format_func=EDUCATION_LABELS.get, key="education")
        c5.selectbox("Marital status", list(MARITAL_LABELS), format_func=MARITAL_LABELS.get, key="marital_status")

    with st.container(border=True):
        section("2 · Repayment history", "Repayment status for each of the last six months (September is the most recent).")
        st.markdown(
            "<div class='legend'>"
            "<span class='chip'>-2 · No consumption</span><span class='chip'>-1 · Paid duly</span>"
            "<span class='chip'>0 · Revolving credit</span><span class='chip'>1–8 · Payment delay in months</span>"
            "</div>",
            unsafe_allow_html=True,
        )
        for row in (api.MONTHS[:3], api.MONTHS[3:]):
            for col, (code, label) in zip(st.columns(3), row):
                col.selectbox(label, list(REPAY_LABELS), format_func=REPAY_LABELS.get, key=f"repayment_status_{code}")

    with st.container(border=True):
        section("3 · Bill amounts", "Amount of the monthly statement. Credits or overpayments can appear as negative values.")
        for row in (api.MONTHS[:3], api.MONTHS[3:]):
            for col, (code, label) in zip(st.columns(3), row):
                col.number_input(label, step=100, key=f"bill_amount_{code}")

    with st.container(border=True):
        section("4 · Payment amounts", "Amount the customer actually paid in each month.")
        for row in (api.MONTHS[:3], api.MONTHS[3:]):
            for col, (code, label) in zip(st.columns(3), row):
                col.number_input(label, min_value=0, step=100, key=f"payment_amount_{code}")

    b1, b2 = st.columns([3, 1])
    submitted = b1.form_submit_button("Predict Default Risk", type="primary", use_container_width=True)
    b2.form_submit_button("Reset form", on_click=reset_form, use_container_width=True)

# --------------------------------------------------------------------------- #
# Prediction
# --------------------------------------------------------------------------- #
if submitted:
    payload = api.build_payload({name: st.session_state[name] for name in api.FEATURE_NAMES})
    problems = api.validate_payload(payload)
    if problems:
        st.session_state.result = None
        st.session_state.error = "Please fix the following: " + " ".join(problems)
    else:
        with st.spinner("Scoring customer…"):
            try:
                st.session_state.result = api.predict(payload)
                st.session_state.error = None
            except api.ApiError as exc:
                st.session_state.result = None
                st.session_state.error = str(exc)
                cached_health.clear()


def render_result(res: api.PredictionResult) -> None:
    """Show the probability, outcome, gauge and a plain-language explanation."""
    pct, thr = res.default_probability * 100, res.threshold * 100
    high = res.prediction == 1
    color = "#C4332D" if high else "#1E8A52"
    gauge = (
        "<div class='gauge'><div class='gauge-track'>"
        f"<div class='gauge-fill' style='width:{min(pct, 100):.2f}%;background:{color}'></div>"
        f"<div class='gauge-tick' style='left:{thr:.2f}%'></div></div>"
        "<div class='gauge-labels'><span class='l'>0%</span>"
        f"<span class='t' style='left:{thr:.2f}%'>Threshold {thr:.0f}%</span><span class='r'>100%</span></div></div>"
    )
    st.markdown(
        f"<div class='result {'high' if high else 'low'}'>"
        "<div class='top'><div><div class='label'>Estimated default probability</div>"
        f"<div class='pct'>{pct:.1f}%</div></div>"
        f"<div class='badge'>{html.escape(res.result)}</div></div>{gauge}</div>",
        unsafe_allow_html=True,
    )

    relation = "at or above" if high else "below"
    outcome = "likely to default" if high else "unlikely to default"
    msg = (
        f"The model estimates a **{pct:.1f}%** probability of default. That is {relation} the "
        f"**{thr:.0f}%** decision threshold, so this customer is classified as **{outcome}**."
    )
    st.markdown(f"<div class='note' style='margin-top:1rem'>{msg}</div>", unsafe_allow_html=True)
    if abs(pct - thr) <= 5:
        st.info("This estimate is close to the threshold, so the classification is borderline and could flip with small changes in the inputs.")
    st.caption(
        "A probability is not a certainty: it is a statistical estimate from historical patterns, and the "
        "classification depends on a chosen threshold. It does not mean this customer will or will not default."
    )
    with st.expander("Raw model output"):
        st.json({"default_probability": res.default_probability, "prediction": res.prediction,
                 "result": res.result, "threshold": res.threshold})


if st.session_state.error:
    st.error(st.session_state.error)
if st.session_state.result is not None:
    st.write("")
    render_result(st.session_state.result)

# --------------------------------------------------------------------------- #
# Methodology and disclaimer
# --------------------------------------------------------------------------- #
st.write("")
with st.expander("Methodology"):
    st.markdown(
        """
- **Model:** a tuned XGBoost classifier inside a scikit-learn pipeline; preprocessing is part of the saved pipeline.
- **Inputs:** 23 customer features — profile (credit limit, gender, education, marital status, age) plus six months each of repayment status, bill amount and payment amount.
- **Output:** the probability of default next month. A customer is classified as *likely to default* when that probability is **at or above 55%**.
- **Architecture:** this app only collects inputs. It sends them to a FastAPI backend (`POST /predict`), which runs the model and returns the result.
- **Evaluation:** performance metrics and experiments are documented in the project notebooks and README.
        """
    )
st.markdown(
    "<div class='disclaimer'><b>Educational use only.</b> This is a portfolio project that demonstrates an "
    "end-to-end machine learning workflow. It is not a real credit approval system and must not be used to "
    "make lending, hiring, insurance or other decisions about real people.</div>",
    unsafe_allow_html=True,
)