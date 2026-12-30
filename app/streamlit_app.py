
"""AquaSense - Deep Learning Water Quality Monitoring Dashboard."""

import json
import pickle
from html import escape

import altair as alt
import keras
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import average_precision_score

from aquasense.data.load_data import ROOT, load_config, load_raw
from aquasense.data.preprocess import (
    split_data,
    fill_short_gaps,
    make_windows,
)
from aquasense.models.evaluate import reconstruction_errors
from aquasense.monitoring.anomaly_detection import (
    load_threshold,
    evaluate_threshold,
)

SELECTED = ROOT / "models" / "selected"

st.set_page_config(
    page_title="AquaSense | Monitoring",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Styling (presentation only) ----------
NAVY, BLUE, TEAL, RED, MUTED = "#28547c", "#4f8ec9", "#62bdb6", "#d9534f", "#8a949b"

st.markdown("""
<style>
.block-container {max-width: 1250px; padding: 3rem 2rem 1rem;}
section[data-testid="stSidebar"] {background: #28547c;}
section[data-testid="stSidebar"][aria-expanded="true"],
section[data-testid="stSidebar"][data-collapsed="false"] {
  width: 190px !important; min-width: 190px; max-width: 190px;}
section[data-testid="stSidebar"] * {color: #fff;}
section[data-testid="stSidebar"] div[role="radiogroup"] {gap: 10px;}
section[data-testid="stSidebar"] div[role="radiogroup"] label {
  width: 100%; padding: 10px 14px; border-radius: 24px; border: 1px solid transparent;}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
  background: rgba(255,255,255,.16); border-color: rgba(255,255,255,.75);}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child,
section[data-testid="stSidebar"] label[data-baseweb="radio"] > div:first-child {display: none;}
.logo {font-size: 2rem; text-align: center; background: #fdfdf9; border-radius: 14px;
  width: 58px; margin: 0 auto 28px; padding: 6px 0;}
.head {display: flex; justify-content: space-between; align-items: center; gap: 16px;
  border-bottom: 1px solid #10232f; padding-bottom: 14px;}
.title {font-size: 1.9rem; font-weight: 700; line-height: 1.2;}
.mono {font-family: monospace; font-size: .85rem; color: #56656f;}
.pill {display: inline-block; background: #f1f1ec; border-radius: 20px; padding: 4px 14px;
  font-family: monospace; font-size: .8rem;}
.kpis {display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
  border-bottom: 1px solid #10232f; padding: 18px 0;}
.kpi {text-align: center; padding: 6px 10px; border-left: 1px solid #e6e6e0;}
.kpi:first-child {border-left: 0;}
.kpi .label {color: #8a949b; font-size: .85rem;}
.kpi .value {font-size: 2.3rem; font-weight: 600; margin: 4px 0;}
.card-title {font-weight: 600; margin-bottom: 12px;}
.ph-value {text-align: center; margin: 14px 0 34px;}
.ph-bar {height: 34px; position: relative; border: 1px solid #10232f;
  background: linear-gradient(90deg,#f6b3a0,#d5d58a,#8cc79a,#6f93b0,#7d6aa3);}
.ph-mark {position: absolute; top: -20px; transform: translateX(-50%); font-size: 1.3rem;}
.scale {display: flex; justify-content: space-between;}
.hours {display: flex; align-items: flex-end; justify-content: space-between; height: 170px;}
.hour {display: flex; flex-direction: column-reverse; align-items: center; gap: 3px;}
.hour span {font-size: .65rem; color: #8a949b;}
.hour i {width: 11px; height: 11px; display: block;}
.drop {display: flex; align-items: center; justify-content: center; gap: 22px; height: 170px;}
.legend b {font-size: 1.2rem;}
table.aq {width: 100%; border-collapse: collapse; background: #fff;
  box-shadow: 0 2px 10px rgba(16,35,47,.07);}
table.aq th, table.aq td {padding: 14px 20px; border: 0; border-bottom: 1px dotted #d5d5cf;
  text-align: left; font-family: monospace;}
table.aq th {color: #8a949b; font-size: .75rem; text-transform: uppercase;}
table.aq td:last-child, table.aq th:last-child {text-align: right;}
</style>
""", unsafe_allow_html=True)


ICONS = {"Overview": "💧", "Sensors": "📈", "Events": "🚨", "Method": "ℹ️"}


def html(markup):
    st.markdown(markup, unsafe_allow_html=True)


def thin(frame, how, buckets=2500):
    """Reduce points for display only; metrics always use every window."""
    step = max(1, int(np.ceil(len(frame) / buckets)))
    groups = frame.groupby(np.arange(len(frame)) // step)
    return groups.agg({"Time": "last", "Value": how}), step


def chart(line, points, y_title, threshold=None):
    x = alt.X("Time:T", title=None)
    y = alt.Y("Value:Q", title=y_title, scale=alt.Scale(zero=False))
    tooltip = [alt.Tooltip("Time:T", format="%d %b %H:%M"),
               alt.Tooltip("Value:Q", format=".3f")]
    layers = [
        alt.Chart(line).mark_line(color=BLUE, strokeWidth=1.2).encode(x=x, y=y, tooltip=tooltip),
        alt.Chart(points).mark_circle(color=RED, size=22, opacity=1).encode(x=x, y=y, tooltip=tooltip),
    ]
    if threshold is not None:
        layers.append(
            alt.Chart(pd.DataFrame({"Value": [threshold]}))
            .mark_rule(color="#e08a2e", strokeDash=[6, 4], strokeWidth=2)
            .encode(y="Value:Q")
        )
    st.altair_chart(alt.layer(*layers).properties(height=300), width="stretch")


def error_chart(times, scores, threshold):
    frame, step = thin(pd.DataFrame({"Time": times, "Value": scores}), "max")
    chart(frame, frame[frame["Value"] > threshold], "Reconstruction error", threshold)
    note = f" Each point is the maximum of {step} consecutive windows." if step > 1 else ""
    st.caption("Blue: error · Dashed orange: threshold · Red: flagged." + note)


def ph_card(value, time):
    if value is None:
        html('<div class="card-title">pH</div><div class="mono">No pH sensor configured.</div>')
        return
    kind = "Acidic" if value < 6.5 else "Alkaline" if value > 7.5 else "Near neutral"
    position = min(max(value / 14 * 100, 0), 100)
    html(
        '<div class="card-title">pH reading</div>'
        f'<div class="ph-value"><span class="pill">{value:.2f} &nbsp; {kind}</span><br>'
        f'<span class="mono">Last test window: {time:%d %b %Y %H:%M}</span></div>'
        f'<div class="ph-bar"><div class="ph-mark" style="left:{position:.1f}%">▼</div></div>'
        '<div class="scale mono"><span>0</span><span>7</span><span>14</span></div>'
    )


def hours_card(times, flagged):
    title, choice = st.columns([2, 1])
    with title:
        html('<div class="card-title">Flags by hour</div>')
    with choice:
        half = st.selectbox("Half of day", ["AM", "PM"], label_visibility="collapsed")
    counts = np.bincount(times[flagged].dt.hour, minlength=24)
    peak = max(counts.max(), 1)
    start = 0 if half == "AM" else 12
    colours = ["#b5cfe8", "#b5cfe8", "#4f8ec9", "#4f8ec9", "#336fa8", "#336fa8", "#17445f", "#17445f"]
    columns = ""
    for hour in range(start, start + 12):
        height = int(np.ceil(counts[hour] / peak * 8))
        squares = "".join(f'<i style="background:{colours[i]}"></i>' for i in range(height))
        columns += (f'<div class="hour" title="{counts[hour]} flagged windows">'
                    f'<span>{hour % 12 or 12}</span>{squares}</div>')
    html(f'<div class="hours">{columns}</div>')


def events_card(detected, total):
    html('<div class="card-title">Labelled events</div>')
    if not total:
        html('<div class="mono">No labelled events in the test period.</div>')
        return
    share = detected / total
    # The drop spans y = 4..136; the blue part fills the detected share.
    top = 136 - 132 * share
    html(
        '<div class="drop"><svg width="100" height="140" viewBox="0 0 100 140">'
        '<defs><clipPath id="d"><path d="M50 4C50 4 8 62 8 94a42 42 0 0 0 84 0C92 62 50 4 50 4Z"/>'
        '</clipPath></defs><g clip-path="url(#d)">'
        f'<rect width="100" height="140" fill="#dfe5e8"/>'
        f'<rect y="{top:.1f}" width="100" height="{140 - top:.1f}" fill="{BLUE}"/></g></svg>'
        f'<div class="legend"><b>{share:.0%}</b><br><span class="mono">Detected ({detected})</span>'
        f'<br><br><b>{1 - share:.0%}</b><br><span class="mono">Missed ({total - detected})</span></div></div>'
    )


def flagged_overview(times, scores, labels, flagged):
    table = pd.DataFrame({"Time": times[flagged], "Score": scores[flagged], "Label": labels[flagged]})
    title, choice = st.columns([3, 1])
    with title:
        html('<div class="card-title">Highest reconstruction errors</div>')
    if table.empty:
        st.info("No windows were flagged.")
        return
    month = table["Time"].dt.strftime("%B %Y")
    with choice:
        selected = st.selectbox("Month", list(month.unique()), label_visibility="collapsed")
    rows = "".join(
        f'<tr><td>{r.Time:%d %b, %H:%M}</td><td>{r.Score:.3f}</td>'
        f'<td>{"Event" if r.Label else "No event"}</td></tr>'
        for r in table[month == selected].nlargest(5, "Score").itertuples()
    )
    html('<table class="aq"><tr><th>Window end</th><th>Reconstruction error</th>'
         f'<th>Dataset label</th></tr>{rows}</table>')


@st.cache_resource
def load_assets():
    config = load_config(SELECTED / "config.yaml")

    metadata = json.loads(
        (SELECTED / "selected.json").read_text(encoding="utf-8")
    )
    threshold_config = json.loads(
        (SELECTED / "threshold.json").read_text(encoding="utf-8")
    )

    if threshold_config["model"] != metadata["run_name"]:
        raise ValueError("Threshold and selected model do not match.")

    threshold = load_threshold(SELECTED / "threshold.json")

    with open(SELECTED / "preprocessing.pkl", "rb") as f:
        preprocessing_info = pickle.load(f)

    model = keras.models.load_model(
        SELECTED / "model.keras",
        compile=False,
    )

    return config, metadata, threshold_config, threshold, preprocessing_info, model


@st.cache_data
def load_test_data():
    config, metadata, threshold_config, threshold, info, model = load_assets()

    raw = load_raw(config)
    parts = split_data(raw, config)

    test_part = fill_short_gaps(
        parts["test"],
        config["sensors"],
        config["preprocessing"]["max_fill_minutes"],
    )

    test = make_windows(
        test_part,
        config["sensors"],
        info["scaler"],
        config["preprocessing"]["window_size"],
    )

    if len(test["X"]) == 0:
        raise ValueError("No valid test windows were generated.")

    scores = reconstruction_errors(model, test["X"])

    return test, scores


def main():
    try:
        (
            config,
            metadata,
            threshold_config,
            threshold,
            preprocessing_info,
            model,
        ) = load_assets()

        test, scores = load_test_data()

    except Exception as error:
        st.error("Could not load the monitoring pipeline.")
        st.exception(error)
        st.stop()

    # Evaluate with the frozen threshold.
    metrics, events = evaluate_threshold(
        scores=scores,
        y=test["y"],
        clean=test["clean"],
        end=test["end"],
        threshold=threshold,
    )

    eligible = test["clean"] | test["y"]

    test_ap = average_precision_score(
        test["y"][eligible],
        scores[eligible],
    )

    flagged = scores > threshold
    n_flagged = int(flagged.sum())

    event_count = len(events)
    detected_events = (
        int(events["detected"].sum()) if event_count else 0
    )

    config_tz = config["data"].get("timezone", "Europe/Berlin")
    times = pd.Series(
        pd.to_datetime(test["end"], utc=True)
    ).dt.tz_convert(config_tz).dt.tz_localize(None)
    labels = np.asarray(test["y"])
    window = config["preprocessing"]["window_size"]
    original_values = preprocessing_info["scaler"].inverse_transform(test["X"][:, -1, :])

    with st.sidebar:
        html('<div class="logo">💧</div>')
        page = st.radio(
            "Navigation",
            ["Overview", "Sensors", "Events", "Method"],
            format_func=lambda name: f"{ICONS[name]}  {name}",
            label_visibility="collapsed",
        )

    html(
        '<div class="head"><div><div class="title">AquaSense</div>'
        f'<div class="mono">{escape(str(metadata["run_name"]))} · {window} min window · '
        f'{len(scores):,} test windows · {escape(config_tz)} time</div></div>'
        '<span class="pill">● Model loaded</span></div>'
    )

    if page == "Overview":
        kpis = [
            ("Average Precision", f"{test_ap:.3f}", "test set"),
            ("F1-score", f'{metrics["f1"]:.3f}',
             f'P {metrics["precision"]:.1%} · R {metrics["recall"]:.1%}'),
            ("Events detected", f"{detected_events}/{event_count}",
             f'false alarms {metrics["normal_false_positive_rate"]:.2%}'),
            ("Flagged windows", f"{n_flagged:,}",
             f'threshold {threshold:.3f} (p{threshold_config["percentile"]})'),
        ]
        html('<div class="kpis">' + "".join(
            f'<div class="kpi"><div class="label">{label}</div><div class="value">{value}</div>'
            f'<span class="pill">{detail}</span></div>'
            for label, value, detail in kpis
        ) + '</div>')

        left, middle, right = st.columns(3)
        with left.container(border=True, height=290):
            sensors = list(config["sensors"])
            ph = original_values[-1, sensors.index("pH")] if "pH" in sensors else None
            ph_card(ph, times.iloc[-1])
        with middle.container(border=True, height=290):
            hours_card(times, flagged)
        with right.container(border=True, height=290):
            events_card(detected_events, event_count)

        html('<div class="card-title">Anomaly detection timeline</div>')
        error_chart(times, scores, threshold)
        flagged_overview(times, scores, labels, flagged)

    elif page == "Sensors":
        st.markdown("#### Sensor explorer")
        sensor = st.selectbox("Select a sensor", config["sensors"])
        values = original_values[:, config["sensors"].index(sensor)]
        frame = pd.DataFrame({"Time": times, "Value": values})
        line, step = thin(frame, "median")
        points, _ = thin(frame.assign(Value=np.where(flagged, values, np.nan)), "median")
        chart(line, points.dropna(), sensor)
        note = f" Each point summarises {step} windows (median)." if step > 1 else ""
        st.caption(
            f"Original units. Red: flagged windows. Each value is the last minute "
            f"of a {window}-minute window." + note
        )

    elif page == "Events":
        st.markdown("#### Event-level detection")
        if not events.empty:
            st.dataframe(events, width="stretch", hide_index=True)
            missed = event_count - detected_events
            if missed:
                st.warning(f"{missed} labelled events were not detected at the selected threshold.")
        else:
            st.info("No labelled events in the test period.")
        st.markdown("#### Flagged windows")
        st.dataframe(
            pd.DataFrame({
                "Timestamp": times[flagged],
                "Reconstruction error": scores[flagged],
                "Dataset event label": labels[flagged],
            }),
            width="stretch",
            hide_index=True,
        )

    else:
        st.markdown("#### How AquaSense works")

        st.markdown("""
        1. **Input:** Historical measurements from eight water-quality sensors.
        2. **Preprocessing:** Missing-value handling, standardisation and
           15-minute sliding windows.
        3. **Deep learning:** A Denoising Autoencoder learns to reconstruct
           typical sensor patterns.
        4. **Anomaly scoring:** Mean squared reconstruction error measures
           how unusual each window is.
        5. **Decision:** A window is flagged when its score exceeds the
           threshold calibrated on clean validation data.
        """)

        st.markdown("#### Important limitations")

        st.info(
            "The GECCO 2018 EVENT annotations are used as reference labels. "
            "They do not establish that an event represents contamination "
            "or unsafe drinking water. AquaSense detects unusual sensor "
            "behaviour; it is not a potability classifier or a certified "
            "water-safety system."
        )

    st.divider()

    st.caption(
        "AquaSense · Academic Deep Learning Prototype · "
        "Evaluation performed on the historical test period"
    )


if __name__ == "__main__":
    main()
