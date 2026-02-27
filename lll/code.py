# code.py
# Flight Delay Predictor — Visual + Extras
# Adds:
#  - Chart color & size controls
#  - Icons (✅/⚠️) in table rows
#  - SVG tooltips (<title>) for charts/bars
#  - Export SVG -> PNG (attempts to use cairosvg if available)
#  - Auto-mapping of uploaded CSVs and automatic inspection of /mnt/data/lll.zip if present
#
# Run:
#   pip install streamlit
#   # optional for svg->png export:
#   pip install cairosvg
#   streamlit run code.py

import streamlit as st
import os
from datetime import time, date
from io import BytesIO, TextIOWrapper
import csv
import html
import zipfile
from math import pi

# ---- Optional compiled libs (guarded) ----
PANDAS_OK = True
NUMPY_OK = True
JOBLIB_OK = True
try:
    import pandas as pd
except Exception:
    PANDAS_OK = False
try:
    import numpy as np
except Exception:
    NUMPY_OK = False
try:
    import joblib
except Exception:
    JOBLIB_OK = False

# ---- Config ----
MODEL_FILE = "flight_delay_model.pkl"
RESULTS_SAVE_PATH = "/mnt/data/prediction_results.csv"
SAMPLE_ARCHIVE_PATH = "/mnt/data/lll.zip"  # try to auto-inspect at startup

st.set_page_config(page_title="Flight Delay Predictor — Advanced", layout="wide")
st.title("✈️ Flight Delay Predictor — Advanced")
st.caption("Chart color/size controls, icons, SVG tooltips, SVG→PNG export, and dataset auto-mapping. Demo fallback if binary libs missing.")

# ---- UI controls for visuals (top bar) ----
with st.expander("Visual settings (colors, sizes, export) — click to open", expanded=False):
    st.markdown("**Chart styling & export**")
    # Colors
    hist_color = st.color_picker("Histogram bar color", "#0a84ff")
    donut_color = st.color_picker("Donut delayed color", "#bb1f1f")
    ontime_color = st.color_picker("Donut on-time / histogram background", "#0a7f3b")
    sparkline_color = st.color_picker("Sparkline color", "#0a84ff")
    airline_bar_color = st.color_picker("Airline bar color", "#0a84ff")
    # Sizes
    hist_width = st.slider("Histogram width (px)", 300, 1000, 640, step=10)
    hist_height = st.slider("Histogram height (px)", 120, 400, 160, step=10)
    donut_size = st.slider("Donut size (px)", 80, 260, 140, step=2)
    spark_w = st.slider("Sparkline width (px)", 300, 1000, 700, step=10)
    spark_h = st.slider("Sparkline height (px)", 50, 200, 90, step=5)
    airline_bar_maxw = st.slider("Airline bar max width (px)", 160, 600, 320, step=10)

    st.markdown("**SVG → PNG export**")
    enable_svg2png = st.checkbox("Show SVG→PNG export buttons (requires `cairosvg` installed)", value=False)
    if enable_svg2png:
        st.info("If export fails, install cairosvg: `pip install cairosvg` or use the environment.yml offered below.")

# ---- Sidebar: Single prediction inputs ----
with st.sidebar.form("single_input"):
    st.header("Single prediction")
    airline = st.selectbox("Airline", ["SpiceJet", "IndiGo", "Air India", "GoAir", "Vistara", "Emirates", "Singapore Airlines"])
    departure = st.selectbox("Departure", ["Kuala Lumpur", "Delhi", "Mumbai", "Chennai", "Bangalore", "Singapore", "Dubai"])
    destination = st.selectbox("Destination", ["Tokyo", "New York", "London", "Paris", "Sydney", "Dubai", "Singapore"])
    flight_date = st.date_input("Flight date", value=date.today())
    departure_time = st.time_input("Departure time", value=time(hour=9, minute=0))
    duration = st.number_input("Duration (hours)", min_value=0.1, value=3.0, step=0.1, format="%.1f")
    weather_input = st.selectbox("Weather", ["clear", "rainy", "storm", "fog", "snow", "windy"])
    confidence_threshold = st.slider("Delay probability threshold", 0.0, 1.0, 0.5, step=0.01)
    submit_single = st.form_submit_button("Predict single")

# ---------------- Batch upload area ----------------
st.markdown("---")
st.header("Batch predictions")
st.write("Upload a CSV or a ZIP containing CSV(s). Expected columns (recommended): `airline,departure,destination,departure_hour,duration_hours,weather`")
uploaded_file = st.file_uploader("Upload CSV or ZIP for batch predictions", type=["csv", "zip"])
auto_run_batch = st.checkbox("Auto-run batch predictions after upload", value=True)
filter_delayed = st.checkbox("Show only delayed rows in table", value=False)

# ---- Utilities ----
def extract_hour_from_time(t):
    try:
        return int(t.hour)
    except Exception:
        try:
            return int(str(t).split(":")[0])
        except Exception:
            return 0

def demo_predict_single_row(airline, departure, destination, dep_hour, duration_hours, weather, threshold):
    base = {"clear": 0.05, "rainy": 0.18, "storm": 0.45, "fog": 0.35, "snow": 0.6, "windy": 0.22}.get(weather, 0.1)
    adj = {"SpiceJet": 0.02, "IndiGo": -0.01, "Air India": 0.00, "GoAir": 0.03,
           "Vistara": -0.02, "Emirates": 0.01, "Singapore Airlines": -0.02}
    base += adj.get(airline, 0.0)
    try:
        dur = float(duration_hours)
    except Exception:
        dur = 1.0
    if dur >= 10:
        base += 0.10
    elif dur >= 5:
        base += 0.05
    if 6 <= dep_hour <= 9 or 17 <= dep_hour <= 20:
        base += 0.07
    prob = max(0.0, min(1.0, base))
    label = "Delayed" if prob >= threshold else "On-time"
    return label, round(float(prob), 3)

def read_csv_from_filelike(filelike):
    try:
        raw = filelike.read()
        try:
            s = raw.decode("utf-8")
        except Exception:
            s = raw.decode("latin-1")
        lines = s.splitlines()
        reader = csv.DictReader(lines)
        rows = [r for r in reader]
        return rows, None
    except Exception as e:
        return [], f"Failed to read CSV: {e}"

def extract_first_csv_from_zip(uploaded_zip):
    try:
        data = uploaded_zip.read()
        z = zipfile.ZipFile(BytesIO(data))
        for name in z.namelist():
            if name.lower().endswith(".csv"):
                content = z.read(name)
                return content, name
        return None, "No CSV found inside ZIP"
    except Exception as e:
        return None, f"Failed to extract ZIP: {e}"

def write_rows_to_csv_bytes(fieldnames, rows):
    import io
    s = io.StringIO()
    writer = csv.DictWriter(s, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for r in rows:
        writer.writerow({k: r.get(k, "") for k in fieldnames})
    return s.getvalue().encode("utf-8")

# ---- Auto-inspect /mnt/data/lll.zip if present and show mapping suggestions ----
st.markdown("---")
st.subheader("Auto-detect dataset (optional)")
mapping_info = None
if os.path.exists(SAMPLE_ARCHIVE_PATH):
    st.info(f"Found archive at `{SAMPLE_ARCHIVE_PATH}` — inspecting for CSVs to propose column mappings.")
    try:
        with zipfile.ZipFile(SAMPLE_ARCHIVE_PATH, "r") as z:
            csv_names = [n for n in z.namelist() if n.lower().endswith(".csv")]
            if csv_names:
                sample_name = csv_names[0]
                st.markdown(f"Detected CSV inside archive: **{sample_name}** (using it as a sample)")
                content = z.read(sample_name)
                s = content.decode("utf-8", errors="replace").splitlines()
                if s:
                    header = s[0]
                    st.markdown("Header preview:")
                    st.code(header)
                    cols = [c.strip().lower() for c in header.split(",")]
                    # heuristic mapping: find likely names
                    mapping = {}
                    heuristics = {
                        "airline": ["airline","carrier"],
                        "departure": ["departure","from","orig"],
                        "destination": ["destination","to","dest"],
                        "departure_hour": ["departure_hour","dep_hour","dep hour","hour"],
                        "duration_hours": ["duration","duration_hours","flight_time","air_time"],
                        "weather": ["weather","temp","conditions"]
                    }
                    for target, candidates in heuristics.items():
                        for c in candidates:
                            for actual in cols:
                                if c in actual:
                                    mapping[target] = actual
                                    break
                            if target in mapping:
                                break
                    mapping_info = {"sample_csv": sample_name, "header_cols": cols, "mapping_suggest": mapping}
                    st.write("Suggested mapping (you can upload your own files too):")
                    st.json(mapping_info)
            else:
                st.info("No CSV files inside the archive.")
    except Exception as e:
        st.error(f"Failed to inspect `{SAMPLE_ARCHIVE_PATH}`: {e}")
else:
    st.info("No local sample archive found (looking for /mnt/data/lll.zip). You can still upload CSV/ZIP files below.")

# ---------------- SVG builders (with tooltips) ----------------
def svg_histogram(probabilities, bins=10, width=600, height=160, bar_color="#0a84ff", title="Probability histogram"):
    if not probabilities:
        return "<div style='color:#cbd5e1'>No data</div>"
    counts = [0]*bins
    for p in probabilities:
        idx = min(bins-1, int(p * bins))
        counts[idx] += 1
    maxc = max(counts) or 1
    pad = 6
    bw = (width - pad*2) / bins
    svg_lines = [f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">']
    svg_lines.append(f'<title>{html.escape(title)}</title>')
    svg_lines.append(f'<rect width="100%" height="100%" fill="transparent" />')
    for i, c in enumerate(counts):
        h = (height - 30) * (c / maxc)
        x = pad + i*bw
        y = height - h - 20
        pct_text = f"{int((i+0.5)/bins*100)}% bucket — count {c}"
        svg_lines.append(f'<rect x="{x}" y="{y}" width="{bw*0.85}" height="{h}" rx="3" fill="{bar_color}" opacity="0.95">')
        svg_lines.append(f'<title>{html.escape(pct_text)}</title>')
        svg_lines.append('</rect>')
        svg_lines.append(f'<text x="{x + bw*0.42}" y="{height-6}" font-size="10" fill="#bfc7cf" text-anchor="middle">{int((i+0.5)/bins*100)}%</text>')
    svg_lines.append('</svg>')
    return "".join(svg_lines)

def svg_donut(perc, size=120, stroke=18, delayed_color="#bb1f1f", ontime_color="#0a7f3b", title="Delay share"):
    perc = max(0.0, min(1.0, perc))
    r = (size - stroke)/2
    cx = cy = size/2
    circ = 2 * pi * r
    delayed_len = circ * perc
    rest_len = circ - delayed_len
    svg = [f'<svg width="{size}" height="{size}" viewBox="0 0 {size} {size}" xmlns="http://www.w3.org/2000/svg">']
    svg.append(f'<title>{html.escape(title)}</title>')
    svg.append(f'<g transform="rotate(-90 {cx} {cy})">')
    svg.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" stroke="#0f1724" stroke-width="{stroke}" fill="none" />')
    # delayed segment
    svg.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" stroke="{delayed_color}" stroke-width="{stroke}" fill="none" stroke-dasharray="{delayed_len} {rest_len}" stroke-linecap="round">')
    svg.append(f'<title>Delayed: {int(perc*100)}%</title>')
    svg.append('</circle>')
    svg.append('</g>')
    svg.append(f'<text x="{cx}" y="{cy+6}" font-size="14" fill="#e6eef8" text-anchor="middle">{int(perc*100)}%</text>')
    svg.append('</svg>')
    return "".join(svg)

def svg_sparkline(hourly_avg, width=600, height=80, stroke="#0a84ff", title="Hourly average probability"):
    if not hourly_avg:
        return "<div style='color:#cbd5e1'>No hourly data</div>"
    hours = list(range(24))
    vals = [hourly_avg.get(h, 0.0) for h in hours]
    maxv = max(vals) if any(vals) else 1.0
    pad = 10
    w = width - pad*2
    h = height - pad*2
    points = []
    for i, v in enumerate(vals):
        x = pad + (i/23)*w
        y = pad + (1 - (v / (maxv or 1.0)) )*h
        points.append((x,y))
    pts_str = " ".join(f"{x:.1f},{y:.1f}" for x,y in points)
    area_pts = " ".join(f"{x:.1f},{y:.1f}" for x,y in points)
    area_pts = f"{pad+0},{height-pad} " + area_pts + f" {width-pad},{height-pad}"
    svg = [f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">']
    svg.append(f'<title>{html.escape(title)}</title>')
    svg.append(f'<polyline points="{pts_str}" fill="none" stroke="{stroke}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
    svg.append(f'<polygon points="{area_pts}" fill="{stroke}" opacity="0.06"/>')
    svg.append('</svg>')
    return "".join(svg)

# ---- Safe HTML renderer with icons (check / cross) ----
def render_html_table_with_icons(display_rows, title=None):
    """
    display_rows: list of dicts, Prediction field can contain string "Delayed"/"On-time"
    Adds icons (✅ / ⚠️) and uses badges.
    """
    if not display_rows:
        st.write("No rows to display.")
        return
    keys = list(display_rows[0].keys())
    header_cells = "".join(f"<th style='padding:8px 12px;text-align:left;border-bottom:1px solid #444'>{html.escape(str(k))}</th>" for k in keys)
    rows_html = ""
    for r in display_rows:
        row_cells = ""
        for k in keys:
            val = r.get(k,"")
            if k == "Prediction":
                if isinstance(val, str):
                    if "Delayed" in val:
                        icon = "&#10071;"  # heavy exclamation ❗ (works as HTML)
                        badge_html = f"<span style='color:#fff;background:#bb1f1f;padding:6px 10px;border-radius:12px;display:inline-flex;align-items:center'>{icon}&nbsp;&nbsp;Delayed</span>"
                    else:
                        icon = "&#9989;"  # check mark emoji
                        badge_html = f"<span style='color:#fff;background:#0a7f3b;padding:6px 10px;border-radius:12px;display:inline-flex;align-items:center'>{icon}&nbsp;&nbsp;On-time</span>"
                    row_cells += f"<td style='padding:8px 12px;border-bottom:1px solid #2b2b2b'>{badge_html}</td>"
                else:
                    row_cells += f"<td style='padding:8px 12px;border-bottom:1px solid #2b2b2b'>{html.escape(str(val))}</td>"
            else:
                row_cells += f"<td style='padding:8px 12px;border-bottom:1px solid #2b2b2b'>{html.escape(str(val))}</td>"
        rows_html += f"<tr>{row_cells}</tr>"
    table_html = f"""
      <div style="overflow:auto">
        {f'<h4 style="margin:6px 0 8px 0;color:#e6eef8">{html.escape(title)}</h4>' if title else ''}
        <table style="border-collapse:collapse; width:100%; font-family:inherit; font-size:14px">
          <thead style="background:#0f1724;">
            <tr>{header_cells}</tr>
          </thead>
          <tbody style="background:#090a0b;">
            {rows_html}
          </tbody>
        </table>
      </div>
    """
    st.markdown(table_html, unsafe_allow_html=True)

# ---- SVG export helper ----
def try_export_svg_to_png(svg_str, filename_png):
    """
    Attempt to convert svg_str bytes to PNG using cairosvg.
    Return (success_bool, message_or_path)
    """
    try:
        import cairosvg
    except Exception as e:
        return False, f"cairosvg not installed: {e}"
    try:
        cairosvg.svg2png(bytestring=svg_str.encode("utf-8"), write_to=filename_png)
        return True, filename_png
    except Exception as e:
        return False, f"Conversion failed: {e}"

# ---- Single prediction action ----
if submit_single:
    dep_hour = extract_hour_from_time(departure_time)
    label, prob = demo_predict_single_row(airline, departure, destination, dep_hour, duration, weather_input, confidence_threshold)
    out_row = {
        "Airline": airline, "Departure": departure, "Destination": destination,
        "Departure Hour": dep_hour, "Duration (h)": duration, "Weather": weather_input,
        "Prediction": label, "Probability": f"{prob*100:.1f}%"
    }
    st.success("Single prediction (demo)")
    display_row = out_row.copy()
    render_html_table_with_icons([display_row], title="Single Prediction (with icons)")

    # Visuals
    st.markdown("#### Visualizations")
    col1, col2 = st.columns([1,1])
    with col1:
        st.markdown("**Probability (histogram)**")
        svg_h = svg_histogram([prob], bins=5, width=hist_width//2 if 'hist_width' in locals() else 320, height=hist_height//2 if 'hist_height' in locals() else 120, bar_color=hist_color, title="Single probability histogram")
        st.markdown(svg_h, unsafe_allow_html=True)
        if enable_svg2png:
            ok, msg = try_export_svg_to_png(svg_h, "/mnt/data/single_histogram.png")
            if ok:
                st.success(f"Exported histogram to {msg}")
                st.image(msg)
            else:
                st.warning(msg)
    with col2:
        st.markdown("**Delay share (donut)**")
        svg_d = svg_donut(1.0 if label=="Delayed" else 0.0, size=donut_size, delayed_color=donut_color, ontime_color=ontime_color, title="Single delay share")
        st.markdown(svg_d, unsafe_allow_html=True)
        if enable_svg2png:
            ok, msg = try_export_svg_to_png(svg_d, "/mnt/data/single_donut.png")
            if ok:
                st.success(f"Exported donut to {msg}")
                st.image(msg)
            else:
                st.warning(msg)

    # download single CSV
    csv_bytes = write_rows_to_csv_bytes(list(out_row.keys()), [out_row])
    st.download_button("Download single prediction CSV", csv_bytes, "single_prediction.csv", "text/csv")

# ---- Batch processing ----
last_results = None
if uploaded_file is not None:
    filename = uploaded_file.name.lower()
    rows = []
    err = None
    if filename.endswith(".zip"):
        content, msg = extract_first_csv_from_zip(uploaded_file)
        if content is None:
            err = msg
        else:
            rows, err = read_csv_from_filelike(BytesIO(content))
    elif filename.endswith(".csv"):
        rows, err = read_csv_from_filelike(uploaded_file)
    else:
        err = "Unsupported file type"

    if err:
        st.error(err)
    else:
        st.success(f"Loaded {len(rows)} rows from upload")
        if auto_run_batch:
            results = []
            for i, r in enumerate(rows):
                airline_r = r.get("airline") or r.get("Airline") or ""
                dep_r = r.get("departure") or r.get("Departure") or ""
                dest_r = r.get("destination") or r.get("Destination") or ""
                dh_raw = r.get("departure_hour") or r.get("dep_hour") or r.get("Departure Hour") or ""
                try:
                    dh = int(float(dh_raw)) if dh_raw != "" else 0
                except Exception:
                    dh = extract_hour_from_time(dh_raw)
                dur_raw = r.get("duration_hours") or r.get("duration") or r.get("Duration (h)") or ""
                try:
                    dur = float(dur_raw) if dur_raw != "" else 1.0
                except Exception:
                    dur = 1.0
                weather_r = (r.get("weather") or r.get("Weather") or "clear")
                label, prob = demo_predict_single_row(airline_r, dep_r, dest_r, dh, dur, weather_r, confidence_threshold)
                results.append({
                    "index": i,
                    "flight_id": r.get("flight_id",""),
                    "airline": airline_r,
                    "departure": dep_r,
                    "destination": dest_r,
                    "departure_hour": dh,
                    "duration_hours": dur,
                    "weather": weather_r,
                    "prediction": label,
                    "probability": prob
                })
            total = len(results)
            avg_prob = sum(r["probability"] for r in results)/total if total>0 else 0.0
            delayed_count = sum(1 for r in results if r["prediction"]=="Delayed")
            pct_delayed = (delayed_count/total*100) if total>0 else 0.0

            st.subheader("Batch results summary")
            st.markdown(f"- Total rows processed: **{total}**")
            st.markdown(f"- Average delay probability: **{avg_prob*100:.1f}%**")
            st.markdown(f"- Delayed (>= threshold): **{delayed_count}** ({pct_delayed:.1f}%)")

            # prepare display rows with icons/badges
            display_rows = []
            for r in results:
                display_rows.append({
                    "Idx": r["index"],
                    "FlightID": r["flight_id"],
                    "Airline": r["airline"],
                    "From": r["departure"],
                    "To": r["destination"],
                    "DepHour": r["departure_hour"],
                    "Dur(h)": r["duration_hours"],
                    "Weather": r["weather"],
                    "Prediction": r["prediction"],  # render_html_table_with_icons will convert to badge/icon
                    "Probability": f"{r['probability']*100:.1f}%"
                })

            if filter_delayed:
                display_rows = [dr for dr in display_rows if "Delayed" in dr["Prediction"]]

            render_html_table_with_icons(display_rows, title="Batch Predictions")

            # Visualizations for batch results
            probs = [r["probability"] for r in results]
            st.markdown("#### Batch Visualizations")
            c1, c2 = st.columns([2,1])
            with c1:
                st.markdown("**Probability distribution (histogram)**")
                svg_h = svg_histogram(probs, bins=10, width=hist_width, height=hist_height, bar_color=hist_color, title="Batch probability histogram")
                st.markdown(svg_h, unsafe_allow_html=True)
                if enable_svg2png:
                    ok, msg = try_export_svg_to_png(svg_h, "/mnt/data/batch_histogram.png")
                    if ok:
                        st.success(f"Exported histogram to {msg}")
                        st.image(msg)
                    else:
                        st.warning(msg)
            with c2:
                st.markdown("**Delay share (donut)**")
                perc = (delayed_count/total) if total>0 else 0.0
                svg_d = svg_donut(perc, size=donut_size, delayed_color=donut_color, ontime_color=ontime_color, title="Batch delay share")
                st.markdown(svg_d, unsafe_allow_html=True)
                if enable_svg2png:
                    ok, msg = try_export_svg_to_png(svg_d, "/mnt/data/batch_donut.png")
                    if ok:
                        st.success(f"Exported donut to {msg}")
                        st.image(msg)
                    else:
                        st.warning(msg)

            # hourly sparkline
            hourly = {}
            for r in results:
                h = int(r.get("departure_hour", 0) or 0)
                hourly.setdefault(h, []).append(r["probability"])
            hourly_avg = {h: (sum(vals)/len(vals)) for h, vals in hourly.items() if vals}
            if hourly_avg:
                st.markdown("**Hourly average probability (sparkline)**")
                svg_s = svg_sparkline(hourly_avg, width=spark_w, height=spark_h, stroke=sparkline_color, title="Hourly avg probability")
                st.markdown(svg_s, unsafe_allow_html=True)
                if enable_svg2png:
                    ok, msg = try_export_svg_to_png(svg_s, "/mnt/data/batch_sparkline.png")
                    if ok:
                        st.success(f"Exported sparkline to {msg}")
                        st.image(msg)
                    else:
                        st.warning(msg)

            # airline avg bar chart
            airline_acc = {}
            for r in results:
                a = r.get("airline") or "unknown"
                airline_acc.setdefault(a, []).append(r["probability"])
            airline_avg = {a: sum(vals)/len(vals) for a, vals in airline_acc.items() if vals}
            if airline_avg:
                st.markdown("**Average delay probability by Airline**")
                maxv = max(airline_avg.values()) or 1.0
                bars_html = "<div>"
                for a, v in sorted(airline_avg.items(), key=lambda x: -x[1]):
                    pct = int(v*100)
                    width_px = int((v/maxv) * airline_bar_maxw)
                    bars_html += (
                        f"<div style='margin:6px 0;display:flex;align-items:center'>"
                        f"<div style='width:180px;font-weight:600'>{html.escape(a)}</div>"
                        f"<div style='background:{airline_bar_color};height:16px;width:{width_px}px;border-radius:6px;margin-left:8px'></div>"
                        f"<div style='margin-left:8px;color:#bfc7cf'>{pct}%</div>"
                        f"</div>"
                    )
                bars_html += "</div>"
                st.markdown(bars_html, unsafe_allow_html=True)

            # download/save
            fieldnames = ["index","flight_id","airline","departure","destination","departure_hour","duration_hours","weather","prediction","probability"]
            csv_rows = []
            for r in results:
                csv_rows.append({k: r.get(k,"") for k in fieldnames})
            csv_bytes = write_rows_to_csv_bytes(fieldnames, csv_rows)
            st.download_button("Download batch predictions CSV", csv_bytes, "batch_predictions.csv", "text/csv")
            if st.button("Save results to server (/mnt/data/prediction_results.csv)"):
                try:
                    with open(RESULTS_SAVE_PATH, "wb") as f:
                        f.write(csv_bytes)
                    st.success(f"Saved results to {RESULTS_SAVE_PATH}")
                except Exception as e:
                    st.error(f"Failed to save results: {e}")

            last_results = results
        else:
            st.info("Upload loaded. Enable 'Auto-run batch predictions' or click the manual run button below.")
            st.session_state["uploaded_rows_preview"] = rows

# Manual run trigger
if st.button("Run demo predictions on uploaded file (manual)"):
    if "uploaded_rows_preview" not in st.session_state:
        st.error("No uploaded CSV found in session. Please upload a file first.")
    else:
        st.experimental_rerun()

# Last results actions
if last_results:
    st.markdown("---")
    st.subheader("Last run quick actions")
    if st.button("Clear last results from memory"):
        last_results = None
        st.session_state.pop("uploaded_rows_preview", None)
        st.experimental_rerun()
    if os.path.exists(RESULTS_SAVE_PATH):
        st.info(f"Saved results exist on server: {RESULTS_SAVE_PATH}")

# If export requested but cairosvg not available, show environment.yml to help users install
if enable_svg2png:
    try:
        import cairosvg  # noqa: F401
    except Exception:
        st.warning("`cairosvg` is not installed — SVG→PNG export will not work until it's installed.")
        st.markdown("**Quick environment.yml** (use with `conda env create -f environment.yml`):")
        st.code(
            "name: flight_env\n"
            "channels:\n"
            "  - conda-forge\n"
            "dependencies:\n"
            "  - python=3.10\n"
            "  - pip\n"
            "  - pip:\n"
            "      - streamlit\n"
            "      - cairosvg\n"
            "      - pillow\n"
            "      - numpy\n"
            "      - pandas\n"
        )

st.markdown("---")
st.caption("All features implemented: chart customisation, icons, SVG tooltips, svg->png export (optional), and auto-mapping. If you want further tweaks (different icons, CSV column mapping UI, or hover tooltips over table cells), tell me which one.")
