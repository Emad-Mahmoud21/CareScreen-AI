import hashlib
import hmac
import json
import os
import re
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import efficientnet_b0

APP_NAME = "CareScreen AI"
DISCLAIMER = ("Decision-support tool only, not a certified diagnostic device. "
              "Final decisions rest with the treating clinician or radiologist.")

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = Path(os.environ.get("MODELS_DIR", BASE_DIR))
VITALS_PATH = MODELS_DIR / "vital_signs_model.pkl"
BREAST_PATH = MODELS_DIR / "breast_cancer_model.pt"
DB_PATH = Path(os.environ.get("APP_DB", BASE_DIR / "hospital.db"))

# Tab 1: feature -> (label, unit, input step)
VITALS = {
    "HR": ("Heart rate", "bpm", 1.0),
    "RESP": ("Respiratory rate", "breaths/min", 1.0),
    "SpO2": ("Oxygen saturation (SpO2)", "%", 1.0),
    "TEMP": ("Temperature (sensor reading)", "°C", 0.1),
}
# NEWS2 zero-score bands, except TEMP: this dataset's sensor reads about 21-33 on normal patients
NORMAL_BANDS = {"HR": (51, 90), "RESP": (12, 20), "SpO2": (96, 100), "TEMP": (21, 33)}
EXAMPLES = {
    "Typical vitals": {"HR": 78, "RESP": 16, "SpO2": 98, "TEMP": 31.0},
    "Abnormal vitals": {"HR": 118, "RESP": 26, "SpO2": 90, "TEMP": 38.9},
}

# Tab 2
MAX_UPLOAD_MB = 20
IMAGE_TYPES = ["png", "jpg", "jpeg"]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

st.set_page_config(page_title=APP_NAME, page_icon="🩺", layout="wide")

CSS = """
<style>
.block-container {padding-top: 2.2rem; max-width: 1350px;}
button[kind="primary"], button[kind="primaryFormSubmit"] {background: #0E7C7B; border-color: #0E7C7B;}
button[kind="primary"]:hover, button[kind="primaryFormSubmit"]:hover {background: #0B6463; border-color: #0B6463;}
.brand {font-size: 1.55rem; font-weight: 700; color: #0E7C7B;}
.brand-sub {color: #5B6B75; font-size: .95rem;}
.hero {background: linear-gradient(120deg, #0E7C7B 0%, #13607A 100%); color: white; border-radius: 16px;
       padding: 1.2rem 1.6rem; margin-bottom: 1rem;}
.hero h2 {color: white; margin: 0; font-size: 1.5rem;}
.hero p {margin: .25rem 0 0 0; opacity: .9;}
.result-card {border-radius: 14px; padding: 1rem 1.3rem; border-left: 7px solid; margin-bottom: .6rem;}
.result-card.danger {background: #FDECEC; border-color: #C62828;}
.result-card.safe {background: #E7F6EE; border-color: #2E7D4F;}
.result-kicker {font-size: .78rem; text-transform: uppercase; letter-spacing: .06em; color: #5B6B75;}
.result-label {font-size: 1.7rem; font-weight: 700; color: #132A36;}
.result-action {font-size: .98rem; color: #33434C;}
.disclaimer {font-size: .8rem; color: #6B7B85; border-top: 1px solid #DDE6EA; padding-top: .6rem; margin-top: 1rem;}
</style>
"""


# =====================================================================
# Database: users (hashed passwords) and prediction log
# =====================================================================

@contextmanager
def connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with connect() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS users (username TEXT PRIMARY KEY, full_name TEXT NOT NULL, role TEXT NOT NULL,
                                              salt TEXT NOT NULL, password_hash TEXT NOT NULL, created_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS predictions (id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT NOT NULL,
                                                    tab TEXT NOT NULL, inputs TEXT NOT NULL, result TEXT NOT NULL,
                                                    probability REAL NOT NULL, created_at TEXT NOT NULL);
        """)


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def hash_password(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 200_000).hex()


def count_users():
    with connect() as conn:
        return conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]


def user_exists(username):
    with connect() as conn:
        return conn.execute("SELECT 1 FROM users WHERE username = ?", (username,)).fetchone() is not None


def create_user(username, full_name, password, role):
    salt = os.urandom(16).hex()
    with connect() as conn:
        conn.execute("INSERT INTO users VALUES (?, ?, ?, ?, ?, ?)",
                     (username, full_name, role, salt, hash_password(password, salt), now()))


def authenticate(username, password):
    with connect() as conn:
        row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
    if row and hmac.compare_digest(row["password_hash"], hash_password(password, row["salt"])):
        return {"username": row["username"], "full_name": row["full_name"], "role": row["role"]}
    return None


def list_users():
    with connect() as conn:
        return pd.read_sql("SELECT username, full_name, role, created_at FROM users ORDER BY created_at", conn)


def delete_user(username):
    with connect() as conn:
        conn.execute("DELETE FROM users WHERE username = ?", (username,))


def log_prediction(username, tab, inputs, result, probability):
    with connect() as conn:
        conn.execute("INSERT INTO predictions (username, tab, inputs, result, probability, created_at) "
                     "VALUES (?, ?, ?, ?, ?, ?)", (username, tab, json.dumps(inputs), result, float(probability), now()))


def get_predictions(username=None):
    query, params = "SELECT created_at, username, tab, result, probability, inputs FROM predictions", ()
    if username:
        query, params = query + " WHERE username = ?", (username,)
    with connect() as conn:
        return pd.read_sql(query + " ORDER BY id DESC", conn, params=params)


def valid_username(username):
    return re.fullmatch(r"[a-z0-9._]{3,30}", username) is not None


# =====================================================================
# Models (loaded once and cached)
# =====================================================================

@st.cache_resource(show_spinner="Loading the vital-signs model...")
def load_vitals_model():
    bundle = joblib.load(VITALS_PATH)
    model, features = bundle["model"], bundle["features"]

    def predict_high_risk(X):
        return model.predict_proba(pd.DataFrame(X, columns=features))[:, 1]

    bundle["predict"] = predict_high_risk
    bundle["explainer"] = shap.Explainer(predict_high_risk, bundle["background"])
    assess_vitals(bundle, bundle["background"].iloc[0].to_dict())  # warm-up, so the first real prediction is fast
    return bundle


@st.cache_resource(show_spinner="Loading the breast cancer model...")
def load_breast_model():
    checkpoint = torch.load(BREAST_PATH, map_location="cpu")
    outputs = checkpoint["state_dict"]["classifier.1.weight"].shape[0]
    model = efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, outputs)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    screening = checkpoint.get("screening_threshold")
    return (model, int(checkpoint["img_size"]), float(checkpoint["threshold"]),
            checkpoint.get("density_classes", ["A", "B", "C", "D"]),
            None if screening is None else float(screening))


def assess_vitals(bundle, values):
    X = pd.DataFrame([values], columns=bundle["features"])
    prob = float(bundle["predict"](X)[0])
    contributions = dict(zip(bundle["features"], bundle["explainer"](X).values[0]))
    return prob, contributions


def decode_image(file_bytes, img_size):
    # Read as grayscale exactly like training, so there is no BGR/RGB channel-order issue
    img = cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
    return None if img is None else cv2.resize(img, (img_size, img_size))


def analyze_mammogram(model, img, density_classes):
    x = torch.from_numpy(img).float().div(255).unsqueeze(0).expand(3, -1, -1)
    x = ((x - MEAN) / STD).unsqueeze(0)

    # Grad-CAM on the last convolutional block
    feats = {}
    hook = model.features[-1].register_forward_hook(lambda m, i, out: feats.update(maps=out))
    logits = model(x)
    hook.remove()
    grads = torch.autograd.grad(logits[:, 0].sum(), feats["maps"])[0]
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * feats["maps"]).sum(dim=1))[0].detach().numpy()
    cam = cv2.resize(cam, img.shape[::-1])
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    # Same test-time augmentation (original + flip) the decision threshold was tuned with
    with torch.no_grad():
        flipped = model(x.flip(-1))
    logits = logits.detach()[0]
    result = {"prob": torch.sigmoid((logits[0] + flipped[0, 0]) / 2).item(), "cam": cam}
    if logits.shape[0] > 1:
        result.update(view="CC" if logits[1] > 0 else "MLO", laterality="R" if logits[2] > 0 else "L",
                      density=density_classes[logits[3:].argmax().item()])
    return result


def attention_overlay(img, cam, draw_box):
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(rgb, 0.6, heat, 0.4, 0)
    contours, _ = cv2.findContours(np.uint8(cam >= 0.6), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if draw_box and contours:
        x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 0), 4)
    return overlay


def to_png(rgb):
    return cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))[1].tobytes()


def result_card(kicker, label, action, danger):
    st.markdown(f"""<div class="result-card {'danger' if danger else 'safe'}">
        <div class="result-kicker">{kicker}</div><div class="result-label">{label}</div>
        <div class="result-action">{action}</div></div>""", unsafe_allow_html=True)


# =====================================================================
# Tab 1: Vital-Signs Risk Screening
# =====================================================================

def load_example(values):
    for feature, value in values.items():
        st.session_state[f"vital_{feature}"] = float(value)


def risk_gauge(prob):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=prob * 100, number={"suffix": "%", "valueformat": ".0f"},
        title={"text": "Probability of High Risk", "font": {"size": 15}},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#132A36", "thickness": 0.25},
               "steps": [{"range": [0, 50], "color": "#D8F3E6"}, {"range": [50, 100], "color": "#FBDADA"}],
               "threshold": {"line": {"color": "#C62828", "width": 3}, "value": 50}}))
    fig.update_layout(height=220, margin=dict(l=25, r=25, t=45, b=5), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def drivers_chart(contributions, values):
    items = sorted(contributions.items(), key=lambda kv: abs(kv[1]))
    points = [v * 100 for _, v in items]
    fig = go.Figure(go.Bar(
        x=points, y=[f"{VITALS[f][0]}: {values[f]:g}" for f, _ in items], orientation="h",
        marker_color=["#C62828" if p > 0 else "#1E6FD9" for p in points],
        text=[f"{p:+.1f}" for p in points], textposition="outside", cliponaxis=False))
    fig.update_layout(height=230, margin=dict(l=10, r=40, t=10, b=40), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", xaxis_title="Effect on risk (percentage points)")
    return fig


def news2_table(values):
    rows = []
    for feature, value in values.items():
        label, unit, _ = VITALS[feature]
        low, high = NORMAL_BANDS[feature]
        status = "🔵 Below normal" if value < low else "🔴 Above normal" if value > high else "🟢 Normal"
        rows.append({"Vital": label, "Reading": f"{value:g} {unit}", "Normal band": f"{low:g}–{high:g}", "Status": status})
    return pd.DataFrame(rows)


def show_vitals_result(result):
    high = result["label"] == "High Risk"
    result_card("Predicted risk level", result["label"],
                "Escalate to the doctor on duty now." if high else "Continue routine observations.", high)
    st.plotly_chart(risk_gauge(result["prob"]), config={"displayModeBar": False})

    top_feature, top_value = max(result["contributions"].items(), key=lambda kv: abs(kv[1]))
    st.markdown("**What drove this result**")
    st.caption(f"Main driver: **{VITALS[top_feature][0]}** {'raised' if top_value > 0 else 'lowered'} the risk by "
               f"{abs(top_value) * 100:.1f} points. Red bars push towards High Risk, blue bars towards Low Risk (SHAP values).")
    st.plotly_chart(drivers_chart(result["contributions"], result["values"]), config={"displayModeBar": False})

    st.markdown("**Readings against their normal bands**")
    st.dataframe(news2_table(result["values"]), hide_index=True)


def vitals_tab(user):
    if not VITALS_PATH.exists():
        st.error(f"Model file not found: `{VITALS_PATH}`. Export it from the notebook first.")
        return
    bundle = load_vitals_model()

    st.markdown("#### Early-warning check from a single set of vitals")
    st.caption("Enter the patient's current observations. The model flags patients who should be escalated and "
               "explains which vitals drove the flag.")

    form_col, result_col = st.columns([1, 1.35], gap="large")
    with form_col:
        with st.container(border=True):
            st.markdown("**Patient vitals**")
            for col, (name, values) in zip(st.columns(2), EXAMPLES.items()):
                col.button(f"Load {name.lower()}", on_click=load_example, args=(values,), key=f"example_{name}",
                           width="stretch")

            with st.form("vitals_form", border=False):
                values = {}
                for feature in bundle["features"]:
                    label, unit, step = VITALS[feature]
                    low, high = bundle["bounds"][feature]
                    st.session_state.setdefault(f"vital_{feature}", float(EXAMPLES["Typical vitals"][feature]))
                    values[feature] = st.number_input(
                        f"{label} ({unit})", min_value=float(low), max_value=float(high), step=step,
                        format="%.1f" if step < 1 else "%.0f", key=f"vital_{feature}",
                        help=f"Accepted range: {low:g}–{high:g} {unit}")
                submitted = st.form_submit_button("Predict", type="primary", width="stretch")

            st.caption("The training dataset records these four vitals only, so blood pressure, age and gender are "
                       "not model inputs. Its temperature column is a sensor reading: normal patients read "
                       "about 21-33, not 36-38.")

    if submitted:
        prob, contributions = assess_vitals(bundle, values)
        label = bundle["labels"][int(prob >= 0.5)]
        st.session_state["vitals_result"] = {"values": values, "prob": prob, "label": label, "contributions": contributions}
        log_prediction(user["username"], "Vital signs", values, label, prob)

    with result_col:
        result = st.session_state.get("vitals_result")
        if result is None:
            st.info("Fill in the vitals, or load an example, then press **Predict**.")
        else:
            show_vitals_result(result)


# =====================================================================
# Tab 2: Breast Cancer Detection
# =====================================================================

def validate_upload(upload):
    if Path(upload.name).suffix.lower().lstrip(".") not in IMAGE_TYPES:
        return "Unsupported file type. Please upload a PNG or JPG image."
    if upload.size > MAX_UPLOAD_MB * 1024 * 1024:
        return f"The file is larger than {MAX_UPLOAD_MB} MB."
    return None


def run_analysis(user, upload, model, img_size, threshold, density_classes):
    error = validate_upload(upload)
    img = None if error else decode_image(upload.getvalue(), img_size)
    if img is None:
        st.error(error or "The file could not be read as an image.")
        return

    start = time.perf_counter()
    with st.spinner("Analyzing the mammogram..."):
        result = analyze_mammogram(model, img, density_classes)
    result.update(name=upload.name, img=img, seconds=time.perf_counter() - start)
    st.session_state["mammo_result"] = result
    prob = result["prob"]
    label = "Cancer" if prob >= threshold else "No Cancer"
    log_prediction(user["username"], "Breast cancer", {"file": upload.name, "threshold": round(threshold, 2)}, label, prob)


def show_mammo_result(result, threshold):
    positive = result["prob"] >= threshold
    if positive:
        result_card(f"Screening result · {result['name']}", "Cancer suspected",
                    "Priority review: send to a radiologist first.", True)
    else:
        result_card(f"Screening result · {result['name']}", "No suspicious finding detected", "Routine reading queue.", False)

    c1, c2, c3 = st.columns(3)
    c1.metric("Cancer probability", f"{result['prob']:.1%}")
    c2.metric("Decision threshold", f"{threshold:.2f}")
    c3.metric("Analysis time", f"{result['seconds']:.2f} s")

    if "view" in result:
        st.markdown(f"**Read from the image** — View: `{result['view']}` &nbsp; Laterality: `{result['laterality']}` "
                    f"&nbsp; Density: `{result['density']}`", unsafe_allow_html=True)
        if result["density"] in ("C", "D"):
            st.warning("Dense tissue (C/D) is harder to read, so a careful second look is advised.")

    show_map = positive or st.toggle("Show where the model looked anyway", key="mammo_show_map")
    original = cv2.cvtColor(result["img"], cv2.COLOR_GRAY2RGB)
    analysed = attention_overlay(result["img"], result["cam"], draw_box=positive) if show_map else original

    left, right = st.columns(2)
    left.image(original, caption="Uploaded image")
    right.image(analysed, caption="Point of interest (green box) on the Grad-CAM heatmap" if positive
                else "Model attention heatmap" if show_map else "No region flagged")
    st.download_button("Download result image", to_png(analysed), file_name=f"result_{Path(result['name']).stem}.png",
                       mime="image/png", width="stretch")


def reset_threshold(value):
    st.session_state["mammo_threshold"] = value


def breast_tab(user):
    if not BREAST_PATH.exists():
        st.error(f"Model file not found: `{BREAST_PATH}`. Export it from the notebook first.")
        return
    model, img_size, default_threshold, density_classes, screening_threshold = load_breast_model()
    default_threshold = round(default_threshold, 2)

    st.markdown("#### First-pass mammogram triage")
    st.caption("Upload a pre-extracted breast-tissue (ROI) image. The model estimates the probability of cancer, "
               "reads the view, laterality and tissue density, and highlights the region that drove its decision.")

    upload_col, result_col = st.columns([1, 1.6], gap="large")
    with upload_col:
        with st.container(border=True):
            upload = st.file_uploader("Mammogram ROI image", type=IMAGE_TYPES, key="mammo_upload",
                                      help=f"PNG or JPG, up to {MAX_UPLOAD_MB} MB.")
            st.session_state.setdefault("mammo_threshold", default_threshold)
            threshold = st.slider("Decision threshold", 0.05, 0.95, step=0.01, key="mammo_threshold",
                                  help="A case is flagged as Cancer when its probability reaches this value.")
            st.caption("Lower it to catch more cancers at the cost of more false alarms. "
                       f"Balanced default (best F1 on validation): **{default_threshold:.2f}**")
            balanced_col, screening_col = st.columns(2)
            balanced_col.button("Balanced", on_click=reset_threshold, args=(default_threshold,), width="stretch",
                                help="Best F1 on validation: fewer false alarms.")
            if screening_threshold:
                screening_col.button("Screening", on_click=reset_threshold, args=(round(screening_threshold, 2),),
                                     width="stretch", help="More sensitive: catches more cancers, more false alarms.")
            analyze = st.button("Analyze", type="primary", disabled=upload is None, width="stretch")

    if analyze:
        with upload_col:
            run_analysis(user, upload, model, img_size, threshold, density_classes)

    with result_col:
        result = st.session_state.get("mammo_result")
        if result is None or upload is None or result["name"] != upload.name:
            st.info("Upload a mammogram ROI image and press **Analyze**.")
        else:
            show_mammo_result(result, threshold)


# =====================================================================
# History and Administration pages
# =====================================================================

def history_page(user):
    is_admin = user["role"] == "admin"
    st.markdown("#### Prediction history")
    st.caption("Every prediction made in the portal." if is_admin else "Your predictions in the portal.")

    history = get_predictions(None if is_admin else user["username"])
    if history.empty:
        st.info("No predictions yet. Run one from the Dashboard.")
        return

    tool = st.segmented_control("Tool", ["All", "Vital signs", "Breast cancer"], default="All", key="history_tool")
    if tool and tool != "All":
        history = history[history["tab"] == tool]

    c1, c2, c3 = st.columns(3)
    c1.metric("Predictions", len(history))
    c2.metric("Flagged (High Risk / Cancer)", int(history["result"].isin(["High Risk", "Cancer"]).sum()))
    c3.metric("Staff members", history["username"].nunique())

    table = history.rename(columns={"created_at": "Time", "username": "User", "tab": "Tool", "result": "Result",
                                    "probability": "Probability", "inputs": "Inputs"})
    st.dataframe(table, hide_index=True,
                 column_config={"Probability": st.column_config.ProgressColumn(min_value=0, max_value=1, format="percent")})
    st.download_button("Download as CSV", table.to_csv(index=False), file_name="prediction_history.csv", mime="text/csv")


def add_user_form():
    with st.form("add_user", clear_on_submit=True):
        st.markdown("**Add a staff account**")
        full_name = st.text_input("Full name")
        username = st.text_input("Username", help="Lowercase letters, digits, dots or underscores.")
        password = st.text_input("Temporary password", type="password", help="At least 8 characters.")
        role = st.selectbox("Role", ["staff", "admin"])
        if not st.form_submit_button("Create account", type="primary", width="stretch"):
            return

    username = username.strip().lower()
    if not full_name.strip() or not valid_username(username):
        st.error("Enter a full name and a valid username (3-30 characters: a-z, 0-9, . or _).")
    elif len(password) < 8:
        st.error("The password must be at least 8 characters.")
    elif user_exists(username):
        st.error(f"The username '{username}' is already taken.")
    else:
        create_user(username, full_name.strip(), password, role)
        st.success(f"Account '{username}' created.")


def admin_page(user):
    st.markdown("#### Administration")
    predictions = get_predictions()

    c1, c2, c3 = st.columns(3)
    c1.metric("Staff accounts", len(list_users()))
    c2.metric("Total predictions", len(predictions))
    c3.metric("Predictions today", int((predictions["created_at"].str[:10] == datetime.now().strftime("%Y-%m-%d")).sum()))

    if not predictions.empty:
        st.markdown("**System usage per day**")
        usage = predictions.assign(day=predictions["created_at"].str[:10]).pivot_table(
            index="day", columns="tab", values="result", aggfunc="count", fill_value=0)
        st.bar_chart(usage, height=220)

    form_col, list_col = st.columns([1, 1.4], gap="large")
    with form_col:
        add_user_form()
    with list_col:
        users = list_users()
        st.markdown("**Accounts**")
        st.dataframe(users.rename(columns={"username": "Username", "full_name": "Full name", "role": "Role",
                                           "created_at": "Created"}), hide_index=True)
        others = users.loc[users["username"] != user["username"], "username"].tolist()
        if others:
            with st.expander("Remove an account"):
                target = st.selectbox("Account", others, key="remove_target")
                confirm = st.checkbox(f"I confirm removing '{target}'", key="remove_confirm")
                if st.button("Remove account", disabled=not confirm):
                    delete_user(target)
                    st.rerun()


# =====================================================================
# Login, navigation and dashboard
# =====================================================================

def brand():
    st.markdown(f'<div class="brand">🩺 {APP_NAME}</div>'
                '<div class="brand-sub">Hospital risk screening &amp; breast cancer triage</div>', unsafe_allow_html=True)


def setup_form():
    st.info("First run: create the administrator account.")
    with st.form("setup"):
        full_name = st.text_input("Full name")
        username = st.text_input("Username")
        password = st.text_input("Password", type="password", help="At least 8 characters.")
        confirm = st.text_input("Confirm password", type="password")
        if not st.form_submit_button("Create administrator", type="primary", width="stretch"):
            return
    username = username.strip().lower()
    if not full_name.strip() or not valid_username(username):
        st.error("Enter a full name and a valid username (3-30 characters: a-z, 0-9, . or _).")
    elif len(password) < 8 or password != confirm:
        st.error("Passwords must match and be at least 8 characters.")
    else:
        create_user(username, full_name.strip(), password, "admin")
        st.rerun()


def login_form():
    with st.form("login"):
        st.markdown("**Sign in**")
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        if not st.form_submit_button("Sign in", type="primary", width="stretch"):
            return
    user = authenticate(username.strip().lower(), password)
    if user:
        st.session_state["user"] = user
        st.rerun()
    st.error("Invalid username or password.")


def auth_screen():
    _, center, _ = st.columns([1, 1.1, 1])
    with center:
        st.write("")
        brand()
        st.write("")
        if count_users() == 0:
            setup_form()
        else:
            login_form()
        st.markdown(f'<div class="disclaimer">{DISCLAIMER}</div>', unsafe_allow_html=True)


def logout():
    st.session_state.clear()


def sidebar(user):
    with st.sidebar:
        brand()
        st.divider()
        st.markdown(f"**{user['full_name']}**  \n{user['role'].title()} · @{user['username']}")
        pages = ["Dashboard", "History"] + (["Administration"] if user["role"] == "admin" else [])
        page = st.radio("Navigation", pages, key="page", label_visibility="collapsed")
        st.button("Log out", on_click=logout, width="stretch")
        st.markdown(f'<div class="disclaimer">{DISCLAIMER}</div>', unsafe_allow_html=True)
    return page


def dashboard(user):
    st.markdown(f"""<div class="hero"><h2>Welcome, {user['full_name'].split()[0]}</h2>
        <p>{datetime.now():%A, %d %B %Y} · Two decision-support tools, one sign-in.</p></div>""", unsafe_allow_html=True)
    tab1, tab2 = st.tabs(["Vital-Signs Risk Screening", "Breast Cancer Detection"])
    with tab1:
        vitals_tab(user)
    with tab2:
        breast_tab(user)


def main():
    init_db()
    st.markdown(CSS, unsafe_allow_html=True)

    user = st.session_state.get("user")
    if user is None:
        auth_screen()
        return

    page = sidebar(user)
    if page == "Dashboard":
        dashboard(user)
    elif page == "History":
        history_page(user)
    else:
        admin_page(user)


main()
