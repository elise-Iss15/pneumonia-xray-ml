"""Streamlit UI with a simgle image prediction, a bulk image upload and retrain and also data"""
import base64
import os
import time

import altair as alt
import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "")
HEADERS = {"X-Admin-Token": ADMIN_TOKEN} if ADMIN_TOKEN else {}

st.set_page_config(page_title="Chest X-Ray Screening", page_icon="🩻", layout="wide")


def api(method, path, timeout=30, **kwargs):
    """Returns (json, error_message)."""
    try:
        r = requests.request(method, f"{API_URL}{path}", timeout=timeout, **kwargs)
        if r.ok:
            return r.json(), None
        try:
            detail = r.json().get("detail", r.text)
        except Exception:
            detail = r.text
        return None, f"{r.status_code}: {detail}"
    except requests.RequestException as exc:
        return None, f"Cannot reach the API at {API_URL} ({exc.__class__.__name__})"


def fmt_uptime(seconds):
    s = int(seconds)
    d, s = divmod(s, 86400)
    h, s = divmod(s, 3600)
    m, s = divmod(s, 60)
    return (f"{d}d " if d else "") + f"{h}h {m}m {s}s"


def metric_table(status_model):
    m = (status_model or {}).get("test_metrics") or {}
    keys = ["recall", "precision", "specificity", "f1", "accuracy", "roc_auc", "pr_auc"]
    return pd.DataFrame({"metric": keys, "value": [m.get(k) for k in keys]}) if m else None


@st.cache_data(ttl=120, show_spinner="Computing dataset features...")
def get_features(per_class=150, _v=0):
    data, err = api("GET", "/insights/features", params={"per_class": per_class}, timeout=120)
    return data, err


@st.cache_data(ttl=300)
def get_samples(label, n=5, _v=0):
    return api("GET", "/insights/samples", params={"label": label, "n": n})


st.sidebar.title("Chest X-Ray Screening")
page = st.sidebar.radio("Go to", ["Dashboard", "Predict", "Data insights", "Upload & retrain"])
st.sidebar.caption(f"API: {API_URL}")
st.sidebar.warning("Screening-support demo only. Not a diagnostic tool.")

def page_dashboard():
    st.title("Model dashboard")
    status, err = api("GET", "/status")
    if err:
        st.error(f"API is DOWN: {err}")
        return
    model, traffic, uploads, rt = status["model"], status["traffic"], status["uploads"], status["retrain"]

    c = st.columns(6)
    c[0].metric("API status", "UP" if model["loaded"] else "UP (no model)")
    c[1].metric("Uptime", fmt_uptime(status["uptime_seconds"]))
    c[2].metric("Model version", model["version"] if model["version"] is not None else "-")
    c[3].metric("Decision threshold", f"{model['threshold']:.3f}" if model["threshold"] is not None else "-")
    c[4].metric("Requests served", traffic["requests_served"])
    c[5].metric("Avg latency", f"{traffic['avg_latency_ms']} ms")

    left, right = st.columns(2)
    with left:
        st.subheader("Live model: test-set performance")
        t = metric_table(model)
        if t is not None:
            st.dataframe(t.style.format({"value": "{:.3f}"}), hide_index=True, width="stretch")
            st.caption(f"Threshold tuned on validation data for recall >= {model.get('target_recall')}. "
                       f"Trained: {model.get('trained_at') or 'initial notebook model'}")
        else:
            st.info("No test metrics stored with this model yet.")
    with right:
        st.subheader("Retraining")
        st.write(f"State: **{rt.get('state', 'idle')}**" + (f" ({rt.get('message')})" if rt.get("message") else ""))
        pending, trig = uploads["pending"], uploads["auto_retrain_threshold"]
        st.write(f"Uploads waiting to be trained on: **{pending}**")
        if trig:
            st.progress(min(pending / trig, 1.0), text=f"Automatic retraining triggers at {trig} new uploads")

    st.subheader("Model version history")
    hist, herr = api("GET", "/models/history")
    if hist:
        df = pd.DataFrame([{"version": h["version"], "created_at": h["created_at"], "trigger": h["trigger"],
                            "new images": h["n_new"], "train size": h["n_train"],
                            "val PR-AUC before": h["val_pr_auc_before"], "val PR-AUC after": h["val_pr_auc_after"],
                            "promoted": bool(h["promoted"])} for h in hist])
        st.dataframe(df, hide_index=True, width="stretch")
    else:
        st.caption("No retraining runs yet.")

    if st.checkbox("Auto-refresh every 5 seconds"):
        time.sleep(5)
        st.rerun()
# predicting a single image
def page_predict():
    st.title("Predict from a chest X-ray")
    st.caption("Upload one image (.jpg, .jpeg, .png). The model returns NORMAL or PNEUMONIA.")
    f = st.file_uploader("Chest X-ray image", type=["jpg", "jpeg", "png"])
    if not f:
        return
    col1, col2 = st.columns([1, 1])
    col1.image(f, caption=f.name, width="stretch")
    if col2.button("Predict", type="primary"):
        with st.spinner("Running the model..."):
            res, err = api("POST", "/predict", files={"file": (f.name, f.getvalue(), f.type or "image/jpeg")})
        if err:
            col2.error(err)
            return
        p = res["probability_pneumonia"]
        (col2.error if res["label"] == "PNEUMONIA" else col2.success)(f"Prediction: **{res['label']}**")
        col2.progress(p, text=f"Pneumonia probability: {p:.1%} (flagged if at or above {res['threshold']:.1%})")
        col2.caption(f"Model v{res['model_version']} | {res['latency_ms']} ms")
        col2.info("The threshold favours catching pneumonia, so some normal images may be flagged. "
                  "A clinician must confirm any result.")


# Data
def page_insights():
    st.title("Data insights")
    st.caption("Charts are computed live from the training data the API currently holds. The written findings come "
               "from the full-dataset analysis in the notebook (5,856 images).")

    counts, err = api("GET", "/insights/counts")
    if err:
        st.error(err)
        return
    cdf = pd.DataFrame(counts)

    st.subheader("1. Class balance")
    st.altair_chart(alt.Chart(cdf).mark_bar().encode(
        x=alt.X("split:N", sort=["train", "val", "test"], title=None), y="count:Q",
        color="label:N", xOffset="label:N", tooltip=["split", "label", "count"]), width="stretch")
    st.markdown("**What it tells us.** Pneumonia makes up about 73% of the full dataset's training split "
                "(3,057 vs 1,131 normal), 71.8% of validation and 74.0% of test. The splits match because they were "
                "stratified by class and grouped by patient. A model that always answered 'pneumonia' would score about "
                "74% accuracy while missing every normal case, so accuracy alone is misleading. That is why the project "
                "uses class weights, precision, recall, F1 and PR-AUC, and a threshold tuned for recall.")

    feats, ferr = get_features()
    if ferr or not feats:
        st.warning(f"Image features unavailable: {ferr or 'no training images found'}")
        return
    fdf = pd.DataFrame(feats)

    st.subheader("2. Image dimensions")
    st.altair_chart(alt.Chart(fdf).mark_circle(opacity=0.5, size=40).encode(
        x=alt.X("width:Q", title="width (px)"), y=alt.Y("height:Q", title="height (px)"),
        color="label:N", tooltip=["label", "width", "height"]), width="stretch")
    st.markdown("**What it tells us.** In the notebook's 400-image sample per class, normal X-rays average "
                "1,668 x 1,362 px and pneumonia X-rays 1,190 x 819 px, so normal images are about 40% wider and 66% "
                "taller. Such a gap suggests the two classes came from different machines or protocols, which means raw "
                "size alone would reveal the label. Every image is resized to 160 x 160 before reaching the model, which "
                "removes this shortcut. Other acquisition differences could remain, so results need external validation "
                "before any real-world use.")

    st.subheader("3. Brightness (mean pixel intensity)")
    st.altair_chart(alt.Chart(fdf).transform_density(
        "brightness", groupby=["label"], as_=["brightness", "density"]).mark_area(opacity=0.5).encode(
        x=alt.X("brightness:Q", title="mean intensity (0 = black, 255 = white)"), y="density:Q", color="label:N"),
        width="stretch")
    st.markdown("**What it tells us.** Average brightness is almost identical (122.1 normal vs 123.1 pneumonia), "
                "but pneumonia images spread much wider (standard deviation 20.7 vs 13.1). That fits pneumonia "
                "adding opaque patches to the lungs and exposure varying more across those scans. Because the "
                "distributions overlap heavily, a simple brightness rule cannot separate the classes. The model has to "
                "learn spatial patterns, which is why a CNN is needed.")

    st.subheader("Sample images")
    for label in ("NORMAL", "PNEUMONIA"):
        samples, serr = get_samples(label)
        st.caption(label)
        if serr or not samples:
            st.write("No samples available.")
            continue
        for col, s in zip(st.columns(len(samples)), samples):
            col.image(base64.b64decode(s["image_b64"]), width="stretch")


# uploading a bulk of image sample and then retrain
def page_retrain():
    st.title("Upload new data and retrain")
    status, err = api("GET", "/status")
    if err:
        st.error(err)
        return
    uploads, rt = status["uploads"], status["retrain"]

    st.subheader("Step 1: upload training images")
    st.caption("Choose the true class of this batch, then select many images. They are validated, saved to the "
               "training folder and logged in the database.")
    label = st.radio("These images are:", ["NORMAL", "PNEUMONIA"], horizontal=True)
    files = st.file_uploader("Images", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
    if files and st.button(f"Upload {len(files)} image(s) as {label}"):
        saved, rejected, bar = 0, [], st.progress(0.0)
        for i in range(0, len(files), 20):                       # send in batches of 20
            batch = [("files", (f.name, f.getvalue(), f.type or "image/jpeg")) for f in files[i:i + 20]]
            res, uerr = api("POST", "/upload", data={"label": label}, files=batch, headers=HEADERS, timeout=120)
            if uerr:
                st.error(uerr)
                break
            saved += res["saved"]
            rejected += res["rejected"]
            bar.progress(min((i + 20) / len(files), 1.0))
        st.success(f"Saved {saved} image(s).")
        if rejected:
            st.warning(f"Rejected {len(rejected)}: " + "; ".join(f"{r['filename']} ({r['reason']})" for r in rejected[:5]))
        status, _ = api("GET", "/status")
        uploads, rt = status["uploads"], status["retrain"]

    st.subheader("Step 2: retrain")
    pending, trig = uploads["pending"], uploads["auto_retrain_threshold"]
    st.write(f"New uploads waiting: **{pending}**" + (f" (automatic retraining at {trig})" if trig else ""))
    running = rt.get("running")
    if st.button("Retrain model now", type="primary", disabled=bool(running) or pending == 0):
        res, rerr = api("POST", "/retrain", headers=HEADERS)
        st.error(rerr) if rerr else st.toast("Retraining started")
        time.sleep(1)
        st.rerun()
    if pending == 0 and not running:
        st.caption("Upload at least one image to enable retraining.")

    st.subheader("Progress")
    if running:
        total = rt.get("total_epochs") or 1
        st.progress(min((rt.get("epoch") or 0) / total, 1.0), text=f"{rt.get('stage', '')}: {rt.get('message', '')}")
        if rt.get("metrics"):
            st.json(rt["metrics"])
        time.sleep(2)
        st.rerun()
    elif rt.get("state") == "failed":
        st.error(f"Retraining failed: {rt.get('error')}")
    elif rt.get("state") == "done" and rt.get("result"):
        r = rt["result"]
        (st.success if r["promoted"] else st.warning)(
            f"Version {r['version']} trained on {r['n_train']} images ({r['n_new']} new) in "
            f"{r['duration_seconds']}s: {r['note']}.")
        keys = ["pr_auc", "recall", "precision", "specificity", "f1", "accuracy"]
        table = pd.DataFrame({"validation before": [r["before_val"].get(k) for k in keys],
                              "validation after": [r["after_val"].get(k) for k in keys],
                              "test after": [(r["test"] or {}).get(k) for k in keys]}, index=keys)
        st.dataframe(table.style.format("{:.3f}", na_rep="-"), width="stretch")
        st.caption(f"New decision threshold: {r['threshold']}")
    else:
        st.caption("No retraining run yet.")

    st.subheader("Recent uploads")
    recent, _ = api("GET", "/uploads/recent", params={"limit": 10})
    if recent:
        st.dataframe(pd.DataFrame(recent)[["filename", "label", "uploaded_at", "used_in_version"]],
                     hide_index=True, width="stretch")


{"Dashboard": page_dashboard, "Predict": page_predict, "Data insights": page_insights,
 "Upload & retrain": page_retrain}[page]()
