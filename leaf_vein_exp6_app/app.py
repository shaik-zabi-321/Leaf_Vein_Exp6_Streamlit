"""Local comparison of leaf-vein Experiments 6 and 7A.

Place beside segmentation.py in the existing Streamlit application.
Both checkpoints must be trusted, original U-Net++/ResNet34 weights.
"""
from pathlib import Path
import gc
import hashlib
import os
import threading
import time

import numpy as np
import psutil
import streamlit as st

from segmentation import (
    CLASS_NAMES, DEFAULT_OVERLAP, open_rgb, load_model, predict_image,
    preview_image, color_mask, selected_mask, overlay_preview, png_bytes,
    decode_ground_truth, metrics,
)

ROOT = Path(__file__).resolve().parent
MODELS = {
    "Experiment 6": ROOT / "models" / "best_exp6.pt",
    "Experiment 7A": ROOT / "models" / "best_exp7a.pt",
}
DEVICE = "cpu"
THREADS = min(4, os.cpu_count() or 1)
OVERLAP = DEFAULT_OVERLAP  # same 64-pixel context for both

def difference_mask(a, b, selected=None):
    """Show disagreement, not correctness. Inputs are class IDs 0–3."""
    a, b = selected_mask(a, selected), selected_mask(b, selected)
    out = np.zeros((*a.shape, 3), dtype=np.uint8)
    out[(a == b) & (a != 0)] = (156, 163, 175)  # agreement
    out[(a != 0) & (b == 0)] = (255, 170, 50)  # only 6
    out[(a == 0) & (b != 0)] = (53, 211, 230)  # only 7A
    out[(a != b) & (a != 0) & (b != 0)] = (220, 91, 220)  # class changes
    return out

def percent(value):
    return f"{100 * value:.2f}%" if np.isfinite(value) else "N/A"

def macro_foreground(values):
    values = np.asarray(values)[1:4]
    valid = np.isfinite(values)
    return float(values[valid].mean()) if valid.any() else np.nan

def metric_rows(pred_a, pred_b, truth):
    a, b = metrics(pred_a, truth), metrics(pred_b, truth)
    rows = []
    for i in (1, 2, 3, None):
        for metric in ("Dice", "IoU", "Precision", "Recall"):
            av = macro_foreground(a[metric]) if i is None else a[metric][i]
            bv = macro_foreground(b[metric]) if i is None else b[metric][i]
            rows.append({
                "Class": "Mean foreground" if i is None else CLASS_NAMES[i],
                "Metric": metric,
                "Experiment 6": percent(av),
                "Experiment 7A": percent(bv),
                "7A − 6 (pp)": f"{100*(bv-av):+.2f}" if np.isfinite(av) and np.isfinite(bv) else "N/A",
            })
    return rows

def region_slice(height, choice):
    if choice == "Full leaf":
        return slice(None)
    i = {"Top third": 0, "Middle third": 1, "Bottom third": 2}[choice]
    return slice(i * height // 3, (i + 1) * height // 3)

def run_comparison(rgb, progress):
    """Run one CPU model at a time, releasing weights before the next."""
    results = {}
    process = psutil.Process()
    for i, (label, path) in enumerate(MODELS.items()):
        model = None
        stop = threading.Event()
        peak = [process.memory_info().rss]
        def monitor():
            while not stop.wait(0.05):
                peak[0] = max(peak[0], process.memory_info().rss)
        worker = threading.Thread(target=monitor, daemon=True)
        worker.start()
        try:
            progress.progress(i / 2, text=f"Loading {label}…")
            started = time.perf_counter()
            model = load_model(str(path), DEVICE, THREADS)
            load_seconds = time.perf_counter() - started
            def update(n, total):
                progress.progress((i + n / total) / 2,
                                  text=f"{label}: strip {n} of {total}")
            started = time.perf_counter()
            pred = predict_image(model, rgb, DEVICE, OVERLAP, update)
            elapsed = time.perf_counter() - started
            peak[0] = max(peak[0], process.memory_info().rss)
            results[label] = {"mask": pred, "seconds": elapsed,
                              "load_seconds": load_seconds, "peak_mib": peak[0] / 1024**2}
        except Exception as exc:
            raise RuntimeError(f"{label}: {exc}") from exc
        finally:
            stop.set()
            worker.join()
            del model
            gc.collect()
    return results

def main():
    st.set_page_config(page_title="Leaf Vein Model Comparison", page_icon="🌿", layout="wide")
    st.title("Leaf Vein Segmentation")
    st.caption("Experiment 6 vs. Experiment 7A")
    missing = [path.name for path in MODELS.values() if not path.is_file()]
    if missing:
        st.warning("Missing checkpoints in models/: " + ", ".join(missing))

    uploaded = st.file_uploader("Upload a leaf photograph",
                                type=["jpg", "jpeg", "png", "tif", "tiff", "bmp", "heic", "heif"])
    annotation = st.file_uploader("Ground-truth mask (optional)", type=["png", "tif", "tiff"],
                                 help="An aligned class-ID mask (0–3) or the original exact CVAT RGB palette.")
    if uploaded is None:
        st.info("Upload a leaf photograph to compare both models.")
        st.stop()
    data = uploaded.getvalue()
    key = (hashlib.sha256(data).hexdigest(), OVERLAP, DEVICE,
           tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) if p.is_file()
                 else (str(p), None, None) for p in MODELS.values()))
    if st.session_state.get("compare_key") != key:
        st.session_state.pop("compare_results", None)
        st.session_state.pop("compare_rgb", None)
        try:
            rgb = open_rgb(data)
            if min(rgb.shape[:2]) < 3:
                raise ValueError("Image is too small.")
            st.session_state["compare_rgb"] = rgb
            st.session_state["compare_key"] = key
        except Exception as exc:
            st.error(f"Cannot open image: {exc}")
            st.stop()
    rgb = st.session_state["compare_rgb"]

    if st.button("Compare both models", type="primary", use_container_width=True, disabled=bool(missing)):
        st.session_state.pop("compare_results", None)
        progress = st.progress(0, text="Preparing inference…")
        try:
            st.session_state["compare_results"] = run_comparison(rgb, progress)
        except Exception as exc:
            st.error(f"Inference failed: {exc}")
            st.caption("Verify the two original best checkpoints and compatible package versions. Close other programs if RAM is insufficient.")
        finally:
            progress.empty()

    results = st.session_state.get("compare_results")
    if results is None:
        st.image(preview_image(rgb), caption=f"Original image · {rgb.shape[1]} × {rgb.shape[0]}",
                 use_container_width=True)
        st.stop()
    a, b = [results[label]["mask"] for label in MODELS]
    truth = None
    if annotation is not None:
        try:
            truth = decode_ground_truth(annotation.getvalue(), a.shape)
        except Exception as exc:
            st.warning(str(exc))

    left, mid, right = st.columns(3)
    left.metric("Original resolution", f"{a.shape[1]} × {a.shape[0]}")
    mid.metric("Exp 6 inference", f"{results['Experiment 6']['seconds']:.1f} s")
    right.metric("Exp 7A inference", f"{results['Experiment 7A']['seconds']:.1f} s")
    st.caption("CPU · same three-strip inference and 64-pixel boundary context · no inference resizing. Times exclude model loading; single runs, not a formal benchmark.")

    c1, c2, c3 = st.columns([2, 2, 1])
    with c1:
        choice = st.radio("Vein class", ["All veins", "Primary only", "Secondary only", "Tertiary only"],
                          horizontal=True)
    with c2:
        view = st.radio("View", ["Comparison", "Mask only", "Overlay", "Differences"], horizontal=True)
    with c3:
        area = st.selectbox("Inspect area", ["Full leaf", "Top third", "Middle third", "Bottom third"])
    selected = {"All veins": None, "Primary only": 1, "Secondary only": 2, "Tertiary only": 3}[choice]
    region = region_slice(a.shape[0], area)
    r, pa, pb = rgb[region], a[region], b[region]
    gt = truth[region] if truth is not None else None

    if view != "Differences":
        st.caption("🟩 Primary  ·  🟨 Secondary  ·  🟪 Tertiary")
    if view == "Comparison":
        cols = st.columns(4 if gt is not None else 3)
        cols[0].image(preview_image(r), caption="Original image", use_container_width=True)
        cols[1].image(preview_image(color_mask(pa, selected), mask=True), caption="Experiment 6", use_container_width=True)
        cols[2].image(preview_image(color_mask(pb, selected), mask=True), caption="Experiment 7A", use_container_width=True)
        if gt is not None:
            cols[3].image(preview_image(color_mask(gt, selected), mask=True), caption="Human annotation", use_container_width=True)
    elif view == "Mask only":
        cols = st.columns(3 if gt is not None else 2)
        for col, mask, label in zip(cols, [pa, pb, gt], ["Experiment 6", "Experiment 7A", "Human annotation"]):
            col.image(preview_image(color_mask(mask, selected), mask=True), caption=label, use_container_width=True)
    elif view == "Overlay":
        opacity = st.slider("Mask opacity", 0.1, 1.0, 0.55, 0.05)
        cols = st.columns(3 if gt is not None else 2)
        for col, mask, label in zip(cols, [pa, pb, gt], ["Experiment 6", "Experiment 7A", "Human annotation"]):
            col.image(overlay_preview(r, mask, selected, opacity), caption=label, use_container_width=True)
    else:
        c1, c2 = st.columns(2)
        c1.image(preview_image(r), caption="Original image", use_container_width=True)
        c2.image(preview_image(difference_mask(pa, pb, selected), mask=True),
                 caption="Where predictions differ", use_container_width=True)
        st.caption("Gray: both agree · Orange: Experiment 6 only · Cyan: Experiment 7A only · Magenta: both predict a vein but different classes.")
        st.info("A difference is not necessarily an error. Inspect the photograph or an expert-reviewed annotation.")
    st.caption("Inspection area affects display only. Metrics and downloaded masks use the entire original image.")

    st.subheader("Prediction comparison")
    if truth is not None:
        ma, mb = metrics(a, truth), metrics(b, truth)
        c1, c2 = st.columns(2)
        c1.metric("Experiment 6 mean foreground Dice", percent(macro_foreground(ma["Dice"])))
        va, vb = macro_foreground(ma["Dice"]), macro_foreground(mb["Dice"])
        c2.metric("Experiment 7A mean foreground Dice", percent(vb),
                  delta=f"{100*(vb-va):+.2f} pp" if np.isfinite(va) and np.isfinite(vb) else None)
        rows = metric_rows(a, b, truth)
        if selected is not None:
            rows = [row for row in rows if row["Class"] == CLASS_NAMES[selected] or row["Class"] == "Mean foreground"]
        st.table(rows)
        st.caption("Scores measure agreement with the uploaded annotation, not verified biological correctness. Undefined class metrics are N/A; means exclude undefined values.")
    else:
        st.info("Upload the matching human annotation to calculate Dice, IoU, precision and recall for this image.")
        rows = []
        for i in (1, 2, 3):
            if selected is not None and i != selected:
                continue
            ca, cb = a == i, b == i
            rows.append({"Class": CLASS_NAMES[i],
                         "Exp 6 pixels": int(np.count_nonzero(ca)),
                         "Exp 7A pixels": int(np.count_nonzero(cb)),
                         "Both": int(np.count_nonzero(ca & cb)),
                         "Exp 6 only": int(np.count_nonzero(ca & ~cb)),
                         "Exp 7A only": int(np.count_nonzero(cb & ~ca))})
        st.table(rows)
        st.caption("These are predicted pixel counts, not vein counts or accuracy.")

    with st.expander("CPU run details"):
        st.table([{"Model": label, "Load (s)": round(res["load_seconds"], 2),
                   "Inference (s)": round(res["seconds"], 2),
                   "Sampled process RAM (GiB)": round(res["peak_mib"]/1024, 2)}
                  for label, res in results.items()])
        st.caption("Sampled RAM includes the app and retained image/masks; allocator caching can affect the second run.")
    with st.expander("Export full-resolution masks", expanded=True):
        name = Path(uploaded.name).stem
        cols = st.columns(2)
        for col, (label, res) in zip(cols, results.items()):
            mask = res["mask"]
            suffix = "exp6" if label == "Experiment 6" else "exp7a"
            selection = choice.lower().replace(" ", "_")
            col.markdown(f"**{label}**")
            col.download_button("Selected color mask", png_bytes(color_mask(mask, selected)),
                                f"{name}_{suffix}_{selection}_color.png", "image/png",
                                key=suffix+"color", use_container_width=True)
            col.download_button("Selected binary mask",
                                png_bytes((selected_mask(mask, selected)!=0).astype(np.uint8)*255),
                                f"{name}_{suffix}_{selection}_binary.png", "image/png",
                                key=suffix+"binary", use_container_width=True)
            col.download_button("Full class-ID mask", png_bytes(mask),
                                f"{name}_{suffix}_classes.png", "image/png",
                                key=suffix+"classes", use_container_width=True)

if __name__ == "__main__":
    main()
