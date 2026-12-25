from pathlib import Path
import hashlib
import os
import threading
import time
import numpy as np
import streamlit as st
import psutil

from segmentation import (
    CLASS_NAMES, DISPLAY_PALETTE, DEFAULT_OVERLAP, open_rgb, load_model,
    predict_image, preview_image, color_mask, selected_mask, overlay_preview,
    png_bytes, decode_ground_truth, metrics
)

ROOT=Path(__file__).resolve().parent
WEIGHTS=ROOT/"models"/"best_exp6.pt"
st.set_page_config(page_title="Leaf Vein Segmentation",page_icon="🌿",layout="wide")
st.title("Leaf Vein Segmentation")

@st.cache_resource(show_spinner=False,max_entries=1)
def cached_model(path, mtime, device, threads):
    return load_model(path,device,threads),threading.Lock()

# Automatic local inference defaults; no model settings in the UI.
device = "cpu"
threads = min(4, os.cpu_count() or 1)
overlap = DEFAULT_OVERLAP

if not WEIGHTS.is_file():
    st.warning("Copy best_exp6.pt into the models folder before running segmentation.")

uploaded=st.file_uploader("Upload a leaf photograph",type=["jpg","jpeg","png","tif","tiff","bmp","heic","heif"])
annotation=st.file_uploader("Ground-truth mask (optional)",type=["png","tif","tiff"],
                           help="A class-ID mask (0–3) or exact CVAT RGB mask, aligned with the image.")
if uploaded is None:
    st.info("Upload a leaf photograph to generate its vein masks.")
    st.stop()

data=uploaded.getvalue()
key=(hashlib.sha256(data).hexdigest(),device,int(overlap),str(WEIGHTS),
     WEIGHTS.stat().st_mtime_ns if WEIGHTS.is_file() else None)
if st.session_state.get("result_key")!=key:
    st.session_state.pop("result",None)
    st.session_state.pop("source_rgb",None)
    try:
        st.session_state["source_rgb"]=open_rgb(data)
        st.session_state["result_key"]=key
    except Exception as exc:
        st.error(f"Cannot open image: {exc}")
        st.stop()
rgb=st.session_state.get("source_rgb")
if rgb is None:
    st.error("Image data unavailable. Upload the image again.")
    st.stop()

if st.button("Run segmentation",type="primary",disabled=not WEIGHTS.exists(),use_container_width=True):
    progress=st.progress(0,text="Loading model…")
    peak=[psutil.Process().memory_info().rss]
    stop=threading.Event()
    def monitor():
        proc=psutil.Process()
        while not stop.wait(.05):
            peak[0]=max(peak[0],proc.memory_info().rss)
    monitor_thread=threading.Thread(target=monitor,daemon=True)
    monitor_thread.start()
    try:
        start=time.perf_counter()
        model,lock=cached_model(str(WEIGHTS),WEIGHTS.stat().st_mtime_ns,device,threads)
        load_time=time.perf_counter()-start
        def update(n,total):
            progress.progress(n/total,text=f"Processed strip {n} of {total}")
        with lock:
            start=time.perf_counter()
            pred=predict_image(model,rgb,device,overlap,update)
            inference_time=time.perf_counter()-start
        peak[0]=max(peak[0],psutil.Process().memory_info().rss)
        st.session_state["result"]={
            "mask":pred,"seconds":inference_time,"load_seconds":load_time,
            "peak_mib":peak[0]/1024**2,"device":device}
        progress.empty()
    except Exception as exc:
        progress.empty()
        st.error(f"Inference failed: {exc}")
        st.caption("Confirm the checkpoint is best_exp6.pt and package versions match training. If memory is insufficient, close other programs; try CPU or a more capable machine.")
        st.session_state.pop("result",None)
    finally:
        stop.set()
        monitor_thread.join()

result=st.session_state.get("result")
if result is None:
    st.image(preview_image(rgb),caption=f"Uploaded image · {rgb.shape[1]} × {rgb.shape[0]}",use_container_width=True)
    st.stop()

mask=result["mask"]
left,mid,right=st.columns(3)
left.metric("Image size",f"{mask.shape[1]} × {mask.shape[0]}")
mid.metric("Inference time",f"{result['seconds']:.1f} s")
right.metric("Sampled process RAM",f"{result['peak_mib']/1024:.2f} GiB")
st.caption(f"Model load/cache time: {result['load_seconds']:.2f}s · {result['device'].upper()} · RAM includes the local app process; not GPU VRAM.")

st.divider()
c1,c2=st.columns([1,1])
with c1:
    choice=st.radio("Vein classes",["All veins","Primary only","Secondary only","Tertiary only"],horizontal=True)
with c2:
    view=st.radio("View",["Comparison","Mask only","Overlay"],horizontal=True)
selected={"All veins":None,"Primary only":1,"Secondary only":2,"Tertiary only":3}[choice]
if choice=="All veins":
    st.markdown("🟩 Primary  ·  🟨 Secondary  ·  🟪 Tertiary")
else:
    st.caption(f"Showing {CLASS_NAMES[selected].lower()} veins only.")

truth=None
if annotation is not None:
    try:
        truth=decode_ground_truth(annotation.getvalue(),mask.shape)
    except Exception as exc:
        st.warning(str(exc))

pred_preview=preview_image(color_mask(mask,selected),mask=True)
if view=="Comparison":
    cols=st.columns(3 if truth is not None else 2)
    cols[0].image(preview_image(rgb),caption="Original image",use_container_width=True)
    cols[1].image(pred_preview,caption="Predicted mask",use_container_width=True)
    if truth is not None:
        cols[2].image(preview_image(color_mask(truth,selected),mask=True),caption="Ground truth",use_container_width=True)
elif view=="Mask only":
    st.image(pred_preview,caption=f"Predicted mask · {choice}",use_container_width=True)
else:
    opacity=st.slider("Mask opacity",0.1,1.0,.55,.05)
    st.image(overlay_preview(rgb,mask,selected,opacity),caption=f"Prediction overlay · {choice}",use_container_width=True)
st.caption("Display previews may be downscaled for viewing. Downloads retain original resolution.")

if truth is not None:
    st.subheader("Segmentation comparison")
    m=metrics(mask,truth)
    ids=[1,2,3] if selected is None else [selected]
    rows=[]
    for i in ids:
        row={"Class":CLASS_NAMES[i]}
        for k,v in m.items():
            row[k]=f"{v[i]*100:.2f}%" if np.isfinite(v[i]) else "N/A"
        rows.append(row)
    st.table(rows)

with st.expander("Export masks",expanded=True):
    name=Path(uploaded.name).stem
    shown=selected_mask(mask,selected)
    # Class ID PNG preserves model labels. Binary exports use 255 for visible veins.
    color_bytes=png_bytes(color_mask(mask,selected))
    binary_bytes=png_bytes((shown!=0).astype(np.uint8)*255)
    a,b,c=st.columns(3)
    a.download_button("Selected color mask",color_bytes,f"{name}_{choice.replace(' ','_')}_color.png","image/png",use_container_width=True)
    b.download_button("Selected binary mask",binary_bytes,f"{name}_{choice.replace(' ','_')}_binary.png","image/png",use_container_width=True)
    c.download_button("Full class-ID mask",png_bytes(mask),f"{name}_classes.png","image/png",use_container_width=True)
