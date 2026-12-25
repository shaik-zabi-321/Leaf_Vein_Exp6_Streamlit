"""Experiment 6 inference helpers (no Streamlit dependency).

Training: SMP U-Net++/ResNet34, 4 classes, ImageNet RGB normalization.
Inference: three horizontal core strips with 64 pixels of extra context
at each interior boundary; no resizing; zero padding to multiples of 32.
"""
from pathlib import Path
from contextlib import nullcontext
import time
import numpy as np
from PIL import Image, ImageOps
from io import BytesIO

CLASS_NAMES = ("Background", "Primary", "Secondary", "Tertiary")
DISPLAY_PALETTE = np.array([(0,0,0),(54,211,153),(255,186,65),(180,116,250)], dtype=np.uint8)
# Exact class IDs used in the original notebook and carried into Exp6.
CVAT_COLOR_MAP = {(0,0,0):0,(197,104,254):1,(29,39,150):2,(83,15,248):3,
                  (175,20,114):3,(232,34,132):3,(165,128,117):3}
CVAT_PALETTE = np.array([(0,0,0),(197,104,254),(29,39,150),(83,15,248)], dtype=np.uint8)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
DEFAULT_OVERLAP = 64

def open_rgb(data):
    try:
        from pillow_heif import register_heif_opener
        register_heif_opener()
    except ImportError:
        pass
    with Image.open(BytesIO(data)) as image:
        return np.array(ImageOps.exif_transpose(image).convert("RGB"))

def strip_bounds(height, index, overlap=DEFAULT_OVERLAP):
    if height < 3 or index not in (0,1,2) or overlap < 0:
        raise ValueError("Expected height >= 3, strip index 0–2, nonnegative overlap.")
    a, b = index*height//3, (index+1)*height//3
    return a, b, max(0,a-overlap), min(height,b+overlap)

def stitch_strips(image, predict_strip, overlap=DEFAULT_OVERLAP, progress=None):
    h,w = image.shape[:2]
    out = np.empty((h,w), dtype=np.uint8)
    for i in range(3):
        a,b,s,e = strip_bounds(h,i,overlap)
        pred = predict_strip(image[s:e])
        if pred.shape != (e-s,w):
            raise ValueError(f"Unexpected prediction shape: {pred.shape}")
        if pred.dtype.kind not in "ui" or pred.min() < 0 or pred.max() > 3:
            raise ValueError("Model output must contain class IDs 0–3.")
        out[a:b] = pred[a-s:b-s]
        if progress:
            progress(i+1,3)
    return out

def load_model(weights, device="cpu", threads=4):
    import torch
    import segmentation_models_pytorch as smp
    weights = Path(weights)
    if not weights.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {weights}")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Select CPU.")
    if device == "cpu":
        torch.set_num_threads(max(1,int(threads)))
    model = smp.UnetPlusPlus(encoder_name="resnet34", encoder_weights=None,
                             in_channels=3, classes=4, activation=None)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    if isinstance(state,dict) and "model" in state:
        state = state["model"]
    # Strict loading refuses incompatible architectures instead of silently
    # generating inaccurate predictions from partly random weights.
    model.load_state_dict(state, strict=True)
    del state
    model.to(device).eval()
    return model

def predict_image(model, image, device="cpu", overlap=DEFAULT_OVERLAP, progress=None):
    import torch
    import torch.nn.functional as F
    mean = torch.tensor(MEAN).view(3,1,1)
    std = torch.tensor(STD).view(3,1,1)
    def process_strip(strip):
        h,w = strip.shape[:2]
        x = torch.from_numpy(np.array(strip,copy=True)).permute(2,0,1).float()/255.0
        x = (x-mean)/std
        x = F.pad(x, (0,(-w)%32,0,(-h)%32))
        x = x.unsqueeze(0).to(device)
        # Match training evaluation on GPU; float32 on CPU.
        ctx = torch.autocast(device_type="cuda",dtype=torch.float16) if device=="cuda" else nullcontext()
        with ctx:
            logits = model(x)
        pred = logits[0,:,:h,:w].argmax(dim=0).to(torch.uint8).cpu().numpy()
        return pred
    with torch.inference_mode():
        return stitch_strips(image,process_strip,overlap,progress)

def selected_mask(mask, selected=None):
    return mask if selected is None else np.where(mask==selected,mask,0).astype(np.uint8)

def color_mask(mask, selected=None, palette=DISPLAY_PALETTE):
    return np.asarray(palette,dtype=np.uint8)[selected_mask(mask,selected)]

def preview_image(rgb, max_side=1600, mask=False):
    im=Image.fromarray(rgb)
    w,h=im.size
    scale=min(1,max_side/max(w,h))
    if scale < 1:
        im=im.resize((max(1,round(w*scale)),max(1,round(h*scale))),
                     Image.Resampling.NEAREST if mask else Image.Resampling.LANCZOS)
    return np.asarray(im)

def overlay_preview(rgb, mask, selected=None, opacity=.55):
    small_image=preview_image(rgb)
    small_mask=preview_image(selected_mask(mask,selected),mask=True)
    colors=DISPLAY_PALETTE[small_mask]
    result=small_image.copy()
    visible=small_mask!=0
    result[visible]=np.round((1-opacity)*small_image[visible]+opacity*colors[visible]).astype(np.uint8)
    return result

def png_bytes(array):
    buf=BytesIO()
    Image.fromarray(array).save(buf,format="PNG")
    return buf.getvalue()

def decode_ground_truth(data, expected_shape):
    with Image.open(BytesIO(data)) as img:
        raw=np.asarray(img)
        if raw.ndim==2 and raw.min()>=0 and raw.max()<=3:
            out=raw.astype(np.uint8)
        else:
            rgb=np.asarray(img.convert("RGB"),dtype=np.uint8)
            out=np.full(rgb.shape[:2],255,dtype=np.uint8)
            for color,cls in CVAT_COLOR_MAP.items():
                out[np.all(rgb==color,axis=-1)]=cls
            if np.any(out==255):
                raise ValueError("Ground-truth mask contains unmapped colors. Use a class-ID PNG (0–3) or the exact Experiment 6 CVAT palette.")
    if out.shape != expected_shape:
        raise ValueError(f"Ground truth is {out.shape}; prediction is {expected_shape}. Mask must already align with EXIF-corrected image.")
    return out

def metrics(pred,target):
    if pred.shape!=target.shape:
        raise ValueError("Prediction and annotation sizes differ.")
    conf=np.bincount((4*target.astype(np.int64)+pred).ravel(),minlength=16).reshape(4,4)
    tp=np.diag(conf).astype(float)
    fp=conf.sum(0)-tp; fn=conf.sum(1)-tp
    def div(a,b):
        return np.divide(a,b,out=np.full(4,np.nan),where=b>0)
    return {"Dice": div(2*tp,2*tp+fp+fn),
            "IoU": div(tp,tp+fp+fn), "Precision": div(tp,tp+fp), "Recall": div(tp,tp+fn)}
