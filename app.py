import os

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image

from models import BUILDERS

H, W = 128, 800
DEFECTS = ['defect_a', 'defect_b', 'defect_c', 'defect_d']
COLORS = {'defect_a': (255, 0, 0), 'defect_b': (0, 200, 0),
          'defect_c': (50, 100, 255), 'defect_d': (255, 215, 0)}
WEIGHT_DIR = os.environ.get('WEIGHT_DIR', 'weights')
WEIGHT_FILES = {k: os.path.join(WEIGHT_DIR, f'{k}.pth') for k in BUILDERS}

# tuned on the validation split in the notebook (section 7)
TUNED = {
    'defect_a': dict(thresh=0.3, rel=0.3, min_area=0,   cls_thr=0.2),
    'defect_b': dict(thresh=0.2, rel=0.0, min_area=100, cls_thr=0.0),
    'defect_c': dict(thresh=0.5, rel=0.5, min_area=200, cls_thr=0.3),
    'defect_d': dict(thresh=0.4, rel=0.0, min_area=800, cls_thr=0.0),
}
FLIPS_FULL = [None, (-1,), (-2,), (-1, -2)]

st.set_page_config(page_title='SurfaceGuard AI', layout='wide')
torch.set_num_threads(max(1, os.cpu_count() or 1))


@st.cache_resource(show_spinner='Loading models...')
def load_models():
    models = {}
    for kind, path in WEIGHT_FILES.items():
        if not os.path.isfile(path):
            continue
        model = BUILDERS[kind]()
        model.load_state_dict(torch.load(path, map_location='cpu'))
        models[kind] = model.eval()
    return models


@torch.no_grad()
def predict(models, img_rgb, use_tta):
    """Equal-weight ensemble. Returns seg probs (4,H,W) and image-level probs (4,)."""
    x = torch.tensor(img_rgb.transpose(2, 0, 1) / 255.0, dtype=torch.float32).unsqueeze(0)
    flips = FLIPS_FULL if use_tta else [None]
    seg_sum, cls_sum, n = 0, 0, 0
    for model in models.values():
        for dims in flips:
            seg, cls = model(x if dims is None else x.flip(*dims))
            seg = torch.sigmoid(seg)
            seg_sum = seg_sum + (seg if dims is None else seg.flip(*dims))
            cls_sum = cls_sum + torch.sigmoid(cls)
            n += 1
    return (seg_sum / n)[0].numpy(), (cls_sum / n)[0].numpy()


def apply_rule(prob_map, cls_prob, p):
    """Same rule as make_rle() in the notebook, but returns the binary mask."""
    thr = p['thresh'] if p['rel'] == 0 else min(p['thresh'], p['rel'] * prob_map.max())
    mask = (prob_map >= thr).astype(np.uint8)
    if cls_prob >= p['cls_thr'] and mask.sum() >= max(p['min_area'], 1):
        return mask
    return np.zeros_like(mask)


def overlay(img, masks, alpha=0.5):
    out = img.astype(np.float32).copy()
    for name, m in masks.items():
        if m.any():
            out[m > 0] = (1 - alpha) * out[m > 0] + alpha * np.array(COLORS[name], dtype=np.float32)
    return out.astype(np.uint8)


# ----------------------------- UI -----------------------------
st.title('SurfaceGuard AI: steel-strip defect segmentation')
st.caption('Ensemble of 3 U-Net-style models (scratch U-Net, ResNet34 U-Net, DeepLabV3+ ResNet50). '
           'Upload a 128 x 800 strip image to find defect_a to defect_d.')

models = load_models()
if not models:
    st.error(f'No weight files found in `{WEIGHT_DIR}/`. Expected: ' + ', '.join(WEIGHT_FILES.values()))
    st.stop()

with st.sidebar:
    st.header('Settings')
    chosen = st.multiselect('Models in the ensemble', list(models), default=list(models))
    use_tta = st.checkbox('Flip test-time augmentation (4x slower, slightly more accurate)', value=False)
    use_tuned = st.checkbox('Use tuned per-defect settings', value=True)
    global_thr = st.slider('Probability threshold (when tuned settings are off)', 0.05, 0.95, 0.4, 0.05,
                           disabled=use_tuned)
    alpha = st.slider('Overlay opacity', 0.1, 0.9, 0.5, 0.1)
    if len(chosen) < len(models):
        st.warning('Tuned thresholds were calibrated for the full 3-model ensemble. '
                   'Results with fewer models may be off.')
    missing = [k for k in BUILDERS if k not in models]
    if missing:
        st.info('Weights missing for: ' + ', '.join(missing))

file = st.file_uploader('Strip image', type=['jpg', 'jpeg', 'png'])
if file is None:
    st.info('Upload an image to start.')
    st.stop()
if not chosen:
    st.warning('Select at least one model.')
    st.stop()

pil = Image.open(file).convert('RGB')
if pil.size != (W, H):
    st.warning(f'Image is {pil.size[0]} x {pil.size[1]}; the models expect {W} x {H}. It will be resized (shape gets distorted).')
img = cv2.resize(np.array(pil), (W, H), interpolation=cv2.INTER_AREA)

with st.spinner('Running the models...'):
    probs, cls = predict({k: models[k] for k in chosen}, img, use_tta)

masks = {}
for c, name in enumerate(DEFECTS):
    if use_tuned:
        masks[name] = apply_rule(probs[c], cls[c], TUNED[name])
    else:
        masks[name] = (probs[c] >= global_thr).astype(np.uint8)

st.subheader('Result')
st.image(img, caption='Input', use_container_width=True)
st.image(overlay(img, masks, alpha), caption='Predicted defects', use_container_width=True)

cols = st.columns(4)
for col, (c, name) in zip(cols, enumerate(DEFECTS)):
    found = bool(masks[name].any())
    r, g, b = COLORS[name]
    with col:
        st.markdown(f'<span style="color:rgb({r},{g},{b})">&#9632;</span> **{name}**', unsafe_allow_html=True)
        st.metric('Status', 'Detected' if found else 'Clean')
        st.write(f'Presence probability: {cls[c]:.2f}')
        st.write(f'Mask area: {int(masks[name].sum())} px ({100 * masks[name].mean():.2f}%)')

with st.expander('Probability maps'):
    for c, name in enumerate(DEFECTS):
        st.image((probs[c] * 255).astype(np.uint8), caption=name, use_container_width=True, clamp=True)
