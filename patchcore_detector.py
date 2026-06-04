"""
PatchCore Defect Detection Tool
================================
Engine valve cover assembly inspection.

Usage:
    # Just press Run in VS Code — paths are already set below.

    # Or from terminal:
    python -Xfrozen_modules=off main.py --images "./446,447" --good "./good image"
    python -Xfrozen_modules=off main.py --images "./446,447" --good "./good image" --skip_sort
    python -Xfrozen_modules=off main.py --images "./446,447" --good "./good image" --threshold 55.0

Detects:
    - Missing parts (bolts, seals, clips)
    - Wrong assembly position
    - Surface damage / scratches
    - Foreign objects
    - Blur / out-of-focus images

Requirements:
    pip install torch torchvision faiss-cpu opencv-python pillow "numpy<2" pandas scipy tqdm
"""

import os, gc, sys, json, shutil, argparse, logging
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import wide_resnet50_2
from PIL import Image
import faiss
import pandas as pd
import cv2
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

# ── Critical fix: must be set before any model use ────────────────────────────
torch.set_num_threads(1)
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"]      = "0"
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Default paths (used when pressing Run in VS Code) ─────────────────────────
BASE           = "/Users/harshalingawale/Downloads/vs code/image Detection"
DEFAULT_IMAGES = os.path.join(BASE, "446,447")
DEFAULT_GOOD   = os.path.join(BASE, "good image")

# ── Configuration ─────────────────────────────────────────────────────────────
FEATURE_SIZE      = 320       # resize for feature extraction
BLUR_THRESHOLD    = 80.0      # Laplacian variance below this = blurry
CORESET_SIZE      = 1500      # max memory bank vectors
RELOAD_EVERY      = 10        # reload model every N images (PyTorch 2.9 fix)
THRESHOLD_PCT     = 97        # percentile for anomaly threshold
CROP_TIMESTAMP    = True      # crop OSD timestamp bars from images
CROP_TOP_PX       = 30        # pixels to crop from top
CROP_BOTTOM_PX    = 30        # pixels to crop from bottom

WEIGHTS_URL = (
    "https://download.pytorch.org/models/wide_resnet50_2-9ba9bcbe.pth"
)

transform = transforms.Compose([
    transforms.Resize((FEATURE_SIZE, FEATURE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL
# ═══════════════════════════════════════════════════════════════════════════════

def load_model():
    log.info("Loading WideResNet-50-2...")
    m = wide_resnet50_2(weights=None).eval()
    sd = torch.hub.load_state_dict_from_url(
        WEIGHTS_URL, map_location="cpu", weights_only=True
    )
    m.load_state_dict(sd)
    m.eval()
    log.info("Model ready")
    return m


def register_hooks(model):
    fmaps = {}
    def make_hook(name):
        def h(_, __, out):
            fmaps[name] = out.detach()
        return h
    model.layer2.register_forward_hook(make_hook("layer2"))
    model.layer3.register_forward_hook(make_hook("layer3"))
    return fmaps


# ═══════════════════════════════════════════════════════════════════════════════
# IMAGE UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════

def crop_timestamps(img: Image.Image) -> Image.Image:
    if not CROP_TIMESTAMP:
        return img
    w, h = img.size
    return img.crop((0, CROP_TOP_PX, w, h - CROP_BOTTOM_PX))


def blur_score(img: Image.Image) -> float:
    gray = np.array(img.convert("L"))
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def load_image(path: str):
    try:
        img = Image.open(path).convert("RGB")
        img = crop_timestamps(img)
        display = img.copy()
        display.thumbnail((800, 800), Image.Resampling.LANCZOS)
        w, h = display.size
        s    = min(w, h)
        display = display.crop(((w-s)//2, (h-s)//2, (w+s)//2, (h+s)//2))
        display = display.resize((640, 640), Image.Resampling.LANCZOS)
        return {
            "pil":     img,
            "display": display,
            "size":    img.size,
            "blur":    blur_score(img),
        }
    except Exception as e:
        log.warning(f"Cannot load {path}: {e}")
        return None


def get_image_paths(folder: str):
    exts = (".png", ".jpg", ".jpeg", ".bmp", ".tiff")
    return [
        os.path.join(folder, f)
        for f in sorted(os.listdir(folder))
        if f.lower().endswith(exts)
    ]


# ═══════════════════════════════════════════════════════════════════════════════
# FEATURE EXTRACTION
# ═══════════════════════════════════════════════════════════════════════════════

def extract_features(img_pil: Image.Image, model, fmaps: dict):
    tensor = transform(img_pil).unsqueeze(0)
    with torch.no_grad():
        _ = model(tensor)

    fm2 = fmaps["layer2"].squeeze(0)
    fm3 = fmaps["layer3"].squeeze(0)

    H, W   = fm2.shape[1], fm2.shape[2]
    fm3_up = nn.functional.interpolate(
        fm3.unsqueeze(0), size=(H, W), mode="bilinear", align_corners=False
    ).squeeze(0)

    combined = torch.cat([fm2, fm3_up], dim=0)
    patches  = combined.permute(1, 2, 0).reshape(-1, combined.shape[0])
    glob     = nn.AdaptiveAvgPool2d(1)(combined.unsqueeze(0)).squeeze()
    glob_exp = glob.unsqueeze(0).repeat(H * W, 1)
    feats    = torch.cat([patches, glob_exp], dim=1).numpy()

    del fm2, fm3, fm3_up, combined, patches, glob, glob_exp
    gc.collect()

    return feats.astype(np.float32), (H, W)


# ═══════════════════════════════════════════════════════════════════════════════
# AUTO-SORT  (blur detection only)
# ═══════════════════════════════════════════════════════════════════════════════

def auto_sort_images(image_folder: str, output_dir: str):
    log.info("=" * 60)
    log.info("STEP 1: Scanning test images for blur")
    log.info("=" * 60)

    blur_dir = os.path.join(output_dir, "blur")
    os.makedirs(blur_dir, exist_ok=True)

    files = get_image_paths(image_folder)
    if not files:
        log.error(f"No images found in {image_folder}")
        sys.exit(1)

    blur_scores  = []
    blurry_files = []

    for path in tqdm(files, desc="Scanning for blur"):
        data = load_image(path)
        if data is None:
            continue
        fname = os.path.basename(path)
        b     = data["blur"]
        blur_scores.append((fname, b))

        if b < BLUR_THRESHOLD:
            shutil.copy2(path, os.path.join(blur_dir, fname))
            blurry_files.append(fname)
            log.info(f"  BLUR  {fname:<40} score={b:.1f}")

    log.info("-" * 60)
    log.info(f"Total test images: {len(files)}")
    log.info(f"Blurry (flagged):  {len(blurry_files)}")
    log.info(f"Clear (will run):  {len(files) - len(blurry_files)}")

    pd.DataFrame(blur_scores, columns=["file", "blur_score"]) \
      .sort_values("blur_score") \
      .to_csv(os.path.join(output_dir, "blur_scores.csv"), index=False)

    return blurry_files


# ═══════════════════════════════════════════════════════════════════════════════
# MEMORY BANK
# ═══════════════════════════════════════════════════════════════════════════════

def build_memory_bank(good_folder: str, output_dir: str):
    log.info("=" * 60)
    log.info("STEP 2: Building memory bank from good images")
    log.info(f"        Source: {good_folder}")
    log.info("=" * 60)

    good_paths = get_image_paths(good_folder)
    if not good_paths:
        log.error(f"No images found in good folder: {good_folder}")
        sys.exit(1)

    log.info(f"Found {len(good_paths)} good reference images")

    all_feats = []
    model     = load_model()
    fmaps     = register_hooks(model)

    for i, path in enumerate(tqdm(good_paths, desc="Extracting features")):
        if i > 0 and i % RELOAD_EVERY == 0:
            log.info(f"  Reloading model at image {i} (PyTorch 2.9 fix)...")
            del model
            gc.collect()
            model = load_model()
            fmaps = register_hooks(model)

        data = load_image(path)
        if data is None:
            continue

        feats, _ = extract_features(data["pil"], model, fmaps)
        all_feats.append(feats)
        del data
        gc.collect()

    if not all_feats:
        log.error("No features extracted from good images!")
        sys.exit(1)

    raw_bank = np.vstack(all_feats).astype(np.float32)
    raw_bank = np.nan_to_num(raw_bank)
    log.info(f"Raw bank: {raw_bank.shape}  mem={raw_bank.nbytes/1e6:.1f} MB")

    N = raw_bank.shape[0]
    if N > CORESET_SIZE:
        idx     = np.random.default_rng(42).choice(N, CORESET_SIZE, replace=False)
        membank = np.ascontiguousarray(raw_bank[idx])
        log.info(f"Coreset: {CORESET_SIZE} / {N} vectors sampled")
    else:
        membank = raw_bank
        log.info(f"Coreset: keeping all {N} vectors")

    del raw_bank, all_feats
    gc.collect()

    index = faiss.IndexFlatL2(membank.shape[1])
    index.add(membank)
    log.info(f"FAISS index ready: {index.ntotal:,} vectors  dim={membank.shape[1]}")

    return index, model, fmaps, good_paths


# ═══════════════════════════════════════════════════════════════════════════════
# THRESHOLD CALIBRATION
# ═══════════════════════════════════════════════════════════════════════════════

def calibrate_threshold(good_paths, faiss_index, model, fmaps):
    log.info("=" * 60)
    log.info("STEP 3: Calibrating threshold from good images")
    log.info("=" * 60)

    # Fresh model reload before calibration (PyTorch 2.9 fix)
    del model
    gc.collect()
    model = load_model()
    fmaps = register_hooks(model)

    scores = []
    for i, path in enumerate(tqdm(good_paths, desc="Calibrating")):
        if i > 0 and i % RELOAD_EVERY == 0:
            del model
            gc.collect()
            model = load_model()
            fmaps = register_hooks(model)

        data = load_image(path)
        if data is None:
            continue

        feats, _ = extract_features(data["pil"], model, fmaps)
        feats     = np.ascontiguousarray(feats, dtype=np.float32)
        d, _      = faiss_index.search(feats, 1)
        scores.append(float(np.sqrt(np.clip(d, 0, None)).max()))

        del data, feats, d
        gc.collect()

    scores = np.array(scores)
    thresh = float(np.percentile(scores, THRESHOLD_PCT))

    log.info(f"Good image scores: min={scores.min():.4f}  "
             f"max={scores.max():.4f}  mean={scores.mean():.4f}")
    log.info(f"Threshold ({THRESHOLD_PCT}th pct): {thresh:.4f}")

    return thresh, model, fmaps


# ═══════════════════════════════════════════════════════════════════════════════
# DEFECT ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

def analyse_defects(amap_norm, score, thresh, blur):
    H, W = amap_norm.shape
    hot  = (amap_norm > 0.6).astype(np.uint8)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        hot, connectivity=8)

    top_band    = H * 0.25
    bottom_band = H * 0.75
    left_band   = W * 0.25
    right_band  = W * 0.75

    foreign_object = False
    missing_part   = False
    wrong_position = False
    surface_damage = False

    for lbl in range(1, num_labels):
        area = stats[lbl, cv2.CC_STAT_AREA]
        cx   = centroids[lbl][0]
        cy   = centroids[lbl][1]

        if area > (H * W * 0.005):
            foreign_object = True
        if area < (H * W * 0.001) and num_labels > 5:
            surface_damage = True

        in_corner = ((cx < left_band or cx > right_band) and
                     (cy < top_band  or cy > bottom_band))
        if in_corner and area > (H * W * 0.002):
            missing_part = True

        in_centre = (left_band < cx < right_band and
                     top_band  < cy < bottom_band)
        if in_centre and area > (H * W * 0.008):
            wrong_position = True

    is_blur   = blur < BLUR_THRESHOLD
    is_defect = score > thresh

    defects = []
    if is_blur:
        defects.append("blur")
    if is_defect:
        if foreign_object:  defects.append("foreign_object")
        if missing_part:    defects.append("missing_part")
        if wrong_position:  defects.append("wrong_position")
        if surface_damage:  defects.append("surface_damage")
        if not defects:     defects.append("anomaly")

    return {
        "defects":      defects,
        "is_defective": is_defect or is_blur,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# HEATMAP
# ═══════════════════════════════════════════════════════════════════════════════

def make_heatmap(feats, faiss_index, H, W, display_size):
    feats    = np.ascontiguousarray(feats, dtype=np.float32)
    d, _     = faiss_index.search(feats, 1)
    dist     = np.sqrt(np.clip(d[:, 0], 0, None))
    amap     = dist.reshape(H, W)

    p95  = np.percentile(amap, 95)
    amap = np.clip(amap - p95, 0, None)
    if amap.max() > 0:
        amap /= amap.max()

    dw, dh   = display_size
    amap_up  = cv2.resize(amap, (dw, dh), interpolation=cv2.INTER_CUBIC)
    heat_u8  = (amap_up * 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)

    return amap_up, heat_bgr


def make_overlay(display_img_np, heat_bgr):
    disp_bgr = cv2.cvtColor(display_img_np, cv2.COLOR_RGB2BGR)
    if disp_bgr.shape != heat_bgr.shape:
        heat_bgr = cv2.resize(heat_bgr,
                              (disp_bgr.shape[1], disp_bgr.shape[0]))
    return cv2.addWeighted(disp_bgr, 0.55, heat_bgr, 0.45, 0)


# ═══════════════════════════════════════════════════════════════════════════════
# INFERENCE
# ═══════════════════════════════════════════════════════════════════════════════

def run_inference(test_folder, faiss_index, thresh, output_dir, blurry_files):
    log.info("=" * 60)
    log.info("STEP 4: Running inference on test images")
    log.info("=" * 60)

    heat_dir    = os.path.join(output_dir, "heatmaps")
    overlay_dir = os.path.join(output_dir, "overlays")
    def_dir     = os.path.join(output_dir, "defective_flagged")
    ok_dir      = os.path.join(output_dir, "ok_flagged")
    for d in [heat_dir, overlay_dir, def_dir, ok_dir]:
        os.makedirs(d, exist_ok=True)

    test_paths = get_image_paths(test_folder)
    if not test_paths:
        log.error(f"No test images found in {test_folder}")
        sys.exit(1)

    log.info(f"Test images to inspect: {len(test_paths)}")

    model   = load_model()
    fmaps   = register_hooks(model)
    results = []

    for i, path in enumerate(tqdm(test_paths, desc="Inspecting")):
        if i > 0 and i % RELOAD_EVERY == 0:
            del model
            gc.collect()
            model = load_model()
            fmaps = register_hooks(model)

        fname = os.path.basename(path)
        stem  = os.path.splitext(fname)[0]

        # Already flagged as blurry — skip feature extraction
        if fname in blurry_files:
            results.append({
                "file":          fname,
                "anomaly_score": 0.0,
                "blur_score":    0.0,
                "label":         "DEFECTIVE",
                "defects":       "blur",
                "threshold":     round(thresh, 4),
                "heatmap":       "",
                "overlay":       "",
            })
            shutil.copy2(path, os.path.join(def_dir, fname))
            log.info(f"  BLUR    {fname}")
            continue

        data = load_image(path)
        if data is None:
            continue

        disp          = np.array(data["display"])
        dw, dh        = disp.shape[1], disp.shape[0]
        feats, (H, W) = extract_features(data["pil"], model, fmaps)

        # Anomaly score
        feats_f32 = np.ascontiguousarray(feats, dtype=np.float32)
        d, _      = faiss_index.search(feats_f32, 1)
        score     = float(np.sqrt(np.clip(d, 0, None)).max())

        # Heatmap + overlay
        amap_norm, heat_bgr = make_heatmap(feats, faiss_index, H, W, (dw, dh))
        overlay             = make_overlay(disp, heat_bgr)

        # Defect category analysis
        analysis = analyse_defects(amap_norm, score, thresh, data["blur"])

        # Save visuals
        cv2.imwrite(os.path.join(heat_dir,    f"{stem}_heat.jpg"),    heat_bgr)
        cv2.imwrite(os.path.join(overlay_dir, f"{stem}_overlay.jpg"), overlay)

        dst_dir = def_dir if analysis["is_defective"] else ok_dir
        shutil.copy2(path, os.path.join(dst_dir, fname))

        results.append({
            "file":          fname,
            "anomaly_score": round(score, 4),
            "blur_score":    round(data["blur"], 1),
            "label":         "DEFECTIVE" if analysis["is_defective"] else "OK",
            "defects":       ", ".join(analysis["defects"]),
            "threshold":     round(thresh, 4),
            "heatmap":       os.path.join(heat_dir,    f"{stem}_heat.jpg"),
            "overlay":       os.path.join(overlay_dir, f"{stem}_overlay.jpg"),
        })

        status     = "DEFECT" if analysis["is_defective"] else "OK    "
        defect_str = ", ".join(analysis["defects"]) if analysis["defects"] else "—"
        log.info(f"  {status}  {fname:<40} score={score:.4f}  [{defect_str}]")

        del data, feats, amap_norm, heat_bgr, overlay, d
        gc.collect()

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# REPORTS
# ═══════════════════════════════════════════════════════════════════════════════

def save_csv(results, output_dir):
    out = os.path.join(output_dir, "results.csv")
    pd.DataFrame(results).to_csv(out, index=False)
    log.info(f"CSV saved: {out}")
    return out


def save_html_report(results, output_dir, thresh):
    df     = pd.DataFrame(results)
    total  = len(df)
    n_def  = (df["label"] == "DEFECTIVE").sum()
    n_ok   = (df["label"] == "OK").sum()
    n_blur = df["defects"].str.contains("blur", na=False).sum()

    rows = ""
    for _, r in df.sort_values("anomaly_score", ascending=False).iterrows():
        color  = "#dc3545" if r["label"] == "DEFECTIVE" else "#28a745"
        rows  += f"""
        <tr>
            <td>{r['file']}</td>
            <td style="font-weight:bold;color:{color}">{r['label']}</td>
            <td>{r['anomaly_score']:.4f}</td>
            <td>{r['blur_score']}</td>
            <td>{r['defects'] or '—'}</td>
        </tr>"""

    cards = ""
    for _, r in df[df["label"] == "DEFECTIVE"] \
                  .sort_values("anomaly_score", ascending=False).iterrows():
        rel     = os.path.relpath(r["overlay"], output_dir) \
                  if r["overlay"] and os.path.exists(r["overlay"]) else ""
        img_tag = (
            f'<img src="{rel}" style="width:100%;height:180px;object-fit:cover;">'
            if rel else
            '<div style="height:180px;background:#eee;display:flex;'
            'align-items:center;justify-content:center;">No image</div>'
        )
        cards += f"""
        <div style="border:1px solid #ddd;border-left:4px solid #dc3545;
                    border-radius:8px;overflow:hidden;margin-bottom:16px;">
            {img_tag}
            <div style="padding:12px">
                <strong>{r['file']}</strong><br>
                Score: <strong>{r['anomaly_score']:.4f}</strong><br>
                Defects: {r['defects'] or '—'}
            </div>
        </div>"""

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Inspection Report</title>
<style>
  body{{font-family:Arial,sans-serif;margin:0;background:#f5f5f5;color:#333}}
  .wrap{{max-width:1200px;margin:0 auto;padding:30px}}
  .header{{background:linear-gradient(135deg,#1a1a2e,#16213e);
           color:white;padding:24px;border-radius:10px;margin-bottom:24px}}
  .stats{{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin-bottom:24px}}
  .stat{{background:white;padding:20px;border-radius:8px;
         box-shadow:0 1px 4px rgba(0,0,0,.08);border-left:4px solid #007bff}}
  .stat h3{{margin:0 0 8px;font-size:13px;color:#666;font-weight:400}}
  .stat p{{margin:0;font-size:28px;font-weight:700}}
  .section{{background:white;padding:24px;border-radius:8px;
            box-shadow:0 1px 4px rgba(0,0,0,.08);margin-bottom:24px}}
  table{{width:100%;border-collapse:collapse}}
  th{{background:#343a40;color:white;padding:10px 14px;text-align:left;font-size:13px}}
  td{{padding:10px 14px;border-bottom:1px solid #eee;font-size:13px}}
  tr:hover td{{background:#f8f9fa}}
  .cards{{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:16px}}
  .meta{{font-size:12px;color:#888;margin-top:4px}}
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <h1 style="margin:0 0 6px">Valve Cover Assembly — Inspection Report</h1>
    <p style="margin:0;opacity:.75">
      Generated {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
      &nbsp;|&nbsp; Threshold: {thresh:.4f}
    </p>
  </div>

  <div class="stats">
    <div class="stat">
      <h3>Total inspected</h3><p>{total}</p>
    </div>
    <div class="stat" style="border-color:#dc3545">
      <h3>Defective</h3><p style="color:#dc3545">{n_def}</p>
    </div>
    <div class="stat" style="border-color:#28a745">
      <h3>OK</h3><p style="color:#28a745">{n_ok}</p>
    </div>
    <div class="stat" style="border-color:#fd7e14">
      <h3>Blurry</h3><p style="color:#fd7e14">{n_blur}</p>
    </div>
  </div>

  <div class="section">
    <h2 style="margin:0 0 16px">Defective images</h2>
    <div class="cards">
      {cards if cards else
       '<p style="color:#888">No defective images detected.</p>'}
    </div>
  </div>

  <div class="section">
    <h2 style="margin:0 0 16px">All results</h2>
    <table>
      <thead><tr>
        <th>File</th><th>Label</th><th>Anomaly score</th>
        <th>Blur score</th><th>Defect types</th>
      </tr></thead>
      <tbody>{rows}</tbody>
    </table>
  </div>

  <div class="section">
    <h2 style="margin:0 0 12px">Analysis details</h2>
    <p class="meta">Model: WideResNet-50-2 — layer2 + layer3 (1536-dim features)</p>
    <p class="meta">Coreset: FAISS random sampling ({CORESET_SIZE} vectors)</p>
    <p class="meta">Threshold: {THRESHOLD_PCT}th percentile of good image scores = {thresh:.4f}</p>
    <p class="meta">Blur threshold: Laplacian variance &lt; {BLUR_THRESHOLD}</p>
    <p class="meta">PyTorch fix: set_num_threads(1) + model reload every {RELOAD_EVERY} images</p>
  </div>
</div>
</body>
</html>"""

    out = os.path.join(output_dir, "report.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    log.info(f"HTML report: {out}")
    return out


def print_summary(results, thresh, output_dir):
    df    = pd.DataFrame(results)
    n_def = (df["label"] == "DEFECTIVE").sum()
    n_ok  = (df["label"] == "OK").sum()

    print()
    print("=" * 60)
    print("  INSPECTION COMPLETE")
    print("=" * 60)
    print(f"  Total images:   {len(df)}")
    print(f"  DEFECTIVE:      {n_def}  ({n_def/len(df)*100:.1f}%)")
    print(f"  OK:             {n_ok}  ({n_ok/len(df)*100:.1f}%)")
    print(f"  Threshold used: {thresh:.4f}")
    print()
    print("  Output files:")
    print(f"    {os.path.join(output_dir, 'report.html')}   <- open in browser")
    print(f"    {os.path.join(output_dir, 'results.csv')}")
    print(f"    {os.path.join(output_dir, 'heatmaps/')}")
    print(f"    {os.path.join(output_dir, 'overlays/')}")
    print(f"    {os.path.join(output_dir, 'defective_flagged/')}")
    print("=" * 60)

    if n_def > 0:
        print("\n  Top defective images:")
        for _, r in df[df["label"] == "DEFECTIVE"] \
                      .nlargest(5, "anomaly_score").iterrows():
            print(f"    {r['file']:<40} score={r['anomaly_score']:.4f}"
                  f"  [{r['defects']}]")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="PatchCore defect detection for valve cover assemblies"
    )
    parser.add_argument("--images",    default=None,
                        help="Folder with test images to inspect")
    parser.add_argument("--good",      default=None,
                        help="Folder with known-good reference images")
    parser.add_argument("--output",    default=None,
                        help="Output folder (default: <images>/patchcore_output)")
    parser.add_argument("--skip_sort", action="store_true",
                        help="Skip blur-scan step")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Override anomaly threshold (default: auto)")
    args = parser.parse_args()

    # ── Use defaults when no arguments given (VS Code Run button) ─────────────
    image_folder = os.path.abspath(args.images or DEFAULT_IMAGES)
    good_folder  = os.path.abspath(args.good   or DEFAULT_GOOD)
    output_dir   = args.output or os.path.join(image_folder, "patchcore_output")
    os.makedirs(output_dir, exist_ok=True)

    log.info(f"Test images:   {image_folder}")
    log.info(f"Good images:   {good_folder}")
    log.info(f"Output folder: {output_dir}")

    # Validate folders exist
    for label, folder in [("--images", image_folder), ("--good", good_folder)]:
        if not os.path.isdir(folder):
            log.error(f"Folder not found ({label}): {folder}")
            sys.exit(1)

    # Step 1 — blur scan
    blurry_files = []
    if not args.skip_sort:
        blurry_files = auto_sort_images(image_folder, output_dir)

    # Step 2 — memory bank from good images
    faiss_index, model, fmaps, good_paths = build_memory_bank(
        good_folder, output_dir)

    # Step 3 — threshold calibration
    if args.threshold:
        thresh = args.threshold
        log.info(f"Using manual threshold: {thresh}")
        del model
        gc.collect()
    else:
        thresh, model, fmaps = calibrate_threshold(
            good_paths, faiss_index, model, fmaps)

    # Save config
    with open(os.path.join(output_dir, "config.json"), "w") as f:
        json.dump({
            "test_images":    image_folder,
            "good_images":    good_folder,
            "threshold":      thresh,
            "coreset_size":   CORESET_SIZE,
            "feature_size":   FEATURE_SIZE,
            "blur_threshold": BLUR_THRESHOLD,
            "n_good":         len(good_paths),
        }, f, indent=2)

    # Step 4 — inference
    results = run_inference(
        image_folder, faiss_index, thresh, output_dir, blurry_files)

    # Step 5 — reports
    if results:
        save_csv(results, output_dir)
        save_html_report(results, output_dir, thresh)
        print_summary(results, thresh, output_dir)
        # Auto-open report in browser
        os.system(f'open "{os.path.join(output_dir, "report.html")}"')
    else:
        log.error("No results generated.")


if __name__ == "__main__":
    main()