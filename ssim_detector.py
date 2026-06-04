"""
SSIM Defect Detection Tool
===========================
Classical computer vision approach using Structural Similarity Index.
Works well with small datasets (even 5-10 reference images).

Usage:
    python ssim_tool.py
    python ssim_tool.py --images "./446,447" --good "./good_sharp"
    python ssim_tool.py --images "./446,447" --good "./good_sharp" --threshold 0.85

How it works:
    1. Build a median "template" image from all good reference images
    2. For each test image: align it to the template (handles camera shifts)
    3. Compute SSIM between aligned image and template
    4. Highlight regions with low SSIM as defects
    5. Apply blur detection on top

Requirements:
    pip install opencv-python pillow numpy pandas scikit-image tqdm
"""

import os, sys, shutil, argparse, logging
import numpy as np
import cv2
from PIL import Image
import pandas as pd
from tqdm import tqdm
from skimage.metrics import structural_similarity as ssim
import warnings
warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Default paths ──────────────────────────────────────────────────────────────
BASE           = "/Users/harshalingawale/Downloads/vs code/image Detection"
DEFAULT_IMAGES = os.path.join(BASE, "446,447")
DEFAULT_GOOD   = os.path.join(BASE, "good_sharp")

# ── Configuration ──────────────────────────────────────────────────────────────
WORK_SIZE       = (640, 360)    # resize for processing (keeps aspect ratio of 16:9)
BLUR_THRESHOLD  = 80.0          # Laplacian variance below this = blurry
SSIM_THRESHOLD  = 0.80          # SSIM below this = defective (0-1, higher = stricter)
CROP_TOP_PX     = 30            # crop OSD timestamp from top
CROP_BOTTOM_PX  = 30            # crop OSD timestamp from bottom


# ═══════════════════════════════════════════════════════════════════════════════
# IMAGE UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════

def get_image_paths(folder: str):
    exts = (".png", ".jpg", ".jpeg", ".bmp", ".tiff")
    return [
        os.path.join(folder, f)
        for f in sorted(os.listdir(folder))
        if f.lower().endswith(exts)
    ]


def load_and_preprocess(path: str):
    """Load image, crop timestamps, resize for processing."""
    try:
        img = Image.open(path).convert("RGB")
        w, h = img.size
        # Crop timestamp OSD bars
        img = img.crop((0, CROP_TOP_PX, w, h - CROP_BOTTOM_PX))
        # Resize to work size
        img = img.resize(WORK_SIZE, Image.Resampling.LANCZOS)
        arr = np.array(img)
        return arr
    except Exception as e:
        log.warning(f"Cannot load {path}: {e}")
        return None


def compute_blur(path: str) -> float:
    """Laplacian variance blur score."""
    try:
        img  = Image.open(path).convert("L")
        w, h = img.size
        img  = img.crop((0, CROP_TOP_PX, w, h - CROP_BOTTOM_PX))
        arr  = np.array(img)
        return float(cv2.Laplacian(arr, cv2.CV_64F).var())
    except:
        return 999.0


# ═══════════════════════════════════════════════════════════════════════════════
# TEMPLATE BUILDING
# ═══════════════════════════════════════════════════════════════════════════════

def build_template(good_paths: list):
    """
    Build a median template image from all good reference images.

    Median is better than mean here because:
    - It ignores outlier pixels (slight lighting variations, dust)
    - Produces a clean "ideal" reference image
    - Robust to 1-2 slightly different images in the good set
    """
    log.info("=" * 60)
    log.info("STEP 1: Building reference template from good images")
    log.info("=" * 60)

    stack = []
    for path in tqdm(good_paths, desc="Loading good images"):
        arr = load_and_preprocess(path)
        if arr is not None:
            stack.append(arr)

    if not stack:
        log.error("No good images loaded!")
        sys.exit(1)

    # Pixel-wise median across all good images
    stack_arr = np.stack(stack, axis=0).astype(np.float32)
    template  = np.median(stack_arr, axis=0).astype(np.uint8)

    log.info(f"Template built from {len(stack)} good images")
    log.info(f"Template shape: {template.shape}")

    return template, stack


def build_std_map(stack: list):
    """
    Build per-pixel standard deviation map from good images.
    High std pixels = naturally variable regions (ignore these in scoring).
    Low std pixels  = should always look the same (flag anomalies here).
    """
    stack_arr = np.stack(stack, axis=0).astype(np.float32)
    std_map   = np.std(stack_arr, axis=0).mean(axis=2)  # [H, W]

    # Normalise to 0-1
    std_map = (std_map - std_map.min()) / (std_map.max() - std_map.min() + 1e-8)

    return std_map


# ═══════════════════════════════════════════════════════════════════════════════
# IMAGE ALIGNMENT
# ═══════════════════════════════════════════════════════════════════════════════

def align_image(img_arr: np.ndarray, template: np.ndarray) -> np.ndarray:
    """
    Align test image to template using ORB feature matching + homography.
    Handles slight camera shifts, rotations, zoom differences between shots.

    Falls back to the original image if alignment fails.
    """
    gray_img  = cv2.cvtColor(img_arr,  cv2.COLOR_RGB2GRAY)
    gray_tmpl = cv2.cvtColor(template, cv2.COLOR_RGB2GRAY)

    try:
        # ORB feature detector
        orb      = cv2.ORB_create(nfeatures=1000)
        kp1, d1  = orb.detectAndCompute(gray_img,  None)
        kp2, d2  = orb.detectAndCompute(gray_tmpl, None)

        if d1 is None or d2 is None or len(kp1) < 10 or len(kp2) < 10:
            return img_arr

        # Match features
        matcher  = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches  = matcher.match(d1, d2)
        matches  = sorted(matches, key=lambda x: x.distance)

        if len(matches) < 10:
            return img_arr

        # Use top 50% of matches
        good_matches = matches[:len(matches)//2]

        src_pts = np.float32(
            [kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32(
            [kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

        # Find homography
        H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

        if H is None:
            return img_arr

        # Warp image to align with template
        h, w = template.shape[:2]
        aligned = cv2.warpPerspective(img_arr, H, (w, h))

        return aligned

    except Exception as e:
        log.debug(f"Alignment failed: {e} — using original")
        return img_arr


# ═══════════════════════════════════════════════════════════════════════════════
# SSIM ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

def compute_ssim_map(img_arr: np.ndarray, template: np.ndarray):
    """
    Compute per-pixel SSIM map between test image and template.

    Returns:
        score    : float  overall SSIM score (0-1, higher = more similar)
        diff_map : np.ndarray [H, W]  per-pixel difference (0-1, higher = more different)
    """
    gray_img  = cv2.cvtColor(img_arr,  cv2.COLOR_RGB2GRAY)
    gray_tmpl = cv2.cvtColor(template, cv2.COLOR_RGB2GRAY)

    score, ssim_map = ssim(
        gray_tmpl, gray_img,
        full=True,
        win_size=11,
        data_range=255
    )

    # Invert so high values = high difference (anomaly)
    diff_map = 1.0 - ssim_map
    diff_map = np.clip(diff_map, 0, 1)

    return score, diff_map


def make_heatmap(diff_map: np.ndarray, std_map: np.ndarray):
    """
    Convert diff map to coloured heatmap.
    Suppress naturally variable regions using std_map.
    """
    # Suppress variable regions (reflections, glare etc)
    suppressed = diff_map * (1.0 - std_map * 0.5)

    # Enhance contrast
    p95 = np.percentile(suppressed, 95)
    enhanced = np.clip(suppressed / (p95 + 1e-8), 0, 1)

    heat_u8  = (enhanced * 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)

    return heat_bgr, enhanced


def make_overlay(img_arr: np.ndarray, heat_bgr: np.ndarray, alpha=0.45):
    """Blend heatmap over original image."""
    img_bgr = cv2.cvtColor(img_arr, cv2.COLOR_RGB2BGR)
    if img_bgr.shape != heat_bgr.shape:
        heat_bgr = cv2.resize(heat_bgr, (img_bgr.shape[1], img_bgr.shape[0]))
    return cv2.addWeighted(img_bgr, 1 - alpha, heat_bgr, alpha, 0)


# ═══════════════════════════════════════════════════════════════════════════════
# DEFECT CLASSIFICATION
# ═══════════════════════════════════════════════════════════════════════════════

def classify_defects(enhanced_map: np.ndarray, ssim_score: float,
                     blur: float, threshold: float):
    """
    Classify defect type based on anomaly map region analysis.
    """
    H, W  = enhanced_map.shape
    hot   = (enhanced_map > 0.5).astype(np.uint8)

    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(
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

        if area > (H * W * 0.03):
            foreign_object = True
        if area < (H * W * 0.005) and num_labels > 8:
            surface_damage = True

        in_corner = ((cx < left_band or cx > right_band) and
                     (cy < top_band  or cy > bottom_band))
        if in_corner and area > (H * W * 0.01):
            missing_part = True

        in_centre = (left_band < cx < right_band and
                     top_band  < cy < bottom_band)
        if in_centre and area > (H * W * 0.02):
            wrong_position = True

    is_blur   = blur < BLUR_THRESHOLD
    is_defect = ssim_score < threshold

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
# MAIN PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

def run(image_folder, good_folder, output_dir, threshold, skip_blur):

    os.makedirs(output_dir, exist_ok=True)

    # ── Load good images and build template ────────────────────────────────────
    good_paths = get_image_paths(good_folder)
    if not good_paths:
        log.error(f"No images in good folder: {good_folder}")
        sys.exit(1)

    log.info(f"Good reference images: {len(good_paths)}")

    template, good_stack = build_template(good_paths)
    std_map              = build_std_map(good_stack)

    # Save template for inspection
    tmpl_path = os.path.join(output_dir, "template.jpg")
    cv2.imwrite(tmpl_path, cv2.cvtColor(template, cv2.COLOR_RGB2BGR))
    log.info(f"Template saved: {tmpl_path}")

    # ── Auto-calibrate threshold from good images ──────────────────────────────
    if threshold is None:
        log.info("=" * 60)
        log.info("STEP 2: Calibrating SSIM threshold from good images")
        log.info("=" * 60)

        good_scores = []
        for path in tqdm(good_paths, desc="Calibrating"):
            arr     = load_and_preprocess(path)
            if arr is None:
                continue
            aligned = align_image(arr, template)
            score, _ = compute_ssim_map(aligned, template)
            good_scores.append(score)
            log.info(f"  {os.path.basename(path):<30} SSIM={score:.4f}")

        good_scores = np.array(good_scores)
        # Threshold = 3rd percentile of good scores (99% of good images pass)
        threshold   = float(np.percentile(good_scores, 3))

        log.info(f"Good SSIM scores: min={good_scores.min():.4f}  "
                 f"max={good_scores.max():.4f}  mean={good_scores.mean():.4f}")
        log.info(f"Auto threshold (3rd pct): {threshold:.4f}")
    else:
        log.info(f"Using manual threshold: {threshold:.4f}")

    # ── Run inference ──────────────────────────────────────────────────────────
    log.info("=" * 60)
    log.info("STEP 3: Inspecting test images")
    log.info("=" * 60)

    heat_dir    = os.path.join(output_dir, "ssim_heatmaps")
    overlay_dir = os.path.join(output_dir, "ssim_overlays")
    def_dir     = os.path.join(output_dir, "ssim_defective")
    ok_dir      = os.path.join(output_dir, "ssim_ok")
    diff_dir    = os.path.join(output_dir, "ssim_diff")
    for d in [heat_dir, overlay_dir, def_dir, ok_dir, diff_dir]:
        os.makedirs(d, exist_ok=True)

    test_paths = get_image_paths(image_folder)
    log.info(f"Test images: {len(test_paths)}")

    results = []

    for path in tqdm(test_paths, desc="Inspecting"):
        fname = os.path.basename(path)
        stem  = os.path.splitext(fname)[0]
        blur  = compute_blur(path)

        # Blurry — skip SSIM
        if blur < BLUR_THRESHOLD and not skip_blur:
            results.append({
                "file":       fname,
                "ssim_score": 1.0,
                "blur_score": round(blur, 1),
                "label":      "DEFECTIVE",
                "defects":    "blur",
                "threshold":  round(threshold, 4),
                "heatmap":    "",
                "overlay":    "",
            })
            shutil.copy2(path, os.path.join(def_dir, fname))
            log.info(f"  BLUR    {fname:<40} blur={blur:.0f}")
            continue

        arr = load_and_preprocess(path)
        if arr is None:
            continue

        # Align to template
        aligned = align_image(arr, template)

        # SSIM map
        score, diff_map = compute_ssim_map(aligned, template)

        # Heatmap
        heat_bgr, enhanced = make_heatmap(diff_map, std_map)
        overlay            = make_overlay(aligned, heat_bgr)

        # Save diff image (grayscale, shows exactly what changed)
        diff_u8 = (diff_map * 255).astype(np.uint8)
        diff_colored = cv2.applyColorMap(diff_u8, cv2.COLORMAP_MAGMA)
        cv2.imwrite(os.path.join(diff_dir, f"{stem}_diff.jpg"), diff_colored)

        # Defect classification
        analysis = classify_defects(enhanced, score, blur, threshold)

        # Save visuals
        cv2.imwrite(os.path.join(heat_dir,    f"{stem}_heat.jpg"), heat_bgr)
        cv2.imwrite(os.path.join(overlay_dir, f"{stem}_overlay.jpg"), overlay)

        dst_dir = def_dir if analysis["is_defective"] else ok_dir
        shutil.copy2(path, os.path.join(dst_dir, fname))

        results.append({
            "file":       fname,
            "ssim_score": round(score, 4),
            "blur_score": round(blur, 1),
            "label":      "DEFECTIVE" if analysis["is_defective"] else "OK",
            "defects":    ", ".join(analysis["defects"]),
            "threshold":  round(threshold, 4),
            "heatmap":    os.path.join(heat_dir,    f"{stem}_heat.jpg"),
            "overlay":    os.path.join(overlay_dir, f"{stem}_overlay.jpg"),
        })

        status     = "DEFECT" if analysis["is_defective"] else "OK    "
        defect_str = ", ".join(analysis["defects"]) if analysis["defects"] else "—"
        log.info(f"  {status}  {fname:<40} SSIM={score:.4f}  [{defect_str}]")

    return results, threshold, tmpl_path


# ═══════════════════════════════════════════════════════════════════════════════
# REPORTS
# ═══════════════════════════════════════════════════════════════════════════════

def save_csv(results, output_dir):
    out = os.path.join(output_dir, "ssim_results.csv")
    pd.DataFrame(results).to_csv(out, index=False)
    log.info(f"CSV: {out}")
    return out


def save_html(results, output_dir, threshold, tmpl_path):
    df    = pd.DataFrame(results)
    total = len(df)
    n_def = (df["label"] == "DEFECTIVE").sum()
    n_ok  = (df["label"] == "OK").sum()
    n_blur = df["defects"].str.contains("blur", na=False).sum()

    tmpl_rel = os.path.relpath(tmpl_path, output_dir)

    rows = ""
    for _, r in df.sort_values("ssim_score").iterrows():
        color = "#dc3545" if r["label"] == "DEFECTIVE" else "#28a745"
        rows += f"""
        <tr>
            <td>{r['file']}</td>
            <td style="font-weight:bold;color:{color}">{r['label']}</td>
            <td>{r['ssim_score']:.4f}</td>
            <td>{r['blur_score']}</td>
            <td>{r['defects'] or '—'}</td>
        </tr>"""

    cards = ""
    for _, r in df[df["label"] == "DEFECTIVE"] \
                  .sort_values("ssim_score").iterrows():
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
                SSIM Score: <strong>{r['ssim_score']:.4f}</strong>
                <span style="color:#888;font-size:11px">
                  (threshold: {r['threshold']:.4f})</span><br>
                Defects: {r['defects'] or '—'}
            </div>
        </div>"""

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>SSIM Inspection Report</title>
<style>
  body{{font-family:Arial,sans-serif;margin:0;background:#f5f5f5;color:#333}}
  .wrap{{max-width:1200px;margin:0 auto;padding:30px}}
  .header{{background:linear-gradient(135deg,#0f2027,#203a43,#2c5364);
           color:white;padding:24px;border-radius:10px;margin-bottom:24px}}
  .stats{{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin-bottom:24px}}
  .stat{{background:white;padding:20px;border-radius:8px;
         box-shadow:0 1px 4px rgba(0,0,0,.08);border-left:4px solid #007bff}}
  .stat h3{{margin:0 0 8px;font-size:13px;color:#666;font-weight:400}}
  .stat p{{margin:0;font-size:28px;font-weight:700}}
  .section{{background:white;padding:24px;border-radius:8px;
            box-shadow:0 1px 4px rgba(0,0,0,.08);margin-bottom:24px}}
  .template-row{{display:flex;gap:16px;align-items:flex-start;margin-bottom:16px}}
  .template-row img{{border-radius:8px;border:1px solid #ddd}}
  table{{width:100%;border-collapse:collapse}}
  th{{background:#203a43;color:white;padding:10px 14px;text-align:left;font-size:13px}}
  td{{padding:10px 14px;border-bottom:1px solid #eee;font-size:13px}}
  tr:hover td{{background:#f8f9fa}}
  .cards{{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:16px}}
  .meta{{font-size:12px;color:#888;margin-top:4px}}
  .badge{{display:inline-block;padding:2px 8px;border-radius:4px;
          font-size:11px;font-weight:bold}}
  .badge-ssim{{background:#e3f2fd;color:#1565c0}}
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <h1 style="margin:0 0 4px">SSIM Inspection Report</h1>
    <p style="margin:0 0 4px;opacity:.75">Structural Similarity Index Method</p>
    <p style="margin:0;opacity:.6;font-size:13px">
      Generated {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
      &nbsp;|&nbsp; SSIM Threshold: {threshold:.4f}
      &nbsp;|&nbsp; Lower SSIM = more different from reference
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
    <h2 style="margin:0 0 12px">Reference template</h2>
    <p style="color:#666;font-size:13px;margin:0 0 12px">
      Median image computed from all good reference images.
      Test images are compared against this template.
    </p>
    <img src="{tmpl_rel}" style="max-width:480px;border-radius:8px;
         border:1px solid #ddd;">
  </div>

  <div class="section">
    <h2 style="margin:0 0 16px">Defective images</h2>
    <div class="cards">
      {cards if cards else
       '<p style="color:#888">No defective images detected.</p>'}
    </div>
  </div>

  <div class="section">
    <h2 style="margin:0 0 16px">All results
      <span class="badge badge-ssim" style="margin-left:8px">
        sorted by SSIM ↑ most different first</span>
    </h2>
    <table>
      <thead><tr>
        <th>File</th><th>Label</th><th>SSIM score</th>
        <th>Blur score</th><th>Defect types</th>
      </tr></thead>
      <tbody>{rows}</tbody>
    </table>
  </div>

  <div class="section">
    <h2 style="margin:0 0 12px">How SSIM works</h2>
    <p class="meta">SSIM measures structural similarity between each test image
       and the reference template (0 = completely different, 1 = identical).</p>
    <p class="meta">Images scoring below {threshold:.4f} are flagged as defective.</p>
    <p class="meta">Heatmaps show WHERE the image differs from the template —
       red/warm = high difference, blue/cool = matches template.</p>
    <p class="meta">Variable regions (reflections, glare) are suppressed using
       a standard deviation map computed from the good reference set.</p>
    <p class="meta">Output folders: ssim_heatmaps/ ssim_overlays/
       ssim_diff/ ssim_defective/ ssim_ok/</p>
  </div>
</div>
</body>
</html>"""

    out = os.path.join(output_dir, "ssim_report.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    log.info(f"HTML report: {out}")
    return out


def print_summary(results, threshold, output_dir):
    df    = pd.DataFrame(results)
    n_def = (df["label"] == "DEFECTIVE").sum()
    n_ok  = (df["label"] == "OK").sum()

    print()
    print("=" * 60)
    print("  SSIM INSPECTION COMPLETE")
    print("=" * 60)
    print(f"  Total images:    {len(df)}")
    print(f"  DEFECTIVE:       {n_def}  ({n_def/len(df)*100:.1f}%)")
    print(f"  OK:              {n_ok}  ({n_ok/len(df)*100:.1f}%)")
    print(f"  SSIM threshold:  {threshold:.4f}")
    print()
    print(f"  Lower SSIM = more different from reference template")
    print()
    print("  Output files:")
    print(f"    {os.path.join(output_dir, 'ssim_report.html')}  <- open in browser")
    print(f"    {os.path.join(output_dir, 'ssim_results.csv')}")
    print(f"    {os.path.join(output_dir, 'ssim_overlays/')}")
    print(f"    {os.path.join(output_dir, 'ssim_diff/')}  <- clearest defect view")
    print(f"    {os.path.join(output_dir, 'template.jpg')}  <- reference template")
    print("=" * 60)

    print("\n  All images sorted by SSIM (most different first):")
    print(f"  {'File':<30} {'SSIM':>8}  Label")
    print("  " + "-" * 50)
    for _, r in df.sort_values("ssim_score").iterrows():
        flag = "← DEFECTIVE" if r["label"] == "DEFECTIVE" else ""
        print(f"  {r['file']:<30} {r['ssim_score']:>8.4f}  {flag}")


# ═══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="SSIM defect detection for valve cover assemblies"
    )
    parser.add_argument("--images",     default=None)
    parser.add_argument("--good",       default=None)
    parser.add_argument("--output",     default=None)
    parser.add_argument("--threshold",  type=float, default=None,
                        help="SSIM threshold 0-1 (default: auto from good images)")
    parser.add_argument("--skip_blur",  action="store_true",
                        help="Skip blur detection")
    args = parser.parse_args()

    image_folder = os.path.abspath(args.images or DEFAULT_IMAGES)
    good_folder  = os.path.abspath(args.good   or DEFAULT_GOOD)
    output_dir   = args.output or os.path.join(image_folder, "patchcore_output")

    log.info(f"Test images:   {image_folder}")
    log.info(f"Good images:   {good_folder}")
    log.info(f"Output folder: {output_dir}")

    for label, folder in [("--images", image_folder), ("--good", good_folder)]:
        if not os.path.isdir(folder):
            log.error(f"Folder not found ({label}): {folder}")
            sys.exit(1)

    results, threshold, tmpl_path = run(
        image_folder, good_folder, output_dir,
        args.threshold, args.skip_blur
    )

    if results:
        save_csv(results, output_dir)
        report_path = save_html(results, output_dir, threshold, tmpl_path)
        print_summary(results, threshold, output_dir)
        os.system(f'open "{report_path}"')
    else:
        log.error("No results generated.")


if __name__ == "__main__":
    main()