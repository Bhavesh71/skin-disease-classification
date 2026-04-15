"""
src/preprocessing.py
--------------------
Enhanced preprocessing pipeline for ISIC 2019 dermoscopy images.

Key improvements over the previous pipeline
--------------------------------------------
1. Deterministic hair removal with adaptive threshold (no random kernel)
2. Vignette removal  — eliminates dark dermoscope borders that mislead the model
3. Shades-of-Grey colour constancy  — normalises camera/illumination variation
4. LAB-based lesion segmentation   — uses both L (luminance) and A (redness/melanin)
   channels, then keeps only the largest connected component.  Far more robust
   than single-channel Otsu on greyscale.
5. Lesion-aware CLAHE  — applies a stronger clip limit inside the lesion (for
   intra-lesion detail) and a softer limit outside (for skin context).
6. Unsharp masking  — subtle sharpening that reinforces border irregularity,
   a key dermoscopy diagnostic criterion.
7. Single-pass dual output  — the image is read from disk once; both
   `full_image` and `lesion_only` variants are produced in one function call,
   halving I/O and shared-step computation.
"""

import cv2
import numpy as np


# ─────────────────────────────────────────────────────────────
#  1. HAIR REMOVAL  (improved)
# ─────────────────────────────────────────────────────────────

def hair_removal(img: np.ndarray, kernel_size: int = 17) -> np.ndarray:
    """
    Remove hair artifacts using black-hat morphology + TELEA inpainting.

    Improvements over the old version
    - Fixed kernel (17 px) instead of random 13/15/17.
      Reproducibility matters for a saved preprocessing artefact; the old
      random kernel introduced invisible variation between runs.
    - Adaptive threshold: instead of a hard cut at 10, we use the 95th-
      percentile of the black-hat response.  On hairless images this
      produces an empty mask so inpainting is skipped entirely — preserving
      texture that would otherwise be smoothed away.
    """
    kernel   = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    gray     = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)

    # Adaptive threshold: use 95th percentile so the cut-off self-calibrates
    # to each image's actual hair density.
    threshold = float(np.percentile(blackhat, 95))
    threshold = max(threshold, 10.0)           # floor to avoid over-masking

    _, hair_mask = cv2.threshold(blackhat, threshold, 255, cv2.THRESH_BINARY)

    # Only inpaint if hair is actually present (saves time on hairless images)
    if hair_mask.sum() > 0:
        img = cv2.inpaint(img, hair_mask, inpaintRadius=2, flags=cv2.INPAINT_TELEA)

    return img


# ─────────────────────────────────────────────────────────────
#  2. VIGNETTE REMOVAL  (new)
# ─────────────────────────────────────────────────────────────

def remove_vignette(img: np.ndarray, dark_thresh: int = 18,
                    border_fraction: float = 0.18) -> np.ndarray:
    """
    Remove the dark circular/elliptical dermoscope border via inpainting.

    Why it matters
    Dermoscopes produce a dark aperture around the skin image.  This circular
    border is completely uninformative but its high contrast makes it one of
    the strongest signals for the CNN — causing the model to partly 'attend
    to the frame' rather than the lesion.

    Method
    - Pixels darker than `dark_thresh` in ALL channels AND located within
      the outer `border_fraction` of the image are classified as vignette.
    - These regions are inpainted with context from the surrounding skin.
    """
    h, w  = img.shape[:2]
    gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Dark-pixel mask
    _, dark_mask = cv2.threshold(gray, dark_thresh, 255, cv2.THRESH_BINARY_INV)

    # Border-region mask (outer band only)
    margin_h = int(h * border_fraction)
    margin_w = int(w * border_fraction)
    border   = np.zeros((h, w), dtype=np.uint8)
    border[:margin_h, :]  = 255
    border[-margin_h:, :] = 255
    border[:, :margin_w]  = 255
    border[:, -margin_w:] = 255

    vignette_mask = cv2.bitwise_and(dark_mask, border)

    if vignette_mask.sum() > 0:
        # Dilate slightly so the inpainting covers the edge cleanly
        vignette_mask = cv2.dilate(
            vignette_mask,
            np.ones((7, 7), np.uint8),
            iterations=2,
        )
        img = cv2.inpaint(img, vignette_mask, inpaintRadius=5,
                          flags=cv2.INPAINT_TELEA)

    return img


# ─────────────────────────────────────────────────────────────
#  3. COLOUR CONSTANCY  (new — Shades of Grey)
# ─────────────────────────────────────────────────────────────

def colour_constancy(img: np.ndarray, p: int = 6) -> np.ndarray:
    """
    Shades-of-Grey colour constancy (Finlayson & Trezzi 2004).

    Why it matters
    ISIC 2019 images come from many different dermoscopes and operators.
    The same lesion can appear with a warm yellow cast on one device and a
    cool blue cast on another.  This function estimates the scene illuminant
    using a Minkowski p-norm and rescales each channel so the image appears
    as if taken under neutral white light.

    p=1  → Grey-World (mean).  p=∞ → Max-RGB.
    p=6  is the empirically best value for dermoscopy (Barata et al. 2014).

    Target illuminant is set to 128 (mid-grey) so pixel values stay centred
    in the 0–255 range after rescaling.
    """
    img_f      = img.astype(np.float32)

    # Minkowski norm per channel
    illum = np.power(
        np.mean(np.power(np.abs(img_f) + 1e-6, p), axis=(0, 1)),
        1.0 / p,
    )

    # Rescale so illuminant → 128
    scale     = 128.0 / (illum + 1e-6)
    corrected = img_f * scale[np.newaxis, np.newaxis, :]

    return np.clip(corrected, 0, 255).astype(np.uint8)


# ─────────────────────────────────────────────────────────────
#  4. LESION SEGMENTATION  (improved — LAB dual-channel)
# ─────────────────────────────────────────────────────────────

def segment_lesion(img: np.ndarray) -> np.ndarray:
    """
    Robust dermoscopy lesion segmentation using a center-anchored
    multi-channel approach.

    Key insight: in ISIC dermoscopy images the lesion is ALWAYS
    centered (by acquisition protocol) and is almost always DARKER
    than the surrounding skin.  We exploit both facts:

    1. Build THREE candidate masks from different channels, each
       capturing a different lesion type:
         - L-inv (dark lesions on light skin) — catches MEL, BCC, SCC
         - A-channel (melanin/redness) — catches pigmented lesions
         - Saturation (colour concentration) — catches colourful lesions
    2. Score each candidate blob by how much it overlaps with the
       central 50% of the image — the lesion MUST overlap the centre.
    3. Select the best mask (highest centre-overlap score) and clean up.

    This avoids GrabCut inversion failures entirely and runs faster.

    Returns a uint8 mask: 255 = lesion, 0 = background.
    """
    h, w = img.shape[:2]

    # Central region mask — the lesion must overlap here
    cy, cx = h // 2, w // 2
    center_mask = np.zeros((h, w), dtype=np.uint8)
    center_mask[cy - h // 4: cy + h // 4,
                cx - w // 4: cx + w // 4] = 255

    def _best_blob(binary: np.ndarray) -> np.ndarray:
        """
        From a binary mask, return the single blob that best overlaps
        the image centre. Falls back to the largest blob if nothing
        overlaps the centre.
        """
        # Morphological cleanup first
        ell = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, ell)
        binary = cv2.morphologyEx(
            binary, cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
        if num_labels <= 1:
            return binary

        best_label = -1
        best_score = -1
        for lbl in range(1, num_labels):
            blob = (labels == lbl).astype(np.uint8) * 255
            overlap = int(cv2.countNonZero(
                cv2.bitwise_and(blob, center_mask)))
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            # Score = centre overlap; break ties by area
            score = overlap * 1000 + area
            if score > best_score:
                best_score = score
                best_label = lbl

        return (labels == best_label).astype(np.uint8) * 255

    # ── Channel 1: L-inverted (dark lesions) ─────────────────────────
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, _ = cv2.split(lab)
    l_inv = 255 - l_ch
    _, mask_l = cv2.threshold(l_inv, 0, 255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # ── Channel 2: A-channel (melanin / redness) ──────────────────────
    # High A = more red/melanin = lesion in most cases
    _, mask_a = cv2.threshold(a_ch, 0, 255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # ── Channel 3: Saturation (colourful lesions) ─────────────────────
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s_ch = hsv[:, :, 1]
    _, mask_s = cv2.threshold(s_ch, 0, 255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # ── Pick the best blob from each channel ──────────────────────────
    candidates = []
    for raw_mask in [mask_l, mask_a, mask_s]:
        blob = _best_blob(raw_mask.copy())
        overlap = int(cv2.countNonZero(cv2.bitwise_and(blob, center_mask)))
        area = int(cv2.countNonZero(blob))
        # Require the blob to cover at least 1% of image and touch centre
        if overlap > 0 and area > (h * w * 0.01):
            candidates.append((overlap, area, blob))

    if not candidates:
        # Absolute fallback: return central ellipse as mask
        fallback = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(fallback, (cx, cy), (w // 3, h // 3), 0, 0, 360, 255, -1)
        return fallback

    # Choose candidate with greatest centre overlap; break ties by area
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    best_mask = candidates[0][2]

    # ── Final cleanup ─────────────────────────────────────────────────
    # Fill any interior holes (common in ring-shaped or multi-focal lesions)
    contours, _ = cv2.findContours(best_mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)

    # Smooth the boundary
    filled = cv2.morphologyEx(
        filled, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))

    # Dilate slightly to include lesion boundary pixels
    filled = cv2.dilate(
        filled,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

    return filled


# ─────────────────────────────────────────────────────────────
#  5. LESION-AWARE CLAHE  (new)
# ─────────────────────────────────────────────────────────────

def lesion_aware_clahe(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Apply CLAHE with different clip limits inside vs outside the lesion.

    Why this is better than uniform CLAHE
    - Inside the lesion (clip = 4.0): stronger contrast reveals subtle
      intra-lesion patterns — colour variegation, regression structures,
      atypical vascular patterns — that are key diagnostic features.
    - Outside the lesion (clip = 1.5): light enhancement preserves skin
      context (dermoscopic structures at the periphery) without over-
      amplifying background noise.
    - Blending via the mask ensures a smooth transition at the lesion edge.

    Both CLAHE instances operate on the L channel of LAB to preserve hue.
    """
    lab    = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe_strong = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
    clahe_weak   = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))

    l_strong = clahe_strong.apply(l)
    l_weak   = clahe_weak.apply(l)

    # Blend: mask=255 inside lesion → use strong, mask=0 outside → use weak
    mask_f   = mask.astype(np.float32) / 255.0
    l_blend  = (l_strong * mask_f + l_weak * (1.0 - mask_f)).astype(np.uint8)

    lab = cv2.merge((l_blend, a, b))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


# ─────────────────────────────────────────────────────────────
#  6. UNSHARP MASKING  (new)
# ─────────────────────────────────────────────────────────────

def unsharp_mask(img: np.ndarray, sigma: float = 1.0,
                 strength: float = 0.4) -> np.ndarray:
    """
    Subtle high-frequency sharpening via Gaussian difference.

    Why it helps
    Border irregularity, notching, and radial streaming are key diagnostic
    features in dermoscopy (the B criterion of the ABCDE rule).  Unsharp
    masking accentuates these edge structures without introducing ring
    artefacts, giving the CNN stronger gradient signals at lesion boundaries.

    strength=0.4 is deliberately conservative — enough to sharpen edges
    but not enough to amplify compression noise from JPEG source images.
    """
    blurred   = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma)
    sharpened = cv2.addWeighted(img, 1.0 + strength, blurred, -strength, 0)
    return sharpened


# ─────────────────────────────────────────────────────────────
#  7. RESIZE WITH PADDING
# ─────────────────────────────────────────────────────────────

def resize_with_padding(img: np.ndarray, target: int = 224,
                        pad_value: list = [0, 0, 0]) -> np.ndarray:
    """
    Scale so the longest side = target, then pad the shorter side symmetrically.
    Zero-padding preserves aspect ratio and is consistent with ImageNet
    pre-processing conventions used by the pretrained CNN backbones.
    """
    h, w    = img.shape[:2]
    scale   = target / max(h, w)
    new_h   = int(h * scale)
    new_w   = int(w * scale)

    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    pad_h  = target - new_h
    pad_w  = target - new_w

    return cv2.copyMakeBorder(
        resized,
        pad_h // 2, pad_h - pad_h // 2,
        pad_w // 2, pad_w - pad_w // 2,
        borderType=cv2.BORDER_CONSTANT,
        value=pad_value,
    )


# ─────────────────────────────────────────────────────────────
#  8. SINGLE-PASS DUAL OUTPUT  (main entry point)
# ─────────────────────────────────────────────────────────────

def preprocess_both(img_path: str,
                    target: int = 224) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    """
    Read one image and produce BOTH preprocessing outputs in a single pass.

    Shared steps (run once):
        read → hair removal → vignette removal → colour constancy
        → lesion segmentation

    Branched steps (fast, run twice):
        full_image:   lesion-aware CLAHE → unsharp mask → resize+pad
        lesion_only:  zero background → lesion-aware CLAHE → unsharp mask
                      → resize+pad

    Returns
    -------
    (full_img, lesion_img) : both BGR np.ndarray (224×224×3)
    (None, None)           : if the image cannot be read
    """
    img = cv2.imread(img_path)
    if img is None:
        return None, None

    # ── Shared steps ─────────────────────────────────────────
    img  = hair_removal(img)
    img  = remove_vignette(img)
    img  = colour_constancy(img)
    mask = segment_lesion(img)

    # ── Full-image branch ─────────────────────────────────────
    full = lesion_aware_clahe(img.copy(), mask)
    full = unsharp_mask(full)
    full = resize_with_padding(full, target)

    # ── Lesion-only branch ────────────────────────────────────
    # White background clearly separates lesion from padding
    background = np.full_like(img, 255)
    lesion_img = np.where(mask[:, :, np.newaxis] > 0, img, background)
    lesion_img = lesion_aware_clahe(lesion_img, mask)
    lesion_img = unsharp_mask(lesion_img)
    lesion_img = resize_with_padding(lesion_img, target, pad_value=[255, 255, 255])

    return full, lesion_img


# ─────────────────────────────────────────────────────────────
#  LEGACY SINGLE-OUTPUT WRAPPERS  (kept for compatibility)
# ─────────────────────────────────────────────────────────────

def preprocess_full_image(img_path: str, target: int = 224) -> np.ndarray | None:
    """Thin wrapper — use preprocess_both() in the preprocessing notebook."""
    full, _ = preprocess_both(img_path, target)
    return full


def preprocess_lesion_only(img_path: str, target: int = 224) -> np.ndarray | None:
    """Thin wrapper — use preprocess_both() in the preprocessing notebook."""
    _, lesion = preprocess_both(img_path, target)
    return lesion