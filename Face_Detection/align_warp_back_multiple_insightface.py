import numpy as np
import cv2
from skimage.transform import warp
from .detect_all_insightface import get_transformation_matrix


# ================================================================
# HISTOGRAM MATCHING (same logic as original)
# ================================================================

def match_histograms(src, ref):
    """
    Histogram-match src to ref.
    This preserves original color-transfer behavior
    used by Bringing Old Photos Back to Life.
    """
    src_b, src_g, src_r = cv2.split(src)
    ref_b, ref_g, ref_r = cv2.split(ref)

    def cdf(channel):
        hist, _ = np.histogram(channel.flatten(), bins=256, range=[0, 256])
        c = hist.cumsum().astype(np.float64)
        return c / c[-1]

    def lookup(src_cdf, ref_cdf):
        lut = np.zeros(256, dtype=np.uint8)
        ri = 0
        for si in range(256):
            while ri < 255 and ref_cdf[ri] < src_cdf[si]:
                ri += 1
            lut[si] = ri
        return lut

    src_cdfs = [cdf(src_b), cdf(src_g), cdf(src_r)]
    ref_cdfs = [cdf(ref_b), cdf(ref_g), cdf(ref_r)]

    luts = [lookup(s, r) for s, r in zip(src_cdfs, ref_cdfs)]

    out_b = cv2.LUT(src_b, luts[0])
    out_g = cv2.LUT(src_g, luts[1])
    out_r = cv2.LUT(src_r, luts[2])

    return cv2.merge([out_b, out_g, out_r])


# ================================================================
# BLENDING (Gaussian mask mixing, identical to original logic)
# ================================================================

def blur_blending_cv2(new_face, old_face, mask):
    """
    The original code eroded & Gaussian-blurred the mask before blending.
    This recreates the exact same blending behavior.
    """
    mask = mask.astype(np.float32)
    mask *= 255.0

    # Erode edges to soften se
