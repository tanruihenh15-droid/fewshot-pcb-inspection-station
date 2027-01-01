"""
shared.py — geometry, preprocessing and alignment used by BOTH sides.

Kaggle builds the reference statistics and the FAISS index; the Pi scores
against them. If the two sides crop, resize, normalise or align even slightly
differently, patch index p stops meaning the same physical location and the
per-position statistics become meaningless — silently, with no error, just
wrong scores. So neither side keeps its own copy: both import this file.

Upload this file to Kaggle alongside kaggle_export.py.
"""

import cv2
import numpy as np

# ====================================================
# Geometry — locked by the target-domain result
# ====================================================
# 1024 is required: 592 loses bentpin/burn and adds false positives, and burn is
# location-unknown so it needs whole-board resolution. Do not lower this unless
# burn is formally out of scope.
SIZE_A, PATCH = 1024, 16
GRID_A = SIZE_A // PATCH          # 64
TOKENS_A = GRID_A * GRID_A        # 4096
SIZE_B = 224
GRID_B = SIZE_B // PATCH          # 14
TOKENS_B = GRID_B * GRID_B        # 196
DIM = 768                         # DINOv3-S/16 layers [9,11] concat = 384*2
LAYERS = [9, 11]
TOP_K = 10

# DINOv3 uses ImageNet statistics. If your Kaggle transform differs, change it
# HERE — both sides then move together.
MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(3, 1, 1)

MIN_INLIERS = 12                  # below this, SIFT homography is not trusted
ECC_ITERS, ECC_EPS = 200, 1e-6


def preprocess(bgr, size):
    """BGR uint8 -> [1,3,size,size] float32, ImageNet-normalised.

    Pure cv2/numpy so the Pi needs neither torch nor PIL.
    """
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if rgb.shape[:2] != (size, size):
        rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    x = rgb.astype(np.float32).transpose(2, 0, 1) / 255.0
    return ((x - MEAN) / STD)[None]


def make_border_mask(margin=2, grid=GRID_A):
    """Zero out `margin` rings of patches around the edge.

    Border patches see background and jig rather than board, so they fire for
    reasons that have nothing to do with defects.
    """
    m = np.ones((grid, grid), np.float32)
    if margin > 0:
        m[:margin, :] = m[-margin:, :] = m[:, :margin] = m[:, -margin:] = 0.0
    return m.ravel()


# ====================================================
# Board localisation (no YOLO needed)
# ====================================================
def _order_quad(pts):
    """Return corners as tl, tr, br, bl."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = pts[:, 1] - pts[:, 0]
    return np.float32([pts[s.argmin()], pts[d.argmin()],
                       pts[s.argmax()], pts[d.argmax()]])


def find_board_quad(bgr, min_area_frac=0.02):
    """Locate the PCB as a quadrilateral, or return None.

    Segments on BRIGHTNESS: the board is far brighter than the dark mat under
    any colour cast. An earlier version used saturation, and on the Custom
    Board_1 set it covered only ~50% of the board on the ~30 frames that had a
    blue/white cast (0112-0144), because a cast desaturates the solder mask.
    Brightness found the whole board on all 99 frames. Holes left by black ICs
    and white silkscreen are closed morphologically.

    Hands in the frame are bright too and get merged into the board - such
    frames should not be in any dataset anyway. A bright background would
    break this; supply a template by hand in that case.
    """
    h, w = bgr.shape[:2]
    mask = board_mask(bgr, min_area_frac)
    if mask is None:
        return None

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    if cv2.contourArea(c) < min_area_frac * h * w:
        return None
    # minAreaRect only, never approxPolyDP: a 4-point simplification of a ragged mask can
    # collapse onto a sub-region of the board, and the caller cannot tell that it did.
    return _order_quad(cv2.boxPoints(cv2.minAreaRect(c)))


# ---- board colour, the segmentation the preview and the crop both use -----------------
BOARD_HUE_TOL = 14       # OpenCV hue units (0-179)
BOARD_MIN_SAT = 45
BOARD_MIN_VAL = 45


def board_mask(bgr, min_area_frac=0.02):
    """Filled mask of the board, found by ITS OWN COLOUR, or None.

    The hue is read from the centre of the frame, so nothing is hard-coded about green: it
    works for any single-coloured board as long as the board is what sits in the middle.
    Brightness segmentation (the previous method) assumes a bright board on a dark mat, and
    breaks the moment the lighting is good enough for the silkscreen and the mat to compete.
    Verified on all 46 board photos as part of board_crop_cell.py.
    """
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2HSV)
    centre = hsv[h // 3:2 * h // 3, w // 3:2 * w // 3].reshape(-1, 3)
    coloured = centre[(centre[:, 1] >= BOARD_MIN_SAT) & (centre[:, 2] >= BOARD_MIN_VAL)]
    if len(coloured) < 0.2 * len(centre):
        # the middle of the frame is not a coloured board: try a dark board on a light mat
        # (a black ESP32 DevKit has no hue to segment on)
        return dark_board_mask(bgr, min_area_frac)
    hist = np.bincount(coloured[:, 0], minlength=180)
    hist = np.convolve(np.r_[hist[-5:], hist, hist[:5]], np.ones(11), "valid")
    hue = int(np.argmax(hist))
    diff = np.abs(hsv[..., 0].astype(int) - hue)
    diff = np.minimum(diff, 180 - diff)
    m = ((diff <= BOARD_HUE_TOL) & (hsv[..., 1] >= BOARD_MIN_SAT)
         & (hsv[..., 2] >= BOARD_MIN_VAL)).astype(np.uint8) * 255

    k = max(5, int(min(h, w) * 0.03) | 1)
    ker = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    closed = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ker, iterations=2)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, ker)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(opened)
    if n <= 1:
        return None
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    # The opening only says WHICH blob is the board. Its extent comes from the closed mask:
    # a kernel of ~3% of the frame deletes the thin strips of board left between the
    # components on the edges, and the board would be reported short.
    near = cv2.dilate((lab == big).astype(np.uint8) * 255,
                      cv2.getStructuringElement(cv2.MORPH_RECT, (2 * k + 1, 2 * k + 1)))
    n2, lab2, stats2, _ = cv2.connectedComponentsWithStats(cv2.bitwise_and(closed, near))
    if n2 <= 1:
        return None
    big2 = 1 + int(np.argmax(stats2[1:, cv2.CC_STAT_AREA]))
    if stats2[big2, cv2.CC_STAT_AREA] < min_area_frac * h * w:
        return None
    cnts, _ = cv2.findContours((lab2 == big2).astype(np.uint8), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    solid = np.zeros_like(m)
    cv2.drawContours(solid, [max(cnts, key=cv2.contourArea)], -1, 255, -1)
    return solid


def dark_board_mask(bgr, min_area_frac=0.02):
    """Filled mask of a DARK board on a LIGHT mat (Otsu, inverted), or None.

    The fallback for boards with no colour of their own, such as the black ESP32 DevKit V1.
    Bright parts inside the board (metal shield, silkscreen, solder pads) leave holes, which
    filling the outer contour closes. A dark mat would break it, so use a light one.
    """
    h, w = bgr.shape[:2]
    g = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2GRAY)
    _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    k = max(5, int(min(h, w) * 0.03) | 1)
    ker = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ker, iterations=2)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(m, cv2.MORPH_OPEN, ker))
    if n <= 1:
        return None
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[big, cv2.CC_STAT_AREA] < min_area_frac * h * w:
        return None
    cnts, _ = cv2.findContours((lab == big).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    solid = np.zeros((h, w), np.uint8)
    cv2.drawContours(solid, [max(cnts, key=cv2.contourArea)], -1, 255, -1)
    return solid


def quad_size(quad):
    """(width, height) of an ordered quad, in the pixels of the image it came from."""
    tl, tr, br, bl = quad
    w = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    h = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    return int(round(w)), int(round(h))


def crop_board(bgr, pad_frac=0.03):
    """Rectified crop of the board. Returns (crop, (native_w, native_h)) or (None, None).

    native_w/native_h is the board size in SOURCE pixels. If the smaller side
    is below SIZE_A, the 1024 network input is an upsampled image and carries
    no extra detail - the reason 1024 was chosen is lost.
    """
    quad = find_board_quad(bgr)
    if quad is None:
        return None, None
    native = quad_size(quad)
    centre = quad.mean(axis=0)
    quad = centre + (quad - centre) * (1.0 + 2 * pad_frac)
    w, h = quad_size(quad)
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    M = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    return cv2.warpPerspective(bgr, M, (w, h)), native


# ====================================================
# Canonical alignment
# ====================================================
class CanonicalAligner:
    """Warp a board crop onto the template's frame.

    Stage B crops fixed ROIs, so a few pixels of misalignment moves a component
    out of its window. Stage A's position-wise statistics assume the same patch
    index means the same physical location on every board. Both collapse without
    this step, which is why the old script's plain resize is not an option.

    SIFT + RANSAC homography first, trying the board at 0 and 180 degrees since
    the jig accepts either orientation. ECC refinement is the fallback when
    there is too little texture for reliable matching.
    """

    def __init__(self, template_bgr):
        self.template = template_bgr
        self.h, self.w = template_bgr.shape[:2]
        self.gray = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2GRAY)
        self.sift = cv2.SIFT_create()
        self.kp, self.desc = self.sift.detectAndCompute(self.gray, None)
        if self.desc is None or len(self.kp) < MIN_INLIERS:
            raise RuntimeError(
                f"template has only {len(self.kp) if self.kp else 0} SIFT keypoints "
                f"- it is too blurry or too plain to align against")
        self.matcher = cv2.BFMatcher()

    def _homography(self, gray):
        kp, desc = self.sift.detectAndCompute(gray, None)
        if desc is None or len(kp) < 4:
            return None, 0
        # Lowe ratio test
        good = [m for m, n in self.matcher.knnMatch(desc, self.desc, k=2)
                if m.distance < 0.75 * n.distance]
        if len(good) < 4:
            return None, 0
        src = np.float32([kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([self.kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        return H, (int(mask.sum()) if mask is not None else 0)

    def _ecc(self, gray):
        warp = np.eye(3, 3, dtype=np.float32)
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, ECC_ITERS, ECC_EPS)
        ref = cv2.resize(self.gray, (gray.shape[1], gray.shape[0]))
        try:
            _, warp = cv2.findTransformECC(ref, gray, warp,
                                           cv2.MOTION_HOMOGRAPHY, crit, None, 5)
            return warp
        except cv2.error:
            return None

    def align(self, crop_bgr):
        """Return (aligned_bgr, method, inliers). method is 'sift0'/'sift180'/'ecc'/'none'."""
        best = (None, "none", 0)
        for angle in (0, 180):
            img = cv2.rotate(crop_bgr, cv2.ROTATE_180) if angle else crop_bgr
            H, inl = self._homography(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
            if H is not None and inl > best[2]:
                best = (cv2.warpPerspective(img, H, (self.w, self.h)),
                        f"sift{angle}", inl)

        if best[2] >= MIN_INLIERS:
            return best

        # Not enough inliers - try ECC on the better of the two orientations.
        scaled = cv2.resize(crop_bgr, (self.w, self.h))
        warp = self._ecc(cv2.cvtColor(scaled, cv2.COLOR_BGR2GRAY))
        if warp is not None:
            return cv2.warpPerspective(scaled, warp, (self.w, self.h)), "ecc", -1

        # Give up and pass the plain resize through, flagged, so the caller can
        # reject the board rather than score a misaligned image as if it were fine.
        return scaled, "none", best[2]
