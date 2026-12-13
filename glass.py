"""Glass drawing on opaque BGR images (fast: all uint8 OpenCV operations)."""
import cv2
import numpy as np


def rounded_mask(w, h, radius):
    r = max(0, min(radius, w // 2, h // 2))
    mask = np.zeros((h, w), np.uint8)
    cv2.rectangle(mask, (r, 0), (w - r - 1, h - 1), 255, -1)
    cv2.rectangle(mask, (0, r), (w - 1, h - r - 1), 255, -1)
    for cx in (r, w - r - 1):
        for cy in (r, h - r - 1):
            cv2.circle(mask, (cx, cy), r, 255, -1, cv2.LINE_AA)
    return mask


def _blend(region, panel, mask):
    alpha = mask[:, :, None].astype(np.uint16)
    region[:] = ((panel * alpha + region * (255 - alpha)) // 255).astype(np.uint8)


def glass(image, box, radius=16, tint=(255, 255, 255), strength=0.08, border=0.16):
    """Tinted rounded panel with a faint light edge."""
    radius = min(radius, 8)  # small corners stay crisp on high-resolution screens
    border *= 0.35
    x, y, w, h = box
    region = image[max(y, 0):y + h, max(x, 0):x + w]
    rh, rw = region.shape[:2]
    if rw < 4 or rh < 4:
        return
    panel = cv2.addWeighted(region, 1 - strength, np.full_like(region, tint[:3]), strength, 0)
    mask = rounded_mask(rw, rh, radius)
    if border:
        line = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((2, 2), np.uint8)) > 100
        light = cv2.addWeighted(panel, 1 - border, np.full_like(panel, 255), border, 0)
        panel[line] = light[line]
    _blend(region, panel, mask)


def tint(picture, box, colour, opacity, radius=12):
    """Rounded translucent pill on the video picture."""
    glass(picture, box, radius, colour, opacity, border=0)


def paste(image, picture, x, y, radius=12):
    h, w = picture.shape[:2]
    _blend(image[y:y + h, x:x + w], picture, rounded_mask(w, h, radius))


def backdrop(w, h):
    """Dark, soft colour field behind the glass."""
    sw, sh = max(w // 4, 4), max(h // 4, 4)
    image = np.full((sh, sw, 3), (247, 245, 244), np.uint8)
    for (cx, cy), (ax, ay), colour in (((0.05, 0.0), (0.35, 0.35), (200, 225, 255)),
                                       ((1.0, 1.0), (0.35, 0.4), (215, 232, 255))):
        cv2.ellipse(image, (int(sw * cx), int(sh * cy)), (int(sw * ax), int(sh * ay)), 0, 0, 360, colour, -1)
    image = cv2.GaussianBlur(image, (0, 0), sw / 7)
    return cv2.resize(image, (w, h))
