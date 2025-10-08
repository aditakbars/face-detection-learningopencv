import os
import argparse
import random
import time
import math

import cv2
import numpy as np

# efek yang tersedia (ditambah efek baru)
EFFECTS = ["none", "pixelate", "big_pixel", "cartoon", "color_shift", "emoji",
           "invert", "sepia", "thermal", "edge", "mirror", "swirl"]


def pixelate_roi(img, x, y, w, h, blocks=10):
    roi = img[y:y+h, x:x+w]
    if roi.size == 0:
        return
    small = cv2.resize(roi, (max(1, blocks), max(1, blocks)), interpolation=cv2.INTER_LINEAR)
    up = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    img[y:y+h, x:x+w] = up


def cartoon_roi(img, x, y, w, h):
    roi = img[y:y+h, x:x+w]
    if roi.size == 0:
        return
    # color smoothing
    color = roi.copy()
    for _ in range(2):
        color = cv2.bilateralFilter(color, d=9, sigmaColor=75, sigmaSpace=75)
    # edge mask
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.medianBlur(gray, 7)
    edges = cv2.adaptiveThreshold(blur, 255,
                                  cv2.ADAPTIVE_THRESH_MEAN_C,
                                  cv2.THRESH_BINARY,
                                  blockSize=9, C=2)
    edges_colored = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    cartoon = cv2.bitwise_and(color, edges_colored)
    img[y:y+h, x:x+w] = cartoon


def color_shift_roi(img, x, y, w, h):
    roi = img[y:y+h, x:x+w]
    if roi.size == 0:
        return
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV).astype(np.int32)
    shift = random.randint(-30, 30)
    hsv[..., 0] = (hsv[..., 0] + shift) % 180
    hsv[..., 1] = np.clip(hsv[..., 1] + 20, 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    img[y:y+h, x:x+w] = out


def emoji_roi(img, x, y, w, h):
    # simple drawn smiley that covers face region
    cx = x + w // 2
    cy = y + h // 2
    r = max(w, h) // 2
    overlay = img.copy()
    # face circle
    cv2.circle(overlay, (cx, cy), r, (0, 220, 220), -1)  # yellow-ish
    # eyes
    ex = int(r * 0.5)
    ey = int(r * 0.35)
    cv2.circle(overlay, (cx - ex, cy - ey), max(2, r // 8), (0, 0, 0), -1)
    cv2.circle(overlay, (cx + ex, cy - ey), max(2, r // 8), (0, 0, 0), -1)
    # smile
    start = (cx - ex, cy + ey // 2)
    end = (cx + ex, cy + ey)
    cv2.ellipse(overlay, (cx, cy + ey // 2), (ex, ey // 2), 0, 10, 170, (0, 0, 0), thickness=max(2, r//20))
    alpha = 1.0
    img[y:y+h, x:x+w] = overlay[y:y+h, x:x+w]


# new effects
def invert_roi(img, x, y, w, h):
    roi = img[y:y+h, x:x+w]
    if roi.size == 0:
        return
    img[y:y+h, x:x+w] = 255 - roi


def sepia_roi(img, x, y, w, h):
    roi = img[y:y+h, x:x+w]
    if roi.size == 0:
        return
    # sepia kernel
    kernel = np.array([[0.272, 0.534, 0.131],
                       [0.349, 0.686, 0.168],
                       [0.393, 0.769, 0.189]])
    sep = cv2.transform(roi, kernel)
    sep = np.clip(sep, 0, 255).astype(np.uint8)
    img[y:y+h, x:x+w] = sep


def thermal_roi(img, x, y, w, h):
    roi = img[y:y+h, x:x+w]
    if roi.size == 0:
        return
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    colored = cv2.applyColorMap(gray, cv2.COLORMAP_JET)
    img[y:y+h, x:x+w] = colored


def edge_overlay_roi(img, x, y, w, h):
    roi = img[y:y+h, x:x+w]
    if roi.size == 0:
        return
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    edges_col = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    # color edges red and blend
    edges_color = np.zeros_like(edges_col)
    edges_color[..., 2] = edges  # red channel
    blended = cv2.addWeighted(roi, 0.7, edges_color, 0.7, 0)
    img[y:y+h, x:x+w] = blended


def mirror_roi(img, x, y, w, h):
    roi = img[y:y+h, x:x+w]
    if roi.size == 0:
        return
    flipped = cv2.flip(roi, 1)
    # copy flipped to half to create mirrored-face style
    half = w // 2
    new = roi.copy()
    new[:, :half] = flipped[:, :half]
    img[y:y+h, x:x+w] = new


def swirl_roi(img, x, y, w, h, strength=2.0):
    roi = img[y:y+h, x:x+w]
    if roi.size == 0:
        return
    h_r, w_r = roi.shape[:2]
    cy, cx = h_r / 2.0, w_r / 2.0
    # coordinate grid
    ys, xs = np.indices((h_r, w_r), dtype=np.float32)
    dx = xs - cx
    dy = ys - cy
    r = np.sqrt(dx*dx + dy*dy)
    max_r = np.max(r) if np.max(r) != 0 else 1.0
    theta = np.arctan2(dy, dx)
    # twirl: rotate angle as function of radius
    factor = (1.0 - (r / max_r))**2
    new_theta = theta + strength * factor
    src_x = cx + r * np.cos(new_theta)
    src_y = cy + r * np.sin(new_theta)
    map_x = src_x.astype(np.float32)
    map_y = src_y.astype(np.float32)
    warped = cv2.remap(roi, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    img[y:y+h, x:x+w] = warped


def process_img(img, face_detector, effect="pixelate"):
    if img is None:
        return img
    H, W = img.shape[:2]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    for (x, y, w, h) in faces:
        # ensure bounds
        x0 = max(0, x)
        y0 = max(0, y)
        x1 = min(W, x + w)
        y1 = min(H, y + h)
        tw, th = x1 - x0, y1 - y0
        if tw <= 0 or th <= 0:
            continue

        if effect == "pixelate":
            pixelate_roi(img, x0, y0, tw, th, blocks=12)
        elif effect == "big_pixel":
            pixelate_roi(img, x0, y0, tw, th, blocks=4)
        elif effect == "cartoon":
            cartoon_roi(img, x0, y0, tw, th)
        elif effect == "color_shift":
            color_shift_roi(img, x0, y0, tw, th)
        elif effect == "emoji":
            emoji_roi(img, x0, y0, tw, th)
        elif effect == "invert":
            invert_roi(img, x0, y0, tw, th)
        elif effect == "sepia":
            sepia_roi(img, x0, y0, tw, th)
        elif effect == "thermal":
            thermal_roi(img, x0, y0, tw, th)
        elif effect == "edge":
            edge_overlay_roi(img, x0, y0, tw, th)
        elif effect == "mirror":
            mirror_roi(img, x0, y0, tw, th)
        elif effect == "swirl":
            swirl_roi(img, x0, y0, tw, th, strength=2.0)
        else:
            # none -> draw rectangle for debug
            cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 0), 2)
    return img


def run_webcam():
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open webcam")
        return

    effect_index = 1  # default pixelate
    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        effect = EFFECTS[effect_index % len(EFFECTS)]
        out = process_img(frame, face_cascade, effect=effect)

        # overlay info
        cv2.putText(out, f"Effect: {effect}  (n:next, p:prev, s:save, Esc:quit)", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("Webcam Effects", out)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # Esc
            break
        elif key == ord('n'):
            effect_index = (effect_index + 1) % len(EFFECTS)
        elif key == ord('p'):
            effect_index = (effect_index - 1) % len(EFFECTS)
        elif key == ord('s'):
            fname = os.path.join(output_dir, f"capture_{int(time.time())}.png")
            cv2.imwrite(fname, out)
            print("Saved", fname)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    # keep simple: run webcam interactive mode
    run_webcam()