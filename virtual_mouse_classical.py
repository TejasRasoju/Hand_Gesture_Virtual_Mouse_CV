"""
virtual_mouse_improved.py

Improvements over original:
- clearer structure and helper functions
- camera index configurable
- adaptive click threshold based on hand bounding box size
- separate debounced left (index+thumb) and right (index+middle) clicks
- robust fingertip smoothing using deque per finger
- exponential smoothing for cursor movement
- FPS counter and small on-screen UI
- safer pyautogui calls
"""

import cv2
import numpy as np
import pyautogui
import time
import math
import argparse
from collections import deque, defaultdict

# ---------- Defaults / Config ----------
CAM_W, CAM_H = 640, 480
SMOOTHING = 0.18            # cursor exponential smoothing (0..1 smaller -> smoother)
HISTORY_LEN = 6            # fingertip smoothing history length
CLICK_DEBOUNCE = 0.5       # seconds between clicks of same type
USE_MARKER_BY_DEFAULT = True
MIN_CONTOUR_AREA = 900
FPS_SMOOTH = 0.9
# default HSV (green marker)
HSV_DEFAULT = {'h_min': 40, 's_min': 60, 'v_min': 60, 'h_max': 90, 's_max': 255, 'v_max': 255}
FINGER_COLORS = {
    'thumb': (255,100,0),
    'index': (0,255,255),
    'middle': (0,255,0),
    'ring': (0,165,255),
    'pinky': (255,0,255)
}
# ---------------------------------------

pyautogui.FAILSAFE = False  # optional: disable corner failsafe (set True if you prefer safety)
screen_w, screen_h = pyautogui.size()

# --- Trackbar helpers ---
def nothing(x): pass
def create_hsv_trackbars(win_name, initial):
    cv2.namedWindow(win_name)
    for k, v in initial.items():
        max_val = 179 if "h" in k else 255
        cv2.createTrackbar(k, win_name, v, max_val, nothing)
def read_hsv_trackbars(win_name):
    keys = ['h_min','s_min','v_min','h_max','s_max','v_max']
    vals = [cv2.getTrackbarPos(k, win_name) for k in keys]
    return dict(zip(keys, vals))

# --- Utilities ---
def cam_to_screen(x, y, cam_w, cam_h, scr_w, scr_h):
    # mirror x to match displayed video (we flip the frame horizontally)
    x = cam_w - x
    scr_x = int(np.interp(x, [0, cam_w], [0, scr_w]))
    scr_y = int(np.interp(y, [0, cam_h], [0, scr_h]))
    return scr_x, scr_y

def largest_contour(mask, min_area=MIN_CONTOUR_AREA):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < min_area:
        return None
    return largest

def skin_mask_ycrcb(frame):
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    lower = np.array((0,133,77),dtype=np.uint8)
    upper = np.array((255,173,127),dtype=np.uint8)
    mask = cv2.inRange(ycrcb, lower, upper)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,kernel,iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,kernel,iterations=2)
    return mask

# --- Fingertip detection & labeling ---
finger_history = {finger: deque(maxlen=HISTORY_LEN) for finger in ['thumb','index','middle','ring','pinky']}

def find_fingertips_from_contour(cnt):
    """
    Use convexity defects to locate candidate fingertip points.
    Returns a list of (x,y) fingertip candidates (unsorted).
    """
    if cnt is None or len(cnt) < 5:
        return []
    hull = cv2.convexHull(cnt, returnPoints=False)
    if hull is None or len(hull) < 3:
        return []
    defects = cv2.convexityDefects(cnt, hull)
    if defects is None:
        return []

    area = cv2.contourArea(cnt)
    # dynamic depth threshold: scaled by contour area
    depth_thresh = max(1000, int(area * 0.01))

    pts = []
    for i in range(defects.shape[0]):
        s,e,f,d = defects[i,0]
        start = tuple(cnt[s][0])
        end   = tuple(cnt[e][0])
        # filter defects by depth (d is distance * 256)
        if d > depth_thresh:
            # fingertips likely start/end points of defects
            pts.append(start)
            pts.append(end)

    # remove duplicates and points too close to each other
    unique = []
    for p in pts:
        if all(math.hypot(p[0]-q[0], p[1]-q[1]) > 25 for q in unique):
            unique.append(p)
    # keep only those above centroid will be filtered later in label_fingertips
    return unique

def label_fingertips(fingertips, cx_hand, cy_hand):
    """
    Map sorted fingertip x-coordinates to thumb/index/...pinky.
    Use per-finger history to smooth positions.
    """
    # only keep points above the hand center (likely fingertips)
    fingertips = [p for p in fingertips if p[1] < cy_hand]
    if not fingertips:
        return {}

    # sort by x (left -> right in the mirrored frame context)
    fingertips.sort(key=lambda p: p[0])

    finger_names = ['thumb','index','middle','ring','pinky']
    labeled = {}
    # If fewer than 5 points, assign left-to-right order to fingers available
    for i, name in enumerate(finger_names):
        if i < len(fingertips):
            finger_history[name].append(fingertips[i])
            # simple average smoothing across history
            avg_x = int(sum(p[0] for p in finger_history[name]) / len(finger_history[name]))
            avg_y = int(sum(p[1] for p in finger_history[name]) / len(finger_history[name]))
            labeled[name] = (avg_x, avg_y)
    return labeled

# --- Gesture actions (clicks) ---
class ClickController:
    def __init__(self, debounce=CLICK_DEBOUNCE):
        self.last_time = defaultdict(lambda: 0.0)
        self.debounce = debounce

    def can_fire(self, name):
        now = time.time()
        if (now - self.last_time[name]) > self.debounce:
            self.last_time[name] = now
            return True
        return False

click_ctrl = ClickController()

# --- Main application ---
def main(camera_index=0):
    cap = cv2.VideoCapture(camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
    if not cap.isOpened():
        print(f"Cannot open camera index {camera_index}")
        return

    use_marker = USE_MARKER_BY_DEFAULT
    trackbars_on = True
    trackbar_win = "HSV Trackbars"
    if trackbars_on: create_hsv_trackbars(trackbar_win, HSV_DEFAULT)

    prev_x = prev_y = 0.0
    last_time = time.time()
    avg_fps = 0.0

    print("Controls: 'm' toggle mode, 't' toggle HSV trackbars, 'q' quit")

    while True:
        t0 = time.time()
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)  # mirror so movement is intuitive
        display = frame.copy()

        hsv = read_hsv_trackbars(trackbar_win) if trackbars_on else HSV_DEFAULT

        cx = cy = None
        cnt = None
        mask = None

        if use_marker:
            hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            lower = np.array([hsv['h_min'], hsv['s_min'], hsv['v_min']])
            upper = np.array([hsv['h_max'], hsv['s_max'], hsv['v_max']])
            mask = cv2.inRange(hsv_frame, lower, upper)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
            cnt = largest_contour(mask)
            if cnt is not None:
                (x, y), r = cv2.minEnclosingCircle(cnt)
                cx, cy = int(x), int(y)
                cv2.circle(display, (cx, cy), int(r), (0,255,0), 2)
                cv2.drawContours(display, [cnt], -1, (0,255,0), 1)
            # show small mask preview
            mask_rgb = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            h_small = 120
            w_small = int(h_small * frame.shape[1] / frame.shape[0])
            small = cv2.resize(mask_rgb, (w_small, h_small))
            display[0:h_small, 0:w_small] = small
        else:
            mask = skin_mask_ycrcb(frame)
            cnt = largest_contour(mask)
            labeled_fingers = {}
            if cnt is not None:
                cv2.drawContours(display, [cnt], -1, (255,0,0), 2)
                # centroid of hand
                M = cv2.moments(cnt)
                cx_hand = int(M["m10"] / M["m00"]) if M["m00"] != 0 else CAM_W//2
                cy_hand = int(M["m01"] / M["m00"]) if M["m00"] != 0 else CAM_H//2

                fingertips = find_fingertips_from_contour(cnt)
                labeled_fingers = label_fingertips(fingertips, cx_hand, cy_hand)

                # draw fingers
                for fname, (fx, fy) in labeled_fingers.items():
                    cv2.circle(display, (fx, fy), 8, FINGER_COLORS.get(fname, (200,200,200)), -1)
                    cv2.putText(display, fname.capitalize(), (fx+6, fy-6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1, cv2.LINE_AA)

                # choose index as cursor if available
                if 'index' in labeled_fingers:
                    cx, cy = labeled_fingers['index']

                # adaptive click distance scaling using hand bounding box
                x,y,w,h = cv2.boundingRect(cnt)
                hand_size = max(w, h, 1)
                adaptive_click_dist = max(18, int(hand_size * 0.12))  # base threshold
                adaptive_click_right = max(18, int(hand_size * 0.14))  # right click uses slightly larger threshold

                # Pinch left: index + thumb
                if 'index' in labeled_fingers and 'thumb' in labeled_fingers:
                    idx = labeled_fingers['index']
                    th = labeled_fingers['thumb']
                    dist = math.hypot(idx[0]-th[0], idx[1]-th[1])
                    cv2.line(display, idx, th, (0,255,0), 1)
                    cv2.putText(display, f"pinchL:{int(dist)}", (10, display.shape[0]-40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
                    if dist < adaptive_click_dist and click_ctrl.can_fire('left'):
                        try:
                            pyautogui.click()
                        except Exception:
                            pass
                        cv2.putText(display, "LEFT CLICK", (display.shape[1]-150, 30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

                # Pinch right: index + middle
                if 'index' in labeled_fingers and 'middle' in labeled_fingers:
                    idx = labeled_fingers['index']
                    mid = labeled_fingers['middle']
                    dist2 = math.hypot(idx[0]-mid[0], idx[1]-mid[1])
                    cv2.line(display, idx, mid, (255,200,0), 1)
                    cv2.putText(display, f"pinchR:{int(dist2)}", (10, display.shape[0]-20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
                    if dist2 < adaptive_click_right and click_ctrl.can_fire('right'):
                        try:
                            pyautogui.click(button='right')
                        except Exception:
                            pass
                        cv2.putText(display, "RIGHT CLICK", (display.shape[1]-150, 60),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

            # mask preview
            mask_rgb = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            h_small = 120
            w_small = int(h_small * frame.shape[1] / frame.shape[0])
            small = cv2.resize(mask_rgb, (w_small, h_small))
            display[0:h_small, 0:w_small] = small

        # --- Cursor movement ---
        if cx is not None and cy is not None:
            scr_x, scr_y = cam_to_screen(cx, cy, CAM_W, CAM_H, screen_w, screen_h)
            # exponential smoothing for cursor
            cur_x = prev_x + (scr_x - prev_x) * (1.0 - SMOOTHING)
            cur_y = prev_y + (scr_y - prev_y) * (1.0 - SMOOTHING)
            try:
                pyautogui.moveTo(int(cur_x), int(cur_y), _pause=False)
            except Exception:
                pass
            prev_x, prev_y = cur_x, cur_y

        # --- UI ---
        mode_text = "Marker (HSV)" if use_marker else "Hand (skin)"
        cv2.putText(display, f"Mode: {mode_text}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        cv2.putText(display, "m:toggle  t:trackbars  q:quit", (10, display.shape[0]-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

        # FPS
        dt = time.time() - t0
        fps = 1.0 / dt if dt > 0 else 0.0
        avg_fps = FPS_SMOOTH * avg_fps + (1.0 - FPS_SMOOTH) * fps
        cv2.putText(display, f"FPS: {int(avg_fps)}", (display.shape[1]-110, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 1, cv2.LINE_AA)

        cv2.imshow("Virtual Mouse", display)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('m'):
            use_marker = not use_marker
        elif key == ord('t'):
            trackbars_on = not trackbars_on
            if trackbars_on:
                create_hsv_trackbars(trackbar_win, HSV_DEFAULT)
            else:
                try:
                    cv2.destroyWindow(trackbar_win)
                except Exception:
                    pass

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Virtual Mouse (classical computer vision)")
    parser.add_argument("--cam", type=int, default=0, help="camera index (default 0)")
    args = parser.parse_args()
    main(camera_index=args.cam)
