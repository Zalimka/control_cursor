# -*- coding: utf-8 -*-
"""
Gesture Control PRO v3.0  — fixed scroll
"""

import ctypes
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

import tkinter as tk
from tkinter import ttk
import threading
import time
import sys
import os
import math
import subprocess
import urllib.request
import queue
from collections import deque

missing = []
try: import cv2
except: missing.append("opencv-python")
try: import mediapipe as mp
except: missing.append("mediapipe")
try: import pyautogui
except: missing.append("pyautogui")
try: import numpy as np
except: missing.append("numpy")

if missing:
    import tkinter.messagebox as mb
    root = tk.Tk(); root.withdraw()
    mb.showerror("Missing libraries",
        f"Install:\npip install {' '.join(missing)}")
    sys.exit(1)

from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode

pyautogui.FAILSAFE = False
pyautogui.PAUSE    = 0

# --- SENSITIVITY PROFILES ---
# (smooth_factor, click_xy, click_z, pinch_cooldown, vel_thresh, gest_confirm_frames)
SENSITIVITY_PROFILES = {
    "Precise": (0.10, 0.055, 0.045, 0.70, 0.025, 5),
    "Normal":  (0.18, 0.070, 0.060, 0.55, 0.040, 3),
    "Fast":    (0.28, 0.085, 0.075, 0.40, 0.060, 2),
}
DEFAULT_SENS = "Normal"

HOLD_SECONDS     = 2.0
COOLDOWN_SECONDS = 2.5
PRIMARY_DIST     = 0.25
PRIMARY_RESET    = 15

SCREEN_W = ctypes.windll.user32.GetSystemMetrics(0)
SCREEN_H = ctypes.windll.user32.GetSystemMetrics(1)

BASE_DIR   = getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")
MODEL_URL  = ("https://storage.googleapis.com/mediapipe-models/"
              "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task")

APPS = {
    "Index Up":      ("Chrome",     "start chrome"),
    "Victory (V)":   ("Calculator", "calc.exe"),
    "Fist":          ("Play/Pause", None),
    "Thumbs Up":     ("Vol +",      None),
    "Thumbs Down":   ("Vol -",      None),
    "Shaka":         ("Notepad",    "notepad.exe"),
    "Fiksiki":       ("Close win",  "__close__"),
    "Rock":          ("Firefox",    "start firefox"),
    "Four Fingers":  ("Explorer",   "explorer.exe"),
    "Pistol":        ("VS Code",    "code"),
    "Three Fingers": ("Word",       "start winword"),
    "Pinky Finger":  ("Telegram",   "start telegram"),
    "OK Zero":       ("Close win",  "__close__"),
}

BG     = "#0d0d14"; BG2 = "#13131f"; BG3 = "#1a1a2e"
ACCENT = "#00e676"; ACCENT2 = "#00b0ff"; RED = "#ff5252"
YELLOW = "#ffd740"; TEXT = "#e0e0e0"; TEXT_DIM = "#666680"

CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),(0,17)
]
TIPS = [4, 8, 12, 16, 20]

def pinch_3d(lm, a, b, xy_thresh, z_thresh):
    dx = lm[a].x - lm[b].x
    dy = lm[a].y - lm[b].y
    dz = lm[a].z - lm[b].z
    return math.hypot(dx, dy) < xy_thresh and abs(dz) < z_thresh

def lm_dist(lm, a, b):
    return math.hypot(lm[a].x - lm[b].x, lm[a].y - lm[b].y)

def get_finger_states(lm):
    thumb_up = abs(lm[4].x - lm[0].x) > abs(lm[2].x - lm[0].x)
    fingers  = [lm[t].y < lm[p].y for t, p in zip([8,12,16,20],[6,10,14,18])]
    return [thumb_up] + fingers

def classify_gesture(fs, lm=None):
    t, i, m, r, p = fs
    if  t and  i and  m and  r and  p: return "Open Palm"
    if  t and not i and not m and not r and not p:
        if lm and lm[4].y > lm[0].y:   return "Thumbs Down"
        return "Thumbs Up"
    if not t and  i and not m and not r and not p: return "Index Up"
    if not t and  i and  m and not r and not p:    return "Victory (V)"
    if not t and not i and not m and not r and not p: return "Fist"
    if  t and not i and not m and not r and  p:    return "Shaka"
    if not t and  i and not m and not r and  p:    return "Rock"
    if not t and  i and  m and  r and  p:          return "Four Fingers"
    if  t and  i and not m and not r and not p:    return "Pistol"
    if not t and  i and  m and  r and not p:       return "Three Fingers"
    if not t and not i and not m and not r and  p: return "Pinky Finger"
    if  t and  i and  m and not r and not p:       return "Fiksiki"
    return "Unknown"

def is_ok(lm):
    return (lm_dist(lm, 4, 8) < 0.07
            and lm[12].y < lm[10].y
            and lm[16].y < lm[14].y
            and lm[20].y < lm[18].y)

def enhance(frame):
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(2.0, (8, 8))
    return cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)

def draw_hand(frame, lm, w, h):
    pts = [(int(l.x * w), int(l.y * h)) for l in lm]
    for a, b in CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (60, 180, 60), 2)
    for i, pt in enumerate(pts):
        cv2.circle(frame, pt, 6 if i in TIPS else 4, (255,255,255), -1)
        cv2.circle(frame, pt, 6 if i in TIPS else 4, (0,220,60), 2)

def launch_app(gesture):
    if gesture not in APPS: return None
    name, cmd = APPS[gesture]
    if cmd == "__close__":
        pyautogui.hotkey("alt", "tab"); time.sleep(0.3)
        pyautogui.hotkey("alt", "F4")
    elif cmd is None:
        if gesture == "Fist":         pyautogui.press("playpause")
        elif gesture == "Thumbs Up":
            for _ in range(5): pyautogui.press("volumeup")
        elif gesture == "Thumbs Down":
            for _ in range(5): pyautogui.press("volumedown")
    else:
        subprocess.Popen(cmd, shell=True)
    return name

class GestureBuffer:
    def __init__(self, confirm_n=3):
        self.confirm_n = confirm_n
        self._raw      = "---"
        self._streak   = 0
        self.confirmed = "---"

    def update(self, raw):
        if raw == self._raw:
            self._streak += 1
        else:
            self._raw    = raw
            self._streak = 1
        if self._streak >= self.confirm_n:
            self.confirmed = self._raw
        return self.confirmed

    def set_confirm(self, n):
        self.confirm_n = max(1, n)

class ControlMode:
    def __init__(self, profile_name=DEFAULT_SENS):
        self.cx         = SCREEN_W / 2
        self.cy         = SCREEN_H / 2
        self.t_click    = 0.
        self.t_rclick   = 0.
        self.t_scroll    = 0.
        self.prev_sy     = None      # базовая Y для скролла
        self.scroll_accum = 0.0     # накопитель дельты скролла
        self.locked      = False
        self.lock_start  = None
        self.pinch_was   = False
        self.rpinch_was  = False
        self.freeze_x    = None
        self.freeze_y    = None
        self._prev_ix    = None
        self._prev_iy    = None
        self._prev_t     = None
        self._velocity   = 0.0
        self._scrolling  = False     # флаг: прямо сейчас идёт скролл
        self.set_profile(profile_name)

    def set_profile(self, name):
        p = SENSITIVITY_PROFILES.get(name, SENSITIVITY_PROFILES[DEFAULT_SENS])
        (self.smooth, self.click_xy, self.click_z,
         self.pinch_cd, self.vel_thresh, _) = p

    def update(self, lm, second_lm):
        now     = time.time()
        actions = []

        # --- LOCK (вторая рука) ---
        if second_lm is not None:
            fu = sum([second_lm[8].y < second_lm[6].y,
                      second_lm[12].y < second_lm[10].y,
                      second_lm[16].y < second_lm[14].y,
                      second_lm[20].y < second_lm[18].y])
            if fu == 1:
                if self.lock_start is None: self.lock_start = now
                elif now - self.lock_start >= 2.0 and not self.locked:
                    self.locked = True
            else:
                self.locked = False; self.lock_start = None
        else:
            self.locked = False; self.lock_start = None

        # --- ДЕТЕКЦИЯ ЖЕСТОВ ---
        pn  = pinch_3d(lm, 8,  4, self.click_xy, self.click_z)   # большой + указательный = клик
        rpn = pinch_3d(lm, 12, 4, self.click_xy, self.click_z)   # большой + средний = правый клик
        scn = pinch_3d(lm, 16, 4, self.click_xy, self.click_z)   # большой + безымянный = скролл

        # Если активен скролл — выставляем флаг и запрещаем клики
        if scn:
            self._scrolling = True
        elif not scn:
            # сбрасываем флаг только когда пинч безымянного отпущен
            self._scrolling = False

        # --- РЕЖИМЫ УПРАВЛЕНИЯ ---
        if self.locked:
            actions.append("LOCK")
            self.prev_sy      = None
            self.scroll_accum = 0.0

        elif scn:
            # ================================================================
            # СКРОЛЛ — курсор заморожен, клики заблокированы
            # Отслеживаем lm[9] (основание среднего пальца).
            # Накапливаем дельту в scroll_accum и выстреливаем пачками
            # — это даёт сильный плавный скролл без дрожания.
            # ================================================================
            if self.freeze_x is None:
                self.freeze_x = self.cx
                self.freeze_y = self.cy
            pyautogui.moveTo(int(self.freeze_x), int(self.freeze_y))

            ref_y = lm[9].y

            if self.prev_sy is not None:
                raw_dy = self.prev_sy - ref_y   # >0 = рука вверх = скролл вверх
                self.scroll_accum += raw_dy * 4000  # накапливаем с сильным множителем

            self.prev_sy = ref_y

            # Выстреливаем когда накоплено хотя бы 1 тик
            if abs(self.scroll_accum) >= 1.0 and now - self.t_scroll > 0.016:
                ticks = int(self.scroll_accum)
                # Ограничиваем за один кадр до ±15 чтобы не улетало
                ticks = max(-100, min(100, ticks))
                pyautogui.scroll(ticks)
                self.scroll_accum -= ticks   # оставляем дробный остаток
                self.t_scroll = now
                actions.append("SCROLL " + ("▲" if ticks > 0 else "▼"))

        elif pn or rpn:
            # КЛИК — курсор замораживается
            self.prev_sy      = None
            self.scroll_accum = 0.0
            if self.freeze_x is None:
                self.freeze_x = self.cx; self.freeze_y = self.cy
            pyautogui.moveTo(int(self.freeze_x), int(self.freeze_y))

        else:
            # ОБЫЧНОЕ ДВИЖЕНИЕ КУРСОРА
            self.prev_sy      = None
            self.scroll_accum = 0.0
            self.freeze_x     = None; self.freeze_y = None

            mg = 0.08
            ix = max(0., min(1., (lm[8].x - mg) / (1 - 2 * mg)))
            iy = max(0., min(1., (lm[8].y - mg) / (1 - 2 * mg)))

            if self._prev_ix is not None and self._prev_t is not None:
                dt = now - self._prev_t
                if dt > 0:
                    self._velocity = math.hypot(ix - self._prev_ix,
                                                iy - self._prev_iy) / dt
            self._prev_ix = ix; self._prev_iy = iy; self._prev_t = now

            self.cx += (ix * SCREEN_W - self.cx) * self.smooth
            self.cy += (iy * SCREEN_H - self.cy) * self.smooth
            pyautogui.moveTo(int(self.cx), int(self.cy))

        # --- КЛИКИ (полностью заблокированы во время скролла) ---
        if not self._scrolling:
            hand_still = (self._velocity < self.vel_thresh)

            if pn and not self.pinch_was and now - self.t_click > self.pinch_cd:
                if hand_still or pn:
                    pyautogui.click()
                    self.t_click = now; actions.append("CLICK")

            if rpn and not self.rpinch_was and now - self.t_rclick > self.pinch_cd:
                if hand_still or rpn:
                    pyautogui.rightClick()
                    self.t_rclick = now; actions.append("R.CLICK")

        # Обновляем состояния пинчей в любом случае (чтобы не было ложного клика при отпускании)
        self.pinch_was  = pn
        self.rpinch_was = rpn

        return actions


class GestureEngine:
    def __init__(self, status_q, frame_q, sens_ref):
        self.status_q = status_q
        self.frame_q  = frame_q
        self.sens_ref = sens_ref
        self.running  = False
        self._thread  = None

    def start(self):
        self.running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self.running = False

    def _send(self, **kw):
        try: self.status_q.put_nowait(kw)
        except queue.Full: pass

    def _run(self):
        if not os.path.exists(MODEL_PATH):
            self._send(status="Downloading model (~9MB)...", color=YELLOW)
            try:
                urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
            except Exception as e:
                self._send(status=f"Download error: {e}", color=RED)
                self.running = False; return

        options = HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.65,
            min_hand_presence_confidence=0.65,
            min_tracking_confidence=0.65,
        )
        detector = HandLandmarker.create_from_options(options)

        cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
        if not cap.isOpened(): cap = cv2.VideoCapture(0, cv2.CAP_ANY)
        if not cap.isOpened():
            self._send(status="Camera not found!", color=RED)
            self.running = False; return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        ctrl          = ControlMode(self.sens_ref[0])
        g_buf         = GestureBuffer(SENSITIVITY_PROFILES[self.sens_ref[0]][5])
        mode          = "launcher"
        cur_gesture   = "---"; gest_start = None
        last_act_t    = 0.;    last_fired  = None
        last_actions  = [];    last_acts_t = 0.
        frame_n       = 0
        primary_wrist = None;  PRIMARY_LOST = 0
        prev_sens     = self.sens_ref[0]

        self._send(status="Running - LAUNCHER", color=ACCENT,
                   mode="launcher", gesture="---", sens=self.sens_ref[0])

        C_G = (0,220,60); C_W = (255,255,255); C_Y = (0,210,220)
        C_B = (220,120,30); C_D = (25,25,25); C_GR = (90,90,90)

        while self.running:
            cur_sens = self.sens_ref[0]
            if cur_sens != prev_sens:
                ctrl.set_profile(cur_sens)
                g_buf.set_confirm(SENSITIVITY_PROFILES[cur_sens][5])
                prev_sens = cur_sens

            ret, frame = cap.read()
            if not ret or frame is None or frame.size == 0:
                time.sleep(0.03); continue
            frame_n += 1
            frame = cv2.flip(frame, 1)
            h, w  = frame.shape[:2]

            proc   = enhance(frame) if frame_n % 3 == 0 else frame
            rgb    = cv2.cvtColor(proc, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = detector.detect_for_video(mp_img, int(time.time() * 1000))
            now    = time.time()

            if result.hand_landmarks:
                hands = result.hand_landmarks

                if primary_wrist is None:
                    pidx = 0
                else:
                    bi, bd = 0, 999.
                    for hi, hlm in enumerate(hands):
                        d = math.hypot(hlm[0].x - primary_wrist[0],
                                       hlm[0].y - primary_wrist[1])
                        if d < bd: bd, bi = d, hi
                    pidx = bi
                    PRIMARY_LOST = 0 if bd < PRIMARY_DIST else PRIMARY_LOST + 1
                    if PRIMARY_LOST >= PRIMARY_RESET:
                        primary_wrist = None; PRIMARY_LOST = 0

                lm            = hands[pidx]
                primary_wrist = (lm[0].x, lm[0].y)
                second_lm     = next((hlm for hi, hlm in enumerate(hands)
                                      if hi != pidx), None)

                draw_hand(frame, lm, w, h)
                fs          = get_finger_states(lm)
                raw_gesture = "OK Zero" if is_ok(lm) else classify_gesture(fs, lm)
                detected    = g_buf.update(raw_gesture)

                if mode == "control":
                    acts = ctrl.update(lm, second_lm)
                    if acts: last_actions = acts; last_acts_t = now
                    if detected != cur_gesture:
                        cur_gesture = detected; gest_start = now
                    if (cur_gesture == "Open Palm" and gest_start
                            and now - gest_start >= HOLD_SECONDS):
                        mode = "launcher"; cur_gesture = "---"
                        gest_start = None; last_fired = None
                        self._send(status="Running - LAUNCHER", color=ACCENT,
                                   mode="launcher", gesture="---")
                    disp = last_actions if now - last_acts_t < 0.7 else []

                    ov = frame.copy()
                    cv2.rectangle(ov, (0,0), (w, 80), (10,10,40), -1)
                    cv2.addWeighted(ov, 0.65, frame, 0.35, 0, frame)
                    cv2.putText(frame, "CONTROL  |  Index = cursor",
                                (15,28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, C_B, 2, cv2.LINE_AA)
                    cv2.putText(frame,
                                "Thumb+Idx=CLICK  Thumb+Mid=R.CLICK  Thumb+Ring=SCROLL  2nd hand=LOCK  Palm 2s=BACK",
                                (15,52), cv2.FONT_HERSHEY_SIMPLEX, 0.34, C_W, 1, cv2.LINE_AA)
                    cv2.putText(frame, f"[{cur_sens}]",
                                (w-130, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, C_Y, 1, cv2.LINE_AA)
                    vel_pct = min(1.0, ctrl._velocity / max(ctrl.vel_thresh, 0.001))
                    bar_w   = 120; bx = w - bar_w - 10; by = 40
                    cv2.rectangle(frame, (bx, by), (bx+bar_w, by+8), C_GR, -1)
                    col_vel = C_G if vel_pct < 0.6 else ((0,140,255) if vel_pct < 0.9 else (0,50,255))
                    cv2.rectangle(frame, (bx, by), (bx+int(bar_w*vel_pct), by+8), col_vel, -1)
                    cv2.putText(frame, "speed", (bx, by-4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.32, C_GR, 1, cv2.LINE_AA)
                    if disp:
                        cv2.putText(frame, "  ".join(disp), (15, h-38),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, C_Y, 2, cv2.LINE_AA)
                    fx = int(ctrl.cx / SCREEN_W * w)
                    fy = int(ctrl.cy / SCREEN_H * h)
                    col = (0,80,255) if ctrl.locked else C_B
                    cv2.circle(frame, (fx,fy), 13, col, 2)
                    cv2.circle(frame, (fx,fy), 3, C_W, -1)
                    if ctrl.locked:
                        cv2.putText(frame, "LOCK", (fx+16, fy+5),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,80,255), 2, cv2.LINE_AA)
                    self._send(mode="control", gesture=detected, sens=cur_sens,
                               action="  ".join(disp) if disp else "")

                else:  # LAUNCHER
                    if detected != cur_gesture:
                        cur_gesture = detected; gest_start = now; last_fired = None
                    held = now - gest_start if gest_start else 0
                    prog = min(held / HOLD_SECONDS, 1.0)
                    cool = max(0., COOLDOWN_SECONDS - (now - last_act_t))

                    if (cur_gesture == "Open Palm" and prog >= 1.
                            and last_fired != "Open Palm"):
                        mode = "control"; cur_gesture = "---"
                        gest_start = None; last_fired = None; last_act_t = now
                        self._send(status="Running - CONTROL", color=ACCENT2,
                                   mode="control", gesture="---")
                    elif (prog >= 1.
                          and cur_gesture not in ("Open Palm","Unknown","---","No Hand")
                          and cool == 0. and last_fired != cur_gesture):
                        name = launch_app(cur_gesture)
                        last_act_t = now; last_fired = cur_gesture
                        if name: self._send(action=f"Launched: {name}")

                    ov = frame.copy()
                    cv2.rectangle(ov, (0,0), (w, 96), C_D, -1)
                    cv2.addWeighted(ov, 0.6, frame, 0.4, 0, frame)
                    cv2.putText(frame, f"LAUNCHER  |  {cur_gesture}",
                                (15,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, C_G, 2, cv2.LINE_AA)
                    cv2.putText(frame, f"[{cur_sens}]",
                                (w-130, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, C_Y, 1, cv2.LINE_AA)
                    s2 = (f"Cooldown {cool:.1f}s" if cool > 0 else
                          f"Hold {int(prog*100)}%..." if prog > 0 else "Hold 2s to launch")
                    cv2.putText(frame, s2, (15,58),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.54,
                                C_Y if cool > 0 else C_W, 1, cv2.LINE_AA)
                    bx, by, bw2, bh = 15, 74, w - 20, 10
                    cv2.rectangle(frame, (bx,by), (bx+bw2,by+bh), C_GR, -1)
                    f2 = int(bw2 * prog)
                    if f2 > 0:
                        cv2.rectangle(frame, (bx,by), (bx+f2,by+bh),
                                      C_Y if prog < 1 else C_G, -1)
                    cv2.rectangle(frame, (bx,by), (bx+bw2,by+bh), C_W, 1)
                    self._send(mode="launcher", gesture=detected, prog=prog,
                               cool=cool, sens=cur_sens)

            else:
                cur_gesture = "No Hand"; gest_start = None
                g_buf.update("No Hand")
                PRIMARY_LOST += 1
                if PRIMARY_LOST >= PRIMARY_RESET:
                    primary_wrist = None; PRIMARY_LOST = 0
                cool = max(0., COOLDOWN_SECONDS - (now - last_act_t))
                self._send(mode=mode, gesture="No Hand", prog=0., cool=cool,
                           sens=cur_sens)

            try:
                self.frame_q.put_nowait(frame.copy())
            except queue.Full:
                pass

        detector.close(); cap.release()
        self._send(status="Stopped", color=TEXT_DIM, mode=None, gesture="---")
        self.running = False


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Gesture Control PRO  v3.0")
        self.geometry("560x720")
        self.resizable(False, False)
        self.configure(bg=BG)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self._sens = [DEFAULT_SENS]
        self.status_q = queue.Queue()
        self.frame_q  = queue.Queue(maxsize=2)
        self.engine   = GestureEngine(self.status_q, self.frame_q, self._sens)

        self._build_ui()
        self._poll()
        self._show_cam()

    def _build_ui(self):
        hdr = tk.Frame(self, bg=BG3, height=80)
        hdr.pack(fill="x"); hdr.pack_propagate(False)
        tk.Label(hdr, text="✋  GESTURE CONTROL PRO",
                 font=("Segoe UI", 18, "bold"), fg=ACCENT, bg=BG3
                 ).pack(side="left", padx=20, pady=20)
        tk.Label(hdr, text="v3.0", font=("Segoe UI", 9),
                 fg=TEXT_DIM, bg=BG3).pack(side="right", padx=16, pady=30)

        sf = tk.Frame(self, bg=BG2, pady=12); sf.pack(fill="x", padx=16, pady=(12,0))
        tk.Label(sf, text="STATUS", font=("Segoe UI", 8, "bold"),
                 fg=TEXT_DIM, bg=BG2).pack(anchor="w", padx=12)
        self.lbl_status = tk.Label(sf, text="Not running",
                                   font=("Segoe UI", 13, "bold"), fg=TEXT_DIM, bg=BG2)
        self.lbl_status.pack(anchor="w", padx=12, pady=(2, 8))

        row = tk.Frame(self, bg=BG); row.pack(fill="x", padx=16, pady=6)
        self._stat_card(row, "MODE",    "-",   "mode_lbl").pack(side="left", expand=True, fill="both", padx=(0,6))
        self._stat_card(row, "GESTURE", "---", "gest_lbl").pack(side="left", expand=True, fill="both", padx=(6,0))

        pf = tk.Frame(self, bg=BG2, pady=10); pf.pack(fill="x", padx=16, pady=(0,6))
        tk.Label(pf, text="GESTURE HOLD", font=("Segoe UI", 8, "bold"),
                 fg=TEXT_DIM, bg=BG2).pack(anchor="w", padx=12)
        self.progress = ttk.Progressbar(pf, length=500, mode="determinate", maximum=100)
        self.progress.pack(padx=12, pady=(4,4))
        self.lbl_action = tk.Label(pf, text="", font=("Segoe UI", 10), fg=YELLOW, bg=BG2)
        self.lbl_action.pack(anchor="w", padx=12, pady=(0,4))

        sf2 = tk.Frame(self, bg=BG2, pady=10); sf2.pack(fill="x", padx=16, pady=(0,6))
        tk.Label(sf2, text="SENSITIVITY", font=("Segoe UI", 8, "bold"),
                 fg=TEXT_DIM, bg=BG2).pack(anchor="w", padx=12)
        btn_row = tk.Frame(sf2, bg=BG2); btn_row.pack(padx=8, pady=(4,4), fill="x")
        self._sens_btns = {}
        for name, color in [("Precise", ACCENT2), ("Normal", ACCENT), ("Fast", YELLOW)]:
            b = tk.Button(btn_row, text=name,
                          font=("Segoe UI", 11, "bold"),
                          fg=BG, bg=color,
                          activebackground=color, activeforeground=BG,
                          bd=0, padx=18, pady=8, cursor="hand2",
                          command=lambda n=name: self._set_sens(n))
            b.pack(side="left", padx=4)
            self._sens_btns[name] = b
        self.lbl_sens = tk.Label(sf2, text=f"Current: {DEFAULT_SENS}",
                                 font=("Segoe UI", 9), fg=TEXT, bg=BG2)
        self.lbl_sens.pack(anchor="w", padx=12, pady=(2,4))
        self._highlight_sens(DEFAULT_SENS)

        bf = tk.Frame(self, bg=BG); bf.pack(pady=10)
        self.btn = tk.Button(bf, text="▶  START",
                             font=("Segoe UI", 14, "bold"),
                             fg=BG, bg=ACCENT,
                             activebackground="#00c853", activeforeground=BG,
                             bd=0, padx=32, pady=14, cursor="hand2",
                             command=self._toggle)
        self.btn.pack()

        tf = tk.Frame(self, bg=BG2); tf.pack(fill="both", expand=True, padx=16, pady=(4,0))
        tk.Label(tf, text="GESTURES  ->  ACTIONS",
                 font=("Segoe UI", 9, "bold"), fg=TEXT_DIM, bg=BG2
                 ).pack(anchor="w", padx=12, pady=(8,4))

        style = ttk.Style(); style.theme_use("clam")
        style.configure("D.Treeview", background=BG3, foreground=TEXT,
                        fieldbackground=BG3, borderwidth=0, rowheight=24,
                        font=("Segoe UI", 9))
        style.configure("D.Treeview.Heading", background=BG, foreground=TEXT_DIM,
                        font=("Segoe UI", 9, "bold"), borderwidth=0)
        style.map("D.Treeview", background=[("selected", "#1e3050")])

        tree_frame = tk.Frame(tf, bg=BG2)
        tree_frame.pack(fill="both", expand=True, padx=8, pady=(0,8))
        self.tree = ttk.Treeview(tree_frame, columns=("g","a","m"),
                                 show="headings", style="D.Treeview", height=12)
        for col, txt, width in [("g","Gesture",170),("a","Action",140),("m","Mode",100)]:
            self.tree.heading(col, text=txt)
            self.tree.column(col, width=width, anchor="w")

        rows = [
            ("Open Palm 2s","-> CONTROL","Launcher"),("Index Up","Chrome","Launcher"),
            ("Victory V","Calculator","Launcher"),("Fist","Play/Pause","Launcher"),
            ("Thumbs Up","Volume +","Launcher"),("Thumbs Down","Volume -","Launcher"),
            ("Shaka","Notepad","Launcher"),("Rock","Firefox","Launcher"),
            ("4 Fingers","Explorer","Launcher"),("Pistol","VS Code","Launcher"),
            ("3 Fingers","Word","Launcher"),("Pinky","Telegram","Launcher"),
            ("OK / Zero","Close window","Launcher"),("Fiksiki","Close window","Launcher"),
            ("Index","Cursor","Control"),("Thumb+Index","Left Click","Control"),
            ("Thumb+Middle","Right Click","Control"),("Thumb+Ring","Scroll","Control"),
            ("2nd hand 1 finger 2s","Lock cursor","Control"),
            ("Open Palm 2s","-> Launcher","Control"),
        ]
        for i, (g, a, m) in enumerate(rows):
            self.tree.insert("", "end", values=(g, a, m),
                             tags=("odd" if i % 2 else "even",))
        self.tree.tag_configure("odd",  background=BG3)
        self.tree.tag_configure("even", background="#161628")
        self.tree.pack(fill="both", expand=True)

        ftr = tk.Frame(self, bg=BG, pady=6); ftr.pack(fill="x")
        tk.Label(ftr, text="Close camera: Q  |  Exit: close this window",
                 font=("Segoe UI", 8), fg=TEXT_DIM, bg=BG).pack()

    def _stat_card(self, parent, title, value, attr):
        f = tk.Frame(parent, bg=BG2, pady=10)
        tk.Label(f, text=title, font=("Segoe UI", 8, "bold"),
                 fg=TEXT_DIM, bg=BG2).pack(anchor="w", padx=12)
        lbl = tk.Label(f, text=value, font=("Segoe UI", 16, "bold"),
                       fg=TEXT, bg=BG2)
        lbl.pack(anchor="w", padx=12, pady=(2,8))
        setattr(self, attr, lbl); return f

    def _set_sens(self, name):
        self._sens[0] = name
        self._highlight_sens(name)
        self.lbl_sens.config(text=f"Current: {name}")

    def _highlight_sens(self, active):
        colors = {"Precise": ACCENT2, "Normal": ACCENT, "Fast": YELLOW}
        for name, btn in self._sens_btns.items():
            if name == active:
                btn.config(relief="sunken", bd=2)
            else:
                btn.config(bg=colors[name], relief="flat", bd=0)

    def _toggle(self):
        if self.engine.running:
            self.engine.stop()
            self.btn.config(text="▶  START", bg=ACCENT, activebackground="#00c853")
            self.lbl_status.config(text="Stopped", fg=TEXT_DIM)
        else:
            self.engine = GestureEngine(self.status_q, self.frame_q, self._sens)
            self.engine.start()
            self.btn.config(text="■  STOP", bg=RED, activebackground="#c62828")
            self.lbl_status.config(text="Starting...", fg=YELLOW)

    def _show_cam(self):
        try:
            frame = self.frame_q.get_nowait()
            win = "Gesture Control PRO - Camera"
            if not hasattr(self, "_cam_inited"):
                cv2.namedWindow(win, cv2.WINDOW_NORMAL)
                cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN)
                self._cam_inited = True
            cv2.imshow(win, frame)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                self.engine.stop()
                cv2.destroyAllWindows()
                if hasattr(self, "_cam_inited"):
                    del self._cam_inited
        except queue.Empty:
            if not self.engine.running:
                cv2.destroyAllWindows()
                if hasattr(self, "_cam_inited"):
                    del self._cam_inited
        self.after(16, self._show_cam)

    def _poll(self):
        try:
            while True:
                msg = self.status_q.get_nowait()
                if "status" in msg:
                    self.lbl_status.config(text=msg["status"], fg=msg.get("color", TEXT))
                if "mode" in msg and msg["mode"]:
                    self.mode_lbl.config(
                        text="LAUNCHER" if msg["mode"] == "launcher" else "CONTROL",
                        fg=ACCENT if msg["mode"] == "launcher" else ACCENT2)
                if "gesture" in msg:
                    self.gest_lbl.config(text=msg["gesture"])
                if "prog" in msg:
                    self.progress["value"] = msg["prog"] * 100
                if "action" in msg:
                    self.lbl_action.config(text=msg.get("action", ""))
                if "sens" in msg:
                    self.lbl_sens.config(text=f"Current: {msg['sens']}")
                if not self.engine.running and msg.get("mode") is None:
                    self.btn.config(text="▶  START", bg=ACCENT,
                                    activebackground="#00c853")
        except queue.Empty:
            pass
        self.after(80, self._poll)

    def _on_close(self):
        self.engine.stop()
        time.sleep(0.3)
        cv2.destroyAllWindows()
        self.destroy()


if __name__ == "__main__":
    App().mainloop()