"""
Fire & Energy Trail — Open-Palm Intensity Edition
-------------------------------------------------------------------
Fire only ignites when your palm is open — the more you spread your
fingers, the more intense it gets. Closed fist / relaxed hand = no fire.
Built on MediaPipe hand tracking (Tasks API).

HOW OPENNESS IS DETECTED:
  We measure how far each fingertip sits from the palm center, relative
  to the size of your hand (so it works whether your hand is close to or
  far from the camera). A closed fist gives a low ratio, a fully spread
  hand gives a high ratio. Below OPEN_THRESHOLD = no fire. Between
  OPEN_THRESHOLD and OPEN_MAX, intensity scales up smoothly.

HOW PALM-FACING IS DETECTED:
  Fire only ignites when your PALM faces the camera, not the back of
  your hand. This uses simple vector geometry: the direction from wrist
  to middle-knuckle, crossed with the direction from pinky-knuckle to
  index-knuckle, flips sign depending on which side of your hand faces
  the camera. If it's backwards for you (fire triggers on the back of
  your hand instead), flip PALM_SIGN below from 1 to -1. Watch the
  "Palm facing camera" / "Back of hand" readout on screen to check.

  Everyone's hand proportions differ a bit, so if fire triggers too
  easily (or not easily enough), tune OPEN_THRESHOLD / OPEN_MAX below.
  Watch the "Openness" percentage in the top-left while testing.

PERFORMANCE NOTES:
  1. Hand detection runs every other frame (DETECT_EVERY_N) to roughly
     halve the most expensive operation in the loop.
  2. The glow canvas renders at reduced resolution, then upscales for
     display — blur cost scales with pixel count.
  3. Particle count is capped and tuned down.
  4. Camera capture resolution is 640x480.

Controls:
  M  - toggle mode: FIRE <-> ENERGY
  C  - clear the canvas
  S  - screenshot (saved to screenshots/)
  Q / ESC - quit
"""

import cv2
import numpy as np
import random
import math
import time
import os
import urllib.request

import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)

# ---------------------------------------------------------------------------
# Tunables
# ---------------------------------------------------------------------------

CAPTURE_W, CAPTURE_H = 640, 480
CANVAS_SCALE = 0.4
MAX_PARTICLES = 300
MAX_HANDS = 1                       # set to 2 if you want both hands tracked
DETECT_EVERY_N = 2                  # run hand detection every Nth frame

OPEN_THRESHOLD = 0.85               # openness ratio below this = no fire
OPEN_MAX = 1.55                     # openness ratio at/above this = full intensity

PALM_SIGN = 1                       # flip to -1 if fire triggers on the BACK of
                                     # your hand instead of the palm (see below)

# ---------------------------------------------------------------------------
# Model download (one-time)
# ---------------------------------------------------------------------------

MODEL_PATH = "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)

if not os.path.exists(MODEL_PATH):
    print("Downloading hand-tracking model (one-time, ~10MB)...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Model downloaded.")

# ---------------------------------------------------------------------------
# Hand landmarker setup
# ---------------------------------------------------------------------------

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=RunningMode.VIDEO,
    num_hands=MAX_HANDS,
    min_hand_detection_confidence=0.6,
    min_tracking_confidence=0.6,
)
landmarker = HandLandmarker.create_from_options(options)

# Landmark indices (MediaPipe hand model)
WRIST = 0
FINGER_TIPS = [4, 8, 12, 16, 20]        # thumb, index, middle, ring, pinky
PALM_REF_POINTS = [0, 5, 9, 13, 17]     # wrist + all finger MCP joints
SIZE_REF_A, SIZE_REF_B = 0, 9           # wrist -> middle-finger MCP = hand size

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_H)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

FRAME_W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
FRAME_H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

CANVAS_W = max(2, int(FRAME_W * CANVAS_SCALE))
CANVAS_H = max(2, int(FRAME_H * CANVAS_SCALE))

os.makedirs("screenshots", exist_ok=True)

# ---------------------------------------------------------------------------
# Color palettes (BGR)
# ---------------------------------------------------------------------------

PALETTES = {
    "FIRE": [
        (255, 255, 255),
        (60, 220, 255),
        (0, 150, 255),
        (0, 60, 220),
        (0, 0, 90),
    ],
    "ENERGY": [
        (255, 255, 255),
        (255, 220, 80),
        (255, 120, 0),
        (200, 0, 150),
        (90, 0, 60),
    ],
}

mode = "FIRE"


def lerp_color(c1, c2, t):
    return tuple(int(c1[i] + (c2[i] - c1[i]) * t) for i in range(3))


def get_particle_color(age_frac, palette):
    stops = PALETTES[palette]
    n = len(stops) - 1
    scaled = age_frac * n
    idx = min(int(scaled), n - 1)
    local_t = scaled - idx
    return lerp_color(stops[idx], stops[idx + 1], local_t)


# ---------------------------------------------------------------------------
# Particle system (coordinates live in CANVAS space)
# ---------------------------------------------------------------------------

class Particle:
    __slots__ = ("x", "y", "vx", "vy", "life", "max_life", "size", "phase", "freq")

    def __init__(self, x, y, vx, vy, life, size):
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.life = life
        self.max_life = life
        self.size = size
        self.phase = random.uniform(0, 2 * math.pi)   # flicker phase
        self.freq = random.uniform(0.25, 0.5)          # flicker speed

    def update(self):
        self.phase += self.freq
        sway = math.sin(self.phase) * 0.35             # gentle side-to-side flicker
        self.x += self.vx + sway
        self.y += self.vy
        self.vy -= 0.22       # buoyancy: flame accelerates upward as it rises
        self.vx *= 0.94
        self.vy *= 0.97       # drag caps top speed
        self.life -= 1

    def alive(self):
        return self.life > 0

    def age_frac(self):
        return 1.0 - (self.life / self.max_life)


particles = []
glow_canvas = np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.float32)
FADE = 0.88

FLAME_CONE = 0.55  # radians either side of straight-up; real fire doesn't spray sideways


def spawn_particles(cx, cy, intensity, count):
    """cx, cy are in CANVAS space. intensity in [0,1] scales spread/size/life.
    Velocities are biased in a narrow upward cone, like real flame licks,
    rather than a full 360-degree firework burst."""
    for _ in range(count):
        # angle measured from straight-up (-90deg in screen coords), narrow cone
        cone = FLAME_CONE * (0.5 + 0.5 * intensity)
        angle = -math.pi / 2 + random.uniform(-cone, cone)
        speed = random.uniform(0.6, 1.4) + intensity * 1.2
        vx = math.cos(angle) * speed * 0.5
        vy = math.sin(angle) * speed
        life = random.randint(16, 30) + int(intensity * 12)
        size = (random.uniform(3.0, 6.0) + intensity * 3.5) * CANVAS_SCALE / 0.4
        particles.append(Particle(cx, cy, vx, vy, life, size))


def draw_particles(canvas, palette):
    for p in particles:
        age = p.age_frac()
        color = get_particle_color(age, palette)
        alpha = max(0.0, 1.0 - age)

        # flame-tongue shape: narrow + tall near the base, widens slightly
        # mid-life, then shrinks to a wisp near the end
        taper = math.sin(min(age * 1.3, 1.0) * math.pi)  # 0 -> 1 -> 0 across life
        width = max(1, int(p.size * (0.5 + 0.5 * taper) * 0.7))
        height = max(1, int(p.size * (1.0 + taper * 0.8)))

        # orient the flame tongue along its current velocity direction
        angle_deg = math.degrees(math.atan2(p.vy, p.vx)) + 90

        cv2.ellipse(
            canvas,
            (int(p.x), int(p.y)),
            (width, height),
            angle_deg,
            0, 360,
            tuple(c * alpha for c in color),
            -1,
            lineType=cv2.LINE_AA,
        )


def compute_hand_state(hand_landmarks):
    """Returns (palm_x, palm_y, tip_points, intensity, openness, facing_camera)
    in FULL FRAME pixel space (except facing_camera, which is a bool)."""
    pts = [(lm.x * FRAME_W, lm.y * FRAME_H) for lm in hand_landmarks]

    palm_x = sum(pts[i][0] for i in PALM_REF_POINTS) / len(PALM_REF_POINTS)
    palm_y = sum(pts[i][1] for i in PALM_REF_POINTS) / len(PALM_REF_POINTS)

    hand_size = math.hypot(
        pts[SIZE_REF_A][0] - pts[SIZE_REF_B][0],
        pts[SIZE_REF_A][1] - pts[SIZE_REF_B][1],
    )
    hand_size = max(hand_size, 10.0)

    tip_points = [pts[i] for i in FINGER_TIPS]
    spread = sum(math.hypot(tx - palm_x, ty - palm_y) for tx, ty in tip_points) / len(tip_points)

    openness = spread / hand_size
    intensity = (openness - OPEN_THRESHOLD) / max(OPEN_MAX - OPEN_THRESHOLD, 1e-6)
    intensity = max(0.0, min(1.0, intensity))

    # --- palm orientation (front vs back of hand facing the camera) ---
    # v1: wrist -> middle-finger knuckle (the hand's "up" axis)
    # v2: pinky knuckle -> index knuckle (the hand's "across" axis)
    # The z-component of their cross product flips sign when the hand
    # rotates ~180 degrees around v1, which is exactly what happens when
    # you turn your palm to show the back of your hand instead.
    wrist = hand_landmarks[WRIST]
    middle_mcp = hand_landmarks[9]
    index_mcp = hand_landmarks[5]
    pinky_mcp = hand_landmarks[17]

    v1x, v1y = middle_mcp.x - wrist.x, middle_mcp.y - wrist.y
    v2x, v2y = index_mcp.x - pinky_mcp.x, index_mcp.y - pinky_mcp.y
    cross_z = v1x * v2y - v1y * v2x

    facing_camera = (cross_z * PALM_SIGN) > 0

    return palm_x, palm_y, tip_points, intensity, openness, facing_camera


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

print("Open-Palm Fire running. Open your hand to ignite it. M: mode  C: clear  S: screenshot  Q: quit")

last_time = time.time()
start_time = last_time
fps_smooth = 0.0
frame_counter = 0

# per-hand last known state, in FULL FRAME pixel space
hand_state = {}  # idx -> {'palm': (x,y), 'tips': [...], 'intensity': f, 'time': t}
display_facing = None

while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame = cv2.flip(frame, 1)

    now = time.time()
    frame_dt = now - last_time
    last_time = now
    fps = 1.0 / frame_dt if frame_dt > 0 else 0.0
    fps_smooth = fps_smooth * 0.9 + fps * 0.1

    frame_counter += 1
    active_hands = set()
    display_openness = 0.0
    display_facing = None

    if frame_counter % DETECT_EVERY_N == 0:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int((now - start_time) * 1000)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        if result.hand_landmarks:
            for idx, hand_landmarks in enumerate(result.hand_landmarks):
                active_hands.add(idx)
                palm_x, palm_y, tips, intensity, openness, facing = compute_hand_state(hand_landmarks)
                if not facing:
                    intensity = 0.0  # back of hand facing camera -> no fire, regardless of spread
                hand_state[idx] = {
                    "palm": (palm_x, palm_y),
                    "tips": tips,
                    "intensity": intensity,
                    "time": now,
                }
                display_openness = max(display_openness, openness)
                display_facing = facing

        for idx in list(hand_state.keys()):
            if idx not in active_hands:
                del hand_state[idx]

    # spawn particles every frame (detected or skipped) based on latest known state
    for idx, state in hand_state.items():
        intensity = state["intensity"]
        if intensity <= 0.0:
            continue  # closed/relaxed hand -> no fire

        px, py = state["palm"]
        pcx, pcy = px * CANVAS_SCALE, py * CANVAS_SCALE

        # fire emits only from the palm center -- more open = more/bigger flames
        palm_count = 2 + int(intensity * 5)
        spawn_particles(pcx, pcy, intensity, palm_count)

    particles[:] = [p for p in particles if p.alive()]
    for p in particles:
        p.update()
    if len(particles) > MAX_PARTICLES:
        particles[:] = particles[-MAX_PARTICLES:]

    glow_canvas *= FADE

    temp = np.zeros_like(glow_canvas)
    draw_particles(temp, mode)
    glow_canvas += temp

    glow_blurred = cv2.GaussianBlur(glow_canvas, (0, 0), sigmaX=2.5, sigmaY=2.5)
    glow_small = np.clip(glow_canvas * 0.85 + glow_blurred * 0.55, 0, 255).astype(np.uint8)
    glow_display = cv2.resize(glow_small, (FRAME_W, FRAME_H), interpolation=cv2.INTER_LINEAR)

    output = cv2.addWeighted(frame, 1.0, glow_display, 1.0, 0)

    cv2.putText(output, f"Mode: {mode}   FPS: {fps_smooth:.0f}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    if display_openness > 0:
        cv2.putText(output, f"Openness: {display_openness:.2f}", (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 255, 200), 2, cv2.LINE_AA)
    if display_facing is not None:
        facing_text = "Palm facing camera" if display_facing else "Back of hand (no fire)"
        facing_color = (100, 255, 100) if display_facing else (100, 100, 255)
        cv2.putText(output, facing_text, (20, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, facing_color, 2, cv2.LINE_AA)
    cv2.putText(output, "M: mode  C: clear  S: screenshot  Q: quit", (20, FRAME_H - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)

    cv2.imshow("Open-Palm Fire", output)

    key = cv2.waitKey(1) & 0xFF
    if key in (ord('q'), 27):
        break
    elif key == ord('m'):
        mode = "ENERGY" if mode == "FIRE" else "FIRE"
    elif key == ord('c'):
        particles.clear()
        glow_canvas[:] = 0
    elif key == ord('s'):
        fname = f"screenshots/trail_{int(time.time())}.png"
        cv2.imwrite(fname, output)
        print(f"Saved {fname}")

cap.release()
cv2.destroyAllWindows()