#import the neessaery libraries
import math
import os
import sys
import time
import urllib.request
#mediapipe libraries- for pose detection
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision

#model creation
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "pose_landmarker_lite.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)

#Marks the landmarks needed to make the angle calculations- numbers assigned by pose estimation library
LM_LEFT_HIP = 23
LM_RIGHT_HIP = 24
LM_LEFT_KNEE = 25
LM_RIGHT_KNEE = 26
LM_LEFT_ANKLE = 27
LM_RIGHT_ANKLE = 28

# creates skeletal joint connections
POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),       # shoulders + arms
    (11, 23), (12, 24), (23, 24),                           # torso
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),       # left leg + foot
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),       # right leg + foot
]

#threshold angles (degrees)
UP_THRESHOLD = 160.0
DOWN_THRESHOLD = 100.0
DEPTH_THRESHOLD = 80.0        # angle below which border turns green
BORDER_THICKNESS = 100         # thickness of the border in pixels
CUE_LINGER_SECONDS = 2.0     # length of time that cues remain displayed on the screen
VISIBILITY_MIN = 0.5          # minimum visibility


#function: ensure that the camera is able to detect the body model
def ensure_model():
    if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 0:
        return
    os.makedirs(MODEL_DIR, exist_ok=True)
    print(f"Fetching pose model (~6 MB) from {MODEL_URL}")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print(f"  saved to {MODEL_PATH} ({os.path.getsize(MODEL_PATH) // 1024} KB)")
    except Exception as e:
        print(f"ERROR: failed to download model: {e}")
        sys.exit(1)

#math that determines knee angle- this will be used to calculate depth
def angle_at_vertex(a, v, b):
    ax, ay = a[0] - v[0], a[1] - v[1]
    bx, by = b[0] - v[0], b[1] - v[1]
    cross = ax * by - ay * bx
    dot = ax * bx + ay * by
    return math.degrees(math.atan2(abs(cross), dot))

def lm_point(lm, idx, w, h):
    p = lm[idx]
    if getattr(p, "visibility", 1.0) < VISIBILITY_MIN:
        return None
    return (p.x * w, p.y * h)

#function that returns the knee angle
def leg_knee_angle(lm, w, h, hip_i, knee_i, ankle_i):
    hip = lm_point(lm, hip_i, w, h)
    knee = lm_point(lm, knee_i, w, h)
    ankle = lm_point(lm, ankle_i, w, h)
    if hip and knee and ankle:
        return angle_at_vertex(hip, knee, ankle)
    return None

#Computation of knee angle
def compute_knee_angle(lm, w, h):
    r = leg_knee_angle(lm, w, h, LM_RIGHT_HIP, LM_RIGHT_KNEE, LM_RIGHT_ANKLE)
    l = leg_knee_angle(lm, w, h, LM_LEFT_HIP, LM_LEFT_KNEE, LM_LEFT_ANKLE)
    if r is not None and l is not None:
        return (r + l) / 2.0
    return r if r is not None else l

#Rep counter
class RepCounter:
    def __init__(self):
        self.reps = 0
        self.state = "UP"
        self.min_angle_in_rep = 999.0
        self.good_depth = False   # True while lifter is at or below depth threshold
        self.last_cue = ""
        self.last_cue_at = 0.0

    def update(self, angle):
        if angle is None:
            return
        if self.state == "UP":
            self.good_depth = False
            if angle < DOWN_THRESHOLD:
                self.state = "DOWN"
                self.min_angle_in_rep = angle
        else:  # DOWN
            if angle < self.min_angle_in_rep:
                self.min_angle_in_rep = angle
            # Turn border green once depth threshold is crossed
            if angle <= DEPTH_THRESHOLD:
                self.good_depth = True
            if angle > UP_THRESHOLD:
                self.state = "UP"
                self.reps += 1
                self.good_depth = False
                self.min_angle_in_rep = 999.0

    def reset(self):
        self.reps = 0
        self.state = "UP"
        self.min_angle_in_rep = 999.0
        self.good_depth = False
        self.last_cue = ""
        self.last_cue_at = 0.0

#draws the points and skeleton on the screen that follows the detected body
def draw_landmarks(frame, lm, w, h):
    pts = {}
    for i, p in enumerate(lm):
        if getattr(p, "visibility", 1.0) >= VISIBILITY_MIN:
            pts[i] = (int(p.x * w), int(p.y * h))
    for a, b in POSE_CONNECTIONS:
        if a in pts and b in pts:
            cv2.line(frame, pts[a], pts[b], (0, 255, 0), 2)
    for x, y in pts.values():
        cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)

def draw_border(frame, good_depth):
    """Draw a thick border around the frame: green at depth, red otherwise."""
    h, w = frame.shape[:2]
    color = (0, 200, 0) if good_depth else (0, 0, 220)
    t = BORDER_THICKNESS
    cv2.rectangle(frame, (0, 0), (w - 1, h - 1), color, t)

def draw_hud(frame, reps, angle, state, paused, fps):
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (frame.shape[1], 76), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    angle_str = f"{angle:.0f} deg" if angle is not None else "--"
    line1 = f"Reps: {reps}    Angle: {angle_str}    State: {state}    FPS: {fps:.1f}"
    cv2.putText(frame, line1, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    if paused:
        h, w = frame.shape[:2]
        cv2.putText(frame, "PAUSED", (w // 2 - 90, h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)

#main function
def main():
    ensure_model()

    options = mp_vision.PoseLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = None
    for backend in (cv2.CAP_DSHOW, cv2.CAP_ANY):
        c = cv2.VideoCapture(0, backend)
        if c.isOpened():
            ok, _ = c.read()
            if ok:
                cap = c
                break
        c.release()
    if cap is None:
        print("ERROR: could not open webcam (device 0).")
        print("  Check that no other app is using the camera, and that")
        print("  Settings > Privacy > Camera > 'Allow desktop apps' is ON.")
        sys.exit(1)

    counter = RepCounter()
    paused = False
    last_angle = None
    last_landmarks = None
    last_ts = time.time()
    start_ts = time.time()
    fps = 0.0

    window_name = "Squat Tracker - q quit | r reset | p pause"
    print("Window opened. Focus it and press 'q' to quit, 'r' to reset, 'p' to pause.")

    with mp_vision.PoseLandmarker.create_from_options(options) as landmarker:
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("WARN: failed to read frame from webcam")
                    break
                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]

                if not paused:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    ts_ms = int((time.time() - start_ts) * 1000)
                    result = landmarker.detect_for_video(mp_image, ts_ms)

                    angle = None
                    last_landmarks = None
                    if result.pose_landmarks:
                        lm = result.pose_landmarks[0]
                        angle = compute_knee_angle(lm, w, h)
                        last_landmarks = lm
                    counter.update(angle)
                    last_angle = angle

                    now = time.time()
                    dt = now - last_ts
                    if dt > 0:
                        inst = 1.0 / dt
                        fps = fps * 0.8 + inst * 0.2 if fps > 0 else inst
                    last_ts = now

                if last_landmarks is not None:
                    draw_landmarks(frame, last_landmarks, w, h)

                # Draw border first, then HUD on top so text is never clipped by border
                draw_border(frame, counter.good_depth)
                draw_hud(frame, counter.reps, last_angle, counter.state, paused, fps)

                cv2.imshow(window_name, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                if key == ord('r'):
                    counter.reset()
                if key == ord('p'):
                    paused = not paused
                    last_ts = time.time()
        finally:
            cap.release()
            cv2.destroyAllWindows()

if __name__ == "__main__":
    main()