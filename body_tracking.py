
import cv2
import mediapipe as mp
import time
from pathlib import Path

# =====================================
# 1. MODEL PATH
# =====================================

MODEL_PATH = Path(__file__).resolve().parent / "pose_landmarker_lite.task"

if not MODEL_PATH.exists():
    MODEL_PATH = Path.cwd() / "pose_landmarker_lite.task"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "Cannot find pose_landmarker_lite.task. "
        "Put the model file in the same folder as body_tracking.py"
    )

# =====================================
# 2. MEDIAPIPE TASKS
# =====================================

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = PoseLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),
    running_mode=RunningMode.VIDEO,
    num_poses=2,
    min_pose_detection_confidence=0.5,
    min_pose_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

# =====================================
# 3. BODY CONNECTIONS
# =====================================

CONNECTIONS = [
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (11, 23), (12, 24),
    (23, 24),
    (23, 25), (25, 27),
    (27, 29), (29, 31),
    (24, 26), (26, 28),
    (28, 30), (30, 32),
    (0, 11), (0, 12),
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8)
]

# คนที่ 1 สีเขียว
# คนที่ 2 สีฟ้า
PERSON_COLORS = [
    (0, 255, 0),
    (255, 150, 0)
]

# =====================================
# 4. CAMERA
# =====================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot open camera")
    raise SystemExit

print("AI BODY TRACKING STARTED")
print("Press Q to exit")

# =====================================
# 5. DRAW PERSON
# =====================================

def draw_person(frame, landmarks, person_number, color):

    h, w, _ = frame.shape
    points = []

    for lm in landmarks:
        x = int(lm.x * w)
        y = int(lm.y * h)
        points.append((x, y))

    # Draw skeleton lines
    for start, end in CONNECTIONS:

        a = landmarks[start]
        b = landmarks[end]

        if a.visibility > 0.5 and b.visibility > 0.5:

            cv2.line(
                frame,
                points[start],
                points[end],
                color,
                3
            )

    # Draw joints
    for i, lm in enumerate(landmarks):

        if lm.visibility > 0.5:

            cv2.circle(
                frame,
                points[i],
                5,
                (0, 0, 255),
                -1
            )

    # Find visible body area
    visible_points = [
        points[i]
        for i, lm in enumerate(landmarks)
        if lm.visibility > 0.5
    ]

    if visible_points:

        min_x = min(p[0] for p in visible_points)
        max_x = max(p[0] for p in visible_points)
        min_y = min(p[1] for p in visible_points)
        max_y = max(p[1] for p in visible_points)

        # Draw person box
        cv2.rectangle(
            frame,
            (min_x, min_y),
            (max_x, max_y),
            color,
            2
        )

        # Person label
        cv2.putText(
            frame,
            f"PERSON {person_number}",
            (min_x, max(30, min_y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )


# =====================================
# 6. MAIN LOOP
# =====================================

try:

    with PoseLandmarker.create_from_options(options) as landmarker:

        while True:

            ret, frame = cap.read()

            if not ret:
                print("Cannot read camera")
                break

            frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            timestamp_ms = time.monotonic_ns() // 1_000_000

            result = landmarker.detect_for_video(
                mp_image,
                timestamp_ms
            )

            # =================================
            # DETECT ALL PEOPLE
            # =================================

            person_count = 0

            if result.pose_landmarks:

                for index, landmarks in enumerate(
                    result.pose_landmarks
                ):

                    color = PERSON_COLORS[
                        index % len(PERSON_COLORS)
                    ]

                    draw_person(
                        frame,
                        landmarks,
                        index + 1,
                        color
                    )

                    person_count += 1

            # =================================
            # DISPLAY STATUS
            # =================================

            cv2.putText(
                frame,
                f"PEOPLE DETECTED: {person_count}/2",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 255),
                2
            )

            if person_count == 2:
                status = "BOTH PEOPLE DETECTED"
                status_color = (0, 255, 0)

            elif person_count == 1:
                status = "ONLY ONE PERSON DETECTED"
                status_color = (0, 200, 255)

            else:
                status = "NO BODY DETECTED"
                status_color = (0, 0, 255)

            cv2.putText(
                frame,
                status,
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                status_color,
                2
            )

            cv2.imshow(
                "AI Avatar Dance Workout - Two Person Tracking",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

finally:

    cap.release()
    cv2.destroyAllWindows()

print("Camera closed")
