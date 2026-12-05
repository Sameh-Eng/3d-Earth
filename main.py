from pathlib import Path
import math
import sys
import time
import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

PROJECT_DIR = Path(__file__).resolve().parent
EARTH_IMAGE_PATH = PROJECT_DIR / "earth_atmos_2048.jpg"
HAND_MODEL_PATH = PROJECT_DIR / "hand_landmarker.task"
PINCH_THRESHOLD = 0.35


def measure_pinch(hand_landmarks, frame_width: int, frame_height: int) -> tuple[float, bool]:
    """Compute pinch ratio |p4 - p8| / |p0 - p9| and whether it counts as a pinch."""
    p0 = hand_landmarks[0]  # wrist
    p4 = hand_landmarks[4]  # thumb tip
    p8 = hand_landmarks[8]  # index fingertip
    p9 = hand_landmarks[9]  # middle-finger base (MCP)

    thumb_index_dist = math.hypot(
        (p4.x - p8.x) * frame_width,
        (p4.y - p8.y) * frame_height,
    )
    palm_size = math.hypot(
        (p0.x - p9.x) * frame_width,
        (p0.y - p9.y) * frame_height,
    )

    if palm_size <= 1e-6:
        return float("inf"), False

    pinch_ratio = thumb_index_dist / palm_size
    return pinch_ratio, pinch_ratio < PINCH_THRESHOLD


def draw_hand_skeletons(frame, hand_landmarks_list) -> None:
    """Draw 21 landmarks, skeleton connections, and pinch indicator for each hand."""
    landmark_style = vision.drawing_styles.get_default_hand_landmarks_style()
    connection_style = vision.drawing_styles.get_default_hand_connections_style()
    h, w = frame.shape[:2]

    for idx, hand_landmarks in enumerate(hand_landmarks_list):
        vision.drawing_utils.draw_landmarks(
            frame,
            hand_landmarks,
            vision.HandLandmarksConnections.HAND_CONNECTIONS,
            landmark_style,
            connection_style,
        )

        pinch_ratio, is_pinch = measure_pinch(hand_landmarks, w, h)
        p4_px = (int(hand_landmarks[4].x * w), int(hand_landmarks[4].y * h))
        p8_px = (int(hand_landmarks[8].x * w), int(hand_landmarks[8].y * h))
        color = (0, 255, 0) if is_pinch else (0, 200, 255)

        cv2.line(frame, p4_px, p8_px, color, 2)
        status = "PINCH" if is_pinch else "OPEN"
        label = f"Hand {idx + 1}: {pinch_ratio:.2f} [{status}]"
        cv2.putText(
            frame,
            label,
            (10, 30 + idx * 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2,
            cv2.LINE_AA,
        )


def main() -> int:
    """Load the Earth texture image, track hands via webcam, and draw skeletons."""
    earth_img = cv2.imread(str(EARTH_IMAGE_PATH))
    if earth_img is None:
        print(f"Error: Could not load image at {EARTH_IMAGE_PATH}", file=sys.stderr)
        return 1

    if not HAND_MODEL_PATH.is_file():
        print(f"Error: Hand landmarker model not found at {HAND_MODEL_PATH}", file=sys.stderr)
        return 1

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam (index 0).", file=sys.stderr)
        return 1

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(HAND_MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cv2.namedWindow("Earth", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Earth", 800, 400)
    cv2.imshow("Earth", earth_img)

    last_timestamp_ms = -1

    try:
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Error: Failed to read frame from webcam.", file=sys.stderr)
                    return 1

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                now_ms = int(time.monotonic() * 1000)
                timestamp_ms = max(last_timestamp_ms + 1, now_ms)
                last_timestamp_ms = timestamp_ms

                result = landmarker.detect_for_video(mp_image, timestamp_ms)
                if result.hand_landmarks:
                    draw_hand_skeletons(frame, result.hand_landmarks)

                cv2.imshow("Webcam", frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
