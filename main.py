from pathlib import Path
import sys
import time
import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

PROJECT_DIR = Path(__file__).resolve().parent
EARTH_IMAGE_PATH = PROJECT_DIR / "earth_atmos_2048.jpg"
HAND_MODEL_PATH = PROJECT_DIR / "hand_landmarker.task"


def draw_hand_skeletons(frame, hand_landmarks_list) -> None:
    """Draw 21 landmarks and skeleton connections for each detected hand."""
    landmark_style = vision.drawing_styles.get_default_hand_landmarks_style()
    connection_style = vision.drawing_styles.get_default_hand_connections_style()

    for hand_landmarks in hand_landmarks_list:
        vision.drawing_utils.draw_landmarks(
            frame,
            hand_landmarks,
            vision.HandLandmarksConnections.HAND_CONNECTIONS,
            landmark_style,
            connection_style,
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
