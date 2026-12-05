from pathlib import Path
import math
import sys
import time
import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
EARTH_IMAGE_PATH = PROJECT_DIR / "earth_atmos_2048.jpg"
HAND_MODEL_PATH = PROJECT_DIR / "hand_landmarker.task"
PINCH_THRESHOLD = 0.35
MIN_SPHERE_RADIUS = 20


def measure_pinch(hand_landmarks, frame_width: int, frame_height: int) -> tuple[float, bool, tuple[int, int]]:
    """Compute pinch ratio |p4 - p8| / |p0 - p9|, pinch state, and pinch midpoint."""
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
    pinch_pos = (
        int((p4.x + p8.x) * 0.5 * frame_width),
        int((p4.y + p8.y) * 0.5 * frame_height),
    )

    if palm_size <= 1e-6:
        return float("inf"), False, pinch_pos

    pinch_ratio = thumb_index_dist / palm_size
    return pinch_ratio, pinch_ratio < PINCH_THRESHOLD, pinch_pos


def overlay_earth_sphere(
    frame: np.ndarray,
    earth_tex: np.ndarray,
    center: tuple[int, int],
    radius: int,
    yaw: float,
) -> None:
    """Wrap the equirectangular Earth texture onto a 3D sphere and composite onto frame."""
    h, w = frame.shape[:2]
    cx, cy = center
    radius = max(MIN_SPHERE_RADIUS, min(radius, max(w, h)))

    x0 = max(0, cx - radius)
    y0 = max(0, cy - radius)
    x1 = min(w, cx + radius)
    y1 = min(h, cy + radius)
    if x0 >= x1 or y0 >= y1:
        return

    xs = (np.arange(x0, x1, dtype=np.float32) - cx) / radius
    ys = (np.arange(y0, y1, dtype=np.float32) - cy) / radius
    nx, ny = np.meshgrid(xs, ys)

    r2 = nx * nx + ny * ny
    mask = r2 <= 1.0
    if not np.any(mask):
        return

    nz = np.zeros_like(r2)
    nz[mask] = np.sqrt(1.0 - r2[mask])

    cos_y = math.cos(yaw)
    sin_y = math.sin(yaw)
    rx = nx * cos_y + nz * sin_y
    rz = -nx * sin_y + nz * cos_y

    tex_h, tex_w = earth_tex.shape[:2]
    lon = np.arctan2(rx, rz)
    lat = np.arcsin(np.clip(ny, -1.0, 1.0))

    map_x = ((lon / (2.0 * math.pi)) + 0.5) * (tex_w - 1)
    map_y = ((lat / math.pi) + 0.5) * (tex_h - 1)

    sphere_patch = cv2.remap(
        earth_tex,
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_WRAP,
    )

    # Simple 3D directional lighting + ambient term for depth
    shade = 0.25 + 0.75 * np.clip(nx * -0.35 + ny * -0.35 + nz * 0.87, 0.0, 1.0)
    shaded_patch = np.clip(sphere_patch.astype(np.float32) * shade[..., None], 0, 255).astype(np.uint8)

    roi = frame[y0:y1, x0:x1]
    roi[mask] = shaded_patch[mask]


def draw_hand_skeletons(frame, hand_landmarks_list) -> list[tuple[int, int]]:
    """Draw 21 landmarks, skeleton connections, pinch indicator, and return active pinch positions."""
    landmark_style = vision.drawing_styles.get_default_hand_landmarks_style()
    connection_style = vision.drawing_styles.get_default_hand_connections_style()
    h, w = frame.shape[:2]
    active_pinches: list[tuple[int, int]] = []

    for idx, hand_landmarks in enumerate(hand_landmarks_list):
        vision.drawing_utils.draw_landmarks(
            frame,
            hand_landmarks,
            vision.HandLandmarksConnections.HAND_CONNECTIONS,
            landmark_style,
            connection_style,
        )

        pinch_ratio, is_pinch, pinch_pos = measure_pinch(hand_landmarks, w, h)
        if is_pinch:
            active_pinches.append(pinch_pos)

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

    return active_pinches


def main() -> int:
    """Track hands via webcam and render a 3D Earth sphere between two pinch points."""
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

    last_timestamp_ms = -1
    yaw = 0.0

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
                active_pinches = (
                    draw_hand_skeletons(frame, result.hand_landmarks)
                    if result.hand_landmarks
                    else []
                )

                if len(active_pinches) == 2:
                    p1, p2 = active_pinches
                    center = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
                    radius = max(MIN_SPHERE_RADIUS, int(math.hypot(p2[0] - p1[0], p2[1] - p1[1]) * 0.5))
                    overlay_earth_sphere(frame, earth_img, center, radius, yaw)
                    yaw += 0.03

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
