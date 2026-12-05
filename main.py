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
SPIN_SENSITIVITY = 0.008  # rad/s per pixel/s of two-finger movement
FRICTION_DECAY = 2.5      # exponential damping rate (1/s) when released


def is_two_fingers_raised(hand_landmarks) -> bool:
    """Return True when index and middle fingers are raised and ring/pinky are lowered."""
    index_up = hand_landmarks[8].y < hand_landmarks[6].y
    middle_up = hand_landmarks[12].y < hand_landmarks[10].y
    ring_down = hand_landmarks[16].y > hand_landmarks[14].y
    pinky_down = hand_landmarks[20].y > hand_landmarks[18].y
    return index_up and middle_up and ring_down and pinky_down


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


def draw_hand_skeletons(
    frame, hand_landmarks_list, handedness_list
) -> tuple[list[tuple[int, int]], tuple[tuple[int, int], int] | None]:
    """Draw 21 landmarks, skeleton connections, pinch/spin indicators, and return gestures."""
    landmark_style = vision.drawing_styles.get_default_hand_landmarks_style()
    connection_style = vision.drawing_styles.get_default_hand_connections_style()
    h, w = frame.shape[:2]
    active_pinches: list[tuple[int, int]] = []
    two_finger_spin: tuple[tuple[int, int], int] | None = None

    for idx, hand_landmarks in enumerate(hand_landmarks_list):
        vision.drawing_utils.draw_landmarks(
            frame,
            hand_landmarks,
            vision.HandLandmarksConnections.HAND_CONNECTIONS,
            landmark_style,
            connection_style,
        )

        # Unflipped webcam: MediaPipe's selfie-mode "Left" is user's physical Right hand.
        mp_label = handedness_list[idx][0].category_name if idx < len(handedness_list) and handedness_list[idx] else "Right"
        physical_hand = "Right" if mp_label == "Left" else "Left"
        # +1 spins Earth left (+yaw), -1 spins Earth right (-yaw)
        spin_dir = 1 if physical_hand == "Right" else -1

        pinch_ratio, is_pinch, pinch_pos = measure_pinch(hand_landmarks, w, h)
        two_up = (not is_pinch) and is_two_fingers_raised(hand_landmarks)

        if is_pinch:
            active_pinches.append(pinch_pos)
        elif two_up and two_finger_spin is None:
            pos = (
                int((hand_landmarks[8].x + hand_landmarks[12].x) * 0.5 * w),
                int((hand_landmarks[8].y + hand_landmarks[12].y) * 0.5 * h),
            )
            two_finger_spin = (pos, spin_dir)
            cv2.circle(frame, pos, 8, (255, 180, 0), -1)

        p4_px = (int(hand_landmarks[4].x * w), int(hand_landmarks[4].y * h))
        p8_px = (int(hand_landmarks[8].x * w), int(hand_landmarks[8].y * h))
        color = (0, 255, 0) if is_pinch else ((255, 180, 0) if two_up else (0, 200, 255))

        cv2.line(frame, p4_px, p8_px, color, 2)
        status = "PINCH" if is_pinch else (f"SPIN {physical_hand.upper()}" if two_up else "OPEN")
        label = f"{physical_hand} Hand: {pinch_ratio:.2f} [{status}]"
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

    return active_pinches, two_finger_spin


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

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    cv2.namedWindow("Webcam", cv2.WINDOW_NORMAL)
    is_fullscreen = False

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(HAND_MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    last_timestamp_ms = -1
    last_frame_time = time.monotonic()
    yaw = 0.0
    rotation_speed = 0.0
    earth_center: tuple[int, int] | None = None
    earth_radius = MIN_SPHERE_RADIUS
    prev_two_finger_pos: tuple[int, int] | None = None

    try:
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Error: Failed to read frame from webcam.", file=sys.stderr)
                    return 1

                now = time.monotonic()
                dt = max(1e-3, min(now - last_frame_time, 0.1))
                last_frame_time = now

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                now_ms = int(now * 1000)
                timestamp_ms = max(last_timestamp_ms + 1, now_ms)
                last_timestamp_ms = timestamp_ms

                result = landmarker.detect_for_video(mp_image, timestamp_ms)
                if result.hand_landmarks:
                    active_pinches, two_finger_spin = draw_hand_skeletons(
                        frame, result.hand_landmarks, result.handedness
                    )
                else:
                    active_pinches, two_finger_spin = [], None

                if len(active_pinches) == 2:
                    p1, p2 = active_pinches
                    earth_center = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
                    earth_radius = max(
                        MIN_SPHERE_RADIUS,
                        int(math.hypot(p2[0] - p1[0], p2[1] - p1[1]) * 0.5),
                    )

                if two_finger_spin is not None:
                    two_finger_pos, spin_dir = two_finger_spin
                    if prev_two_finger_pos is not None:
                        move_dist = math.hypot(
                            two_finger_pos[0] - prev_two_finger_pos[0],
                            two_finger_pos[1] - prev_two_finger_pos[1],
                        )
                        if move_dist > 2.0:
                            movement_speed = move_dist / dt
                            rotation_speed = spin_dir * movement_speed * SPIN_SENSITIVITY
                    prev_two_finger_pos = two_finger_pos
                else:
                    prev_two_finger_pos = None
                    rotation_speed *= math.exp(-FRICTION_DECAY * dt)
                    if abs(rotation_speed) < 0.01:
                        rotation_speed = 0.0

                yaw += rotation_speed * dt

                if earth_center is not None:
                    overlay_earth_sphere(frame, earth_img, earth_center, earth_radius, yaw)
                    cv2.putText(
                        frame,
                        f"Spin: {rotation_speed:.2f} rad/s",
                        (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )

                cv2.imshow("Webcam", frame)

                if cv2.getWindowProperty("Webcam", cv2.WND_PROP_VISIBLE) < 1:
                    break

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("f"):
                    is_fullscreen = not is_fullscreen
                    mode = cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL
                    cv2.setWindowProperty("Webcam", cv2.WND_PROP_FULLSCREEN, mode)
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
