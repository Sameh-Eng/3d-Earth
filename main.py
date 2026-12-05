from pathlib import Path
import sys
import cv2

EARTH_IMAGE_PATH = Path(__file__).resolve().parent / "earth_atmos_2048.jpg"


def main() -> int:
    """Load the Earth texture image and stream the default webcam feed."""
    earth_img = cv2.imread(str(EARTH_IMAGE_PATH))
    if earth_img is None:
        print(f"Error: Could not load image at {EARTH_IMAGE_PATH}", file=sys.stderr)
        return 1

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam (index 0).", file=sys.stderr)
        return 1

    cv2.namedWindow("Earth", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Earth", 800, 400)
    cv2.imshow("Earth", earth_img)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Failed to read frame from webcam.", file=sys.stderr)
                return 1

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
