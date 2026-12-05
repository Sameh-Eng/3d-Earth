# 3D Earth AR — Hand-Gesture Computer Vision Project

An interactive augmented-reality computer vision application built with **Python**, **OpenCV**, and **MediaPipe**. It tracks both hands in real time from a webcam feed, renders a 3D shaded Earth sphere between two pinch points, and lets you spin the globe with two-finger gestures and realistic rotational friction.

## Features

- **Real-Time Hand Tracking**: Detects up to 2 hands (21 landmarks each) and draws their full hand skeletons using MediaPipe `HandLandmarker` (`VIDEO` mode).
- **Scale-Invariant Pinch Detection**: Measures the thumb-to-index distance normalized by palm size (`|p4 - p8| / |p0 - p9| < 0.35`) so pinch detection works reliably at any distance from the camera.
- **Two-Pinch Summon & Resize**: Pinching with both hands places a 3D Earth sphere centered between your hands, with its radius controlled by the distance between the two pinch points.
- **Two-Finger Spin & Friction**: Raising your index and middle fingers spins the Earth at a speed proportional to your finger movement—**Right hand** spins **left**, **Left hand** spins **right**—and exponential friction smoothly slows the globe down when you release.
- **3D Equirectangular Sphere Mapping**: Projects `earth_atmos_2048.jpg` onto a 3D hemisphere in real time using vectorized NumPy math, `cv2.remap` bilinear interpolation, and Lambertian directional shading.
- **Resizable & Fullscreen Window**: Supports dragging/maximizing the window or pressing `f` to toggle borderless fullscreen.

## Project Structure

```text
3d-earth/
├── main.py                       # Main application (webcam, MediaPipe, 3D sphere rendering)
├── earth_atmos_2048.jpg          # 2048x1024 equirectangular Earth texture
├── hand_landmarker.task          # MediaPipe HandLandmarker model file
├── Computer_Vision_Report.pdf    # Technical report covering all CV concepts used
├── .gitignore
└── README.md
```

## Requirements

- Python 3.10+ (tested on Python 3.14.6)
- `opencv-python` / `opencv-contrib-python`
- `mediapipe`
- `numpy`

Install dependencies:

```powershell
python -m pip install mediapipe opencv-python numpy
```

## Usage

```powershell
python main.py
```

### Controls

| Gesture / Key | Action |
|---|---|
| **Pinch with both hands** | Summon, move, and resize the 3D Earth sphere |
| **2 raised fingers (Right hand) + move** | Spin Earth **left** (speed matches finger velocity) |
| **2 raised fingers (Left hand) + move** | Spin Earth **right** (speed matches finger velocity) |
| **Release 2-finger gesture** | Friction gradually slows the Earth to a stop |
| `f` | Toggle fullscreen |
| `q` or `Esc` | Quit |
