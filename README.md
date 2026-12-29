# Vehicle Plate Scanner

A Python and OpenCV computer vision pipeline for detecting and straightening
rectangular documents and vehicle license plates from images or webcam feeds.

## Pipeline

1. **Grayscale conversion** – Reduces BGR input to single-channel intensity.
2. **Gaussian blur** – Suppresses high-frequency noise before edge detection.
3. **Canny edge detection** – Extracts strong intensity gradients.
4. **Contour extraction and approximation** – Finds a four-point quadrilateral
   using a frame-proportional area threshold.
5. **Perspective transform** – Warps the detected region into a top-down view.
6. **Adaptive thresholding** – Produces a high-contrast scan under uneven
   lighting.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Put test photos in `samples/`. The scanner writes results to `outputs/` by
default.

## Usage

Launch the browser UI:

```bash
streamlit run app.py
```

In the UI, upload a photo or use your browser camera, inspect the detected
contour and edge image, then download the scanned result.

Scan a photo:

```bash
python scanner.py --image samples/test.jpg
```

Run the live webcam scanner (press `s` to save a detected scan and `q` to quit):

```bash
python scanner.py --webcam
```

Choose a different output directory with `--out path/to/output`.

The minimum contour area defaults to 1.5% of the resized frame area. If a
smaller target is not detected, lower `min_area` in `scanner.py`, for example
to `0.005 * frame_area`.
