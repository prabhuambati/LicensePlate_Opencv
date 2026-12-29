import argparse
import os
import time

import cv2
import numpy as np


def order_points(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype="float32")
    sums = pts.sum(axis=1)
    rect[0] = pts[np.argmin(sums)]
    rect[2] = pts[np.argmax(sums)]

    differences = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(differences)]
    rect[3] = pts[np.argmax(differences)]
    return rect


def four_point_transform(image: np.ndarray, pts: np.ndarray) -> np.ndarray:
    rect = order_points(pts)
    (top_left, top_right, bottom_right, bottom_left) = rect

    width_a = np.linalg.norm(bottom_right - bottom_left)
    width_b = np.linalg.norm(top_right - top_left)
    max_width = max(int(width_a), int(width_b))

    height_a = np.linalg.norm(top_right - bottom_right)
    height_b = np.linalg.norm(top_left - bottom_left)
    max_height = max(int(height_a), int(height_b))

    destination = np.array(
        [
            [0, 0],
            [max_width - 1, 0],
            [max_width - 1, max_height - 1],
            [0, max_height - 1],
        ],
        dtype="float32",
    )
    matrix = cv2.getPerspectiveTransform(rect, destination)
    return cv2.warpPerspective(image, matrix, (max_width, max_height))


def detect_document(frame: np.ndarray):
    original = frame.copy()
    ratio = frame.shape[0] / 500.0
    resized = cv2.resize(frame, (int(frame.shape[1] / ratio), 500))

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 75, 200)

    contours, _ = cv2.findContours(
        edged, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]

    frame_area = resized.shape[0] * resized.shape[1]
    min_area = 0.015 * frame_area

    screen_contour = None
    for contour in contours:
        perimeter = cv2.arcLength(contour, True)
        approximation = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if (
            len(approximation) == 4
            and cv2.contourArea(contour) > min_area
        ):
            screen_contour = approximation
            break

    annotated = resized.copy()
    scanned = None

    if screen_contour is not None:
        cv2.drawContours(annotated, [screen_contour], -1, (0, 255, 0), 2)
        warped = four_point_transform(
            original, screen_contour.reshape(4, 2) * ratio
        )
        warped_gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        scanned = cv2.adaptiveThreshold(
            warped_gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            11,
            2,
        )

    return annotated, edged, scanned


def run_image(image_path: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    annotated, edged, scanned = detect_document(image)
    cv2.imshow("1. Detected Contour", annotated)
    cv2.imshow("2. Canny Edges", edged)
    cv2.imwrite(os.path.join(out_dir, "annotated.png"), annotated)
    cv2.imwrite(os.path.join(out_dir, "edges.png"), edged)

    if scanned is not None:
        cv2.imshow("3. Scanned Output", scanned)
        cv2.imwrite(os.path.join(out_dir, "scanned.png"), scanned)
        print(f"Saved outputs to {out_dir}/")
    else:
        print(
            "No 4-point contour detected. Try lowering min_area or using "
            "a higher-contrast background."
        )

    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_webcam(out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    capture = cv2.VideoCapture(0)
    if not capture.isOpened():
        raise RuntimeError("Could not open webcam.")

    previous_time = time.time()
    print("Controls: press 's' to save scan, 'q' to quit.")

    try:
        while True:
            ret, frame = capture.read()
            if not ret:
                break

            annotated, edged, scanned = detect_document(frame)
            current_time = time.time()
            fps = 1.0 / max(current_time - previous_time, 1e-6)
            previous_time = current_time

            cv2.putText(
                annotated,
                f"FPS: {fps:.1f}",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            cv2.imshow("Live Scanner", annotated)
            cv2.imshow("Canny Edges", edged)
            if scanned is not None:
                cv2.imshow("Warped Scan", scanned)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("s") and scanned is not None:
                filename = os.path.join(
                    out_dir, f"scan_{int(time.time())}.png"
                )
                cv2.imwrite(filename, scanned)
                print(f"Saved {filename}")
            elif key == ord("q"):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Vehicle Plate Scanner"
    )
    parser.add_argument("--image", type=str, help="Path to an input image")
    parser.add_argument(
        "--webcam", action="store_true", help="Run on live webcam feed"
    )
    parser.add_argument(
        "--out", type=str, default="outputs", help="Output directory"
    )
    arguments = parser.parse_args()

    if arguments.image:
        run_image(arguments.image, arguments.out)
    elif arguments.webcam:
        run_webcam(arguments.out)
    else:
        parser.error("Specify --image <path> or --webcam")
