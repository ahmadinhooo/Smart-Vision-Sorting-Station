"""Contour features for the circle / square / triangle SVM.

Use one object on a plain, contrasting background inside the camera ROI.
"""
import cv2
import numpy as np
from vision import roi

SHAPES = ("circle", "square", "triangle")


def shape_features(image):
    """Return scale-invariant contour measurements or None if no object is found."""
    if image is None or image.size == 0:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    height, width = gray.shape
    candidates = []
    # Try both light-on-dark and dark-on-light backgrounds.
    for mask in (binary, cv2.bitwise_not(binary)):
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for contour in contours:
            area = cv2.contourArea(contour)
            x, y, w, h = cv2.boundingRect(contour)
            # Reject tiny contours and background filling the whole frame.
            if not (0.015 * width * height < area < 0.85 * width * height):
                continue
            if x <= 1 or y <= 1 or x + w >= width - 1 or y + h >= height - 1:
                continue
            candidates.append((area, contour))
    if not candidates:
        return None
    contour = max(candidates, key=lambda item: item[0])[1]
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    if perimeter < 1:
        return None
    epsilon = 0.035 * perimeter
    vertices = len(cv2.approxPolyDP(contour, epsilon, True))
    x, y, w, h = cv2.boundingRect(contour)
    hull_area = max(cv2.contourArea(cv2.convexHull(contour)), 1.0)
    hu = cv2.HuMoments(cv2.moments(contour)).flatten()
    hu = -np.sign(hu) * np.log10(np.maximum(np.abs(hu), 1e-30))
    return np.array([
        float(vertices),
        4.0 * np.pi * area / (perimeter * perimeter),
        area / max(float(w * h), 1.0),
        area / hull_area,
        float(w) / max(h, 1),
        *hu,
    ], dtype=np.float32)


def camera_features(frame):
    return shape_features(roi(frame))
