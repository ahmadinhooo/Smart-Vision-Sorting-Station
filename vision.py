import cv2
import numpy as np

COLORS = ('red', 'blue', 'yellow')

def roi(frame):
    h, w = frame.shape[:2]
    return frame[h//4:3*h//4, w//4:3*w//4]

def features(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [18, 8],
                        [0, 180, 0, 256])
    return (hist / max(float(hist.sum()), 1)).ravel()
