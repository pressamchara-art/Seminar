import sys
import cv2
import numpy as np
from test import convolve_fast, convolve_separable

path = sys.argv[1] if len(sys.argv) > 1 else "image.png"
img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
if img is None:
    sys.exit(f"Could not read image: {path}")

col = np.array([1, 2, 1]) / 4        # the column
row = np.array([1, 2, 1]) / 4        # the row
kernel = np.outer(col, row)          # column x row = 3x3 kernel
print(kernel * 16)

one_pass = convolve_fast(img, kernel)                # 2D, 9 weights
two_pass = convolve_separable(img, col, row)         # column, then row
print("biggest difference:", np.abs(one_pass - two_pass).max())

cv2.imwrite("separable_blur.png", np.clip(np.rint(two_pass), 0, 255).astype(np.uint8))
print("saved separable_blur.png")