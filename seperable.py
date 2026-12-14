import sys
import cv2
import numpy as np

def pad_image(img, kernel):
    """Mirror the border so the output has the same size as the input."""
    kh, kw = kernel.shape
    if kh % 2 == 0 or kw % 2 == 0:
        raise ValueError("Kernel dimensions must be odd")
    return np.pad(img, ((kh // 2, kh // 2), (kw // 2, kw // 2)), mode="reflect")

def convolve_separable(img, col, row):
    """For K = col x row (outer product): one vertical and one horizontal pass."""
    temp = convolve_fast(img, col.reshape(-1, 1))
    return convolve_fast(temp, row.reshape(1, -1))

def convolve_fast(img, kernel):
    """
    Same maths, reordered: loop over the kernel entries instead of the pixels,
    adding one shifted and weighted copy of the image for each entry.
    Cost is (number of pixels) x (number of kernel entries).
    """
    H, W = img.shape
    padded = pad_image(img.astype(np.float64), kernel)
    flipped = kernel[::-1, ::-1]
    out = np.zeros((H, W))
    for i in range(kernel.shape[0]):
        for j in range(kernel.shape[1]):
            out += flipped[i, j] * padded[i:i + H, j:j + W]
    return out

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
cv2.imwrite("normal_blur.png", np.clip(np.rint(one_pass), 0, 255).astype(np.uint8))
print("saved separable_blur.png")

