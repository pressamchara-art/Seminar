"""
Matrix-based image filtering with NO padding (outputs are smaller).

Usage:
    python image_filtering_no_padding.py               # uses the file named in IMAGE_PATH
    python image_filtering_no_padding.py photo.jpg     # uses the file you give

Requires:  pip install numpy opencv-python
Results are saved in the "results_no_padding" folder.
"""
import os
import sys
import time

import cv2
import numpy as np

IMAGE_PATH = "image.png"  # <-- put your image file name here


# ---------------------------------------------------------------------------
# 1. Our own convolution
# ---------------------------------------------------------------------------
def convolve_dot(img, kernel):
    """
    Each output pixel is a weighted dot product:
        out[y, x] = flipped_kernel . neighbourhood
    Easy to understand, but slow because of the Python loops.
    """
    kh, kw = kernel.shape
    H, W = img.shape[0] - kh + 1, img.shape[1] - kw + 1  # output is smaller
    data = img.astype(np.float64)
    weights = kernel[::-1, ::-1].ravel()  # convolution flips the kernel
    out = np.zeros((H, W))
    for y in range(H):
        for x in range(W):
            out[y, x] = np.dot(weights, data[y:y + kh, x:x + kw].ravel())
    return out


def convolve_fast(img, kernel):
    """
    Same maths, reordered: loop over the kernel entries instead of the pixels,
    adding one shifted and weighted copy of the image for each entry.
    Cost is (number of pixels) x (number of kernel entries).
    """
    H = img.shape[0] - kernel.shape[0] + 1
    W = img.shape[1] - kernel.shape[1] + 1
    data = img.astype(np.float64)
    flipped = kernel[::-1, ::-1]
    out = np.zeros((H, W))
    for i in range(kernel.shape[0]):
        for j in range(kernel.shape[1]):
            out += flipped[i, j] * data[i:i + H, j:j + W]
    return out


def convolve_separable(img, col, row):
    """For K = col x row (outer product): one vertical and one horizontal pass."""
    temp = convolve_fast(img, col.reshape(-1, 1))
    return convolve_fast(temp, row.reshape(1, -1))


def opencv_filter(img, kernel):
    """Built-in filter. filter2D does correlation, so flip the kernel first."""
    full = cv2.filter2D(img.astype(np.float64), cv2.CV_64F, cv2.flip(kernel, -1))
    top, left = kernel.shape[0] // 2, kernel.shape[1] // 2
    return full[top:full.shape[0] - top, left:full.shape[1] - left]


# ---------------------------------------------------------------------------
# 2. Kernel matrices
# ---------------------------------------------------------------------------
def gaussian_1d(size, sigma=None):
    sigma = sigma or size / 6
    x = np.arange(size) - size // 2
    g = np.exp(-x**2 / (2 * sigma**2))
    return g / g.sum()


KERNELS = {
    "box_blur": np.ones((11, 11)) / 121,
    "gaussian_blur": np.outer(gaussian_1d(15), gaussian_1d(15)),
    "sharpen": np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], float),
    "sobel_x": np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]], float),
    "sobel_y": np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], float),
    "laplacian": np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], float),
}


def split_kernel(kernel, tol=1e-10):
    """
    Use the SVD to test for rank 1. If only one singular value is non-zero,
    return (col, row) with kernel = outer(col, row). Otherwise return None.
    """
    U, S, Vt = np.linalg.svd(kernel)
    if np.sum(S > tol * S[0]) != 1:
        return None
    return U[:, 0] * np.sqrt(S[0]), Vt[0] * np.sqrt(S[0])


# ---------------------------------------------------------------------------
# 3. Helpers
# ---------------------------------------------------------------------------
def to_display(result, name):
    """Edge filters give negative values, so show their absolute value."""
    if name.startswith(("sobel", "laplacian", "edge")):
        result = np.abs(result)
        result = result * 255 / max(result.max(), 1e-12)
    return np.clip(np.rint(result), 0, 255).astype(np.uint8)


def on_canvas(img, shape):
    """Centre a smaller result on white so the grid panels line up."""
    canvas = np.full(shape, 255, np.uint8)
    top, left = (shape[0] - img.shape[0]) // 2, (shape[1] - img.shape[1]) // 2
    canvas[top:top + img.shape[0], left:left + img.shape[1]] = img
    return canvas


def label(img, text):
    bar = np.full((28, img.shape[1]), 255, np.uint8)
    cv2.putText(bar, text, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, 0, 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def timed(func, *args, repeats=3):
    """Return the result and the best time of several runs (seconds)."""
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        result = func(*args)
        best = min(best, time.perf_counter() - start)
    return result, best


# ---------------------------------------------------------------------------
# 4. Main program
# ---------------------------------------------------------------------------
def main():
    path = sys.argv[1] if len(sys.argv) > 1 else IMAGE_PATH
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        sys.exit(f"Could not read image: {path}")
    scale = 512 / max(img.shape)
    if scale < 1:  # keep the loop version reasonably quick
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    os.makedirs("results_no_padding", exist_ok=True)
    cv2.imwrite("results_no_padding/original.png", img)
    print(f"Image size: {img.shape[1]} x {img.shape[0]}\n")

    # --- Must have: own convolution vs built-in filter ---------------------
    print("Own convolution vs cv2.filter2D")
    print(f"{'kernel':15}{'max diff':>11}{'dot loop':>11}{'fast':>11}{'OpenCV':>11}")
    tiles = [label(img, "original")]
    results = {}
    for name, K in KERNELS.items():
        slow, t_slow = timed(convolve_dot, img, K, repeats=1)
        fast, t_fast = timed(convolve_fast, img, K)
        builtin, t_cv = timed(opencv_filter, img, K)
        diff = max(np.abs(slow - builtin).max(), np.abs(fast - builtin).max())
        print(f"{name:15}{diff:11.1e}{t_slow*1000:9.1f}ms"
              f"{t_fast*1000:9.1f}ms{t_cv*1000:9.1f}ms")
        results[name] = fast
        shown = to_display(fast, name)
        cv2.imwrite(f"results_no_padding/{name}.png", shown)
        print(f"    {name}: {img.shape[1]}x{img.shape[0]} -> {shown.shape[1]}x{shown.shape[0]}")
        tiles.append(label(on_canvas(shown, img.shape), name))

    # Edge strength = length of the gradient vector (Gx, Gy)
    edges = to_display(np.hypot(results["sobel_x"], results["sobel_y"]), "edge")
    cv2.imwrite("results_no_padding/edges.png", edges)
    tiles.append(label(on_canvas(edges, img.shape), "edges (Sobel)"))
    grid = np.vstack([np.hstack(tiles[0:4]), np.hstack(tiles[4:8])])
    cv2.imwrite("results_no_padding/all_filters.png", grid)

    # --- Stretch goal: rank-1 kernels are outer products -------------------
    print("\nWhich kernels are separable (rank 1)?")
    for name, K in KERNELS.items():
        parts = split_kernel(K)
        if parts is None:
            print(f"  {name:15} rank {np.linalg.matrix_rank(K)} -> not separable")
        else:
            error = np.abs(np.outer(*parts) - K).max()
            print(f"  {name:15} rank 1 -> outer product (error {error:.1e})")

    print("\nSpeed: 2D convolution vs two 1D passes (Gaussian)")
    print(f"{'size':>6}{'2D':>11}{'separable':>12}{'speed-up':>10}"
          f"{'theory':>8}{'max diff':>11}")
    for k in (3, 5, 9, 15, 21, 31):
        g = gaussian_1d(k)
        full, t_full = timed(convolve_fast, img, np.outer(g, g))
        sep, t_sep = timed(convolve_separable, img, g, g)
        # theory: k*k multiplications per pixel vs 2k
        print(f"{k:>6}{t_full*1000:9.1f}ms{t_sep*1000:10.1f}ms"
              f"{t_full/t_sep:9.1f}x{k/2:7.1f}x{np.abs(full - sep).max():11.1e}")

    print("\nImages saved in the 'results_no_padding' folder (see all_filters.png).")


if __name__ == "__main__":
    main()