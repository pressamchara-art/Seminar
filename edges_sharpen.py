"""
edges_sharpen.py  -  Member C: Sharpen + edge detection (Sobel, Laplacian)

Uses Member A's convolve() (written from scratch) and Member B's Gaussian blur.
scipy is used ONLY to check that our results are correct.

Run:
    python edges_sharpen.py images/test_shapes.png
Saves:
    results_C.png
"""
import sys
import numpy as np

# ----------------------------------------------------------------------
# Imports from teammates.
# If their files are not in the folder yet, small stand-ins are used so
# this file still runs. Once A and B's files are there, the real ones load.
# ----------------------------------------------------------------------
try:
    from convolution import load_gray, convolve      # Member A
except ImportError:
    print("[note] convolution.py not found, using a stand-in convolve()")

    def load_gray(path):
        from PIL import Image
        return np.array(Image.open(path).convert("L"), dtype=np.float64)

    def convolve(img, kernel):
        img = img.astype(np.float64)
        kh, kw = kernel.shape
        ph, pw = kh // 2, kw // 2
        padded = np.pad(img, ((ph, ph), (pw, pw)), mode="edge")
        out = np.zeros_like(img)
        k = kernel[::-1, ::-1]
        for i in range(kh):
            for j in range(kw):
                out += k[i, j] * padded[i:i + img.shape[0], j:j + img.shape[1]]
        return out

try:
    from blur_filters import gaussian_blur           # Member B
except ImportError:
    print("[note] blur_filters.py not found, using a stand-in gaussian_blur()")

    def gaussian_blur(img, sigma=1.0):
        r = max(1, int(3 * sigma))
        x = np.arange(-r, r + 1)
        g = np.exp(-(x ** 2) / (2 * sigma ** 2))
        g /= g.sum()
        return convolve(img, np.outer(g, g))


def blur(img, sigma=1.5):
    """Call B's Gaussian blur.
    >>> If B's function has a different name or arguments, change ONLY this
    >>> function. Example: return gaussian_blur(img, size=5, sigma=sigma)
    """
    return gaussian_blur(img, sigma=sigma)


# ----------------------------------------------------------------------
# Kernels
# ----------------------------------------------------------------------
SHARPEN = np.array([[0, -1, 0],
                    [-1, 5, -1],
                    [0, -1, 0]], dtype=np.float64)

SOBEL_X = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]], dtype=np.float64)

SOBEL_Y = np.array([[-1, -2, -1],
                    [0, 0, 0],
                    [1, 2, 1]], dtype=np.float64)

LAPLACIAN = np.array([[0, 1, 0],
                      [1, -4, 1],
                      [0, 1, 0]], dtype=np.float64)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def clip(img):
    """Force values into 0..255."""
    return np.clip(img, 0, 255)


def normalize(img):
    """Scale values to 0..255 (for edge maps). Flat image -> all zeros."""
    lo, hi = img.min(), img.max()
    if hi - lo < 1e-12:
        return np.zeros_like(img, dtype=np.float64)
    return (img - lo) / (hi - lo) * 255


# ----------------------------------------------------------------------
# Member C functions (all take a 2D grayscale image)
# ----------------------------------------------------------------------
def sharpen(img):
    """Sharpen with the 3x3 kernel, then clip to 0..255."""
    return clip(convolve(img, SHARPEN))


def unsharp_mask(img, sigma=1.5, amount=1.5):
    """sharpened = original + amount * (original - blurred)"""
    img = img.astype(np.float64)
    return clip(img + amount * (img - blur(img, sigma)))


def sobel(img):
    """Edge strength = sqrt(Gx^2 + Gy^2), scaled to 0..255."""
    gx = convolve(img, SOBEL_X)
    gy = convolve(img, SOBEL_Y)
    return normalize(np.sqrt(gx ** 2 + gy ** 2))


def laplacian(img, sigma=1.0):
    """Blur first (less noise), then Laplacian. This is LoG."""
    smooth = blur(img, sigma) if sigma > 0 else img
    return normalize(np.abs(convolve(smooth, LAPLACIAN)))


def threshold(edge_map, value=60):
    """Black and white edge picture."""
    return np.where(edge_map >= value, 255, 0)


# ----------------------------------------------------------------------
# Check against scipy (the proof that our results are correct)
# ----------------------------------------------------------------------
def compare_with_scipy(img):
    from scipy.signal import convolve2d
    print("\nComparison with scipy.signal.convolve2d (interior pixels only):")
    for name, k in [("sharpen", SHARPEN), ("sobel_x", SOBEL_X),
                    ("sobel_y", SOBEL_Y), ("laplacian", LAPLACIAN)]:
        ours = convolve(img, k)
        ref = convolve2d(img, k, mode="same", boundary="symm")
        # ignore the 1-pixel border, because border padding may differ
        diff = np.abs(ours - ref)[1:-1, 1:-1].max()
        print(f"  {name:10s} max difference = {diff:.2e}")


# ----------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------
def run_tests():
    # We only check the interior (skip 8 pixels at the border), because the
    # border result depends on the padding choice (zero / replicate / reflect),
    # and blurring spreads border effects a few pixels inward.
    inner = (slice(8, -8), slice(8, -8))
    flat = np.full((40, 40), 100.0)
    assert sobel(flat)[inner].max() == 0, "flat image must have zero Sobel edges"
    assert laplacian(flat)[inner].max() == 0, "flat image must have zero Laplacian edges"
    assert np.allclose(sharpen(flat)[inner], 100), "sharpen keeps flat areas"

    step = np.zeros((40, 40))
    step[:, 20:] = 200
    e = sobel(step)
    assert e[20, 19:21].max() > 200, "vertical edge not found"
    assert e[20, 10] == 0, "no edge expected far from the step"

    noise = np.random.rand(30, 30) * 255
    for out in (sharpen(noise), unsharp_mask(noise), sobel(noise), laplacian(noise)):
        assert out.min() >= 0 and out.max() <= 255, "values outside 0..255"
    print("All tests passed.")


# ----------------------------------------------------------------------
# Demo + figure
# ----------------------------------------------------------------------
def make_test_image(n=128):
    """Used only when no image path is given."""
    img = np.full((n, n), 60.0)
    img[20:70, 20:70] = 200
    yy, xx = np.ogrid[:n, :n]
    img[(yy - 90) ** 2 + (xx - 90) ** 2 < 25 ** 2] = 140
    return img


def main():
    run_tests()
    img = load_gray(sys.argv[1]) if len(sys.argv) > 1 else make_test_image()
    img = img.astype(np.float64)

    compare_with_scipy(img)

    sharp = sharpen(img)
    unsharp = unsharp_mask(img)
    sob = sobel(img)
    lap = laplacian(img)
    sob_bw = threshold(sob, 60)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [("Original", img), ("Sharpen (kernel)", sharp),
              ("Unsharp mask", unsharp), ("Sobel edges", sob),
              ("Laplacian (LoG)", lap), ("Sobel threshold", sob_bw)]
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for ax, (title, data) in zip(axes.ravel(), panels):
        ax.imshow(data, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig("results_C.png", dpi=120)
    print("\nSaved results_C.png")


if __name__ == "__main__":
    main()
