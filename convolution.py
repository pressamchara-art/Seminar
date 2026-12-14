"""Member A: image loading and 2D convolution written from scratch.

Run:  python convolution.py                      (uses images/circle.png if it exists)
      python convolution.py images/photo.jpg     (uses your own picture)
"""
import sys
import os
import numpy as np


# ---------- the two functions everyone else imports ----------
def load_gray(path):
    """Read an image file and return a 2D float matrix (0-255)."""
    from PIL import Image
    return np.asarray(Image.open(path).convert("L"), dtype=float)


def convolve(image, kernel):
    """2D convolution, zero padding, output has the same size as the input.

    For every pixel: take the patch under the kernel, multiply element by
    element, add everything up. The kernel is flipped (true convolution).
    """
    kernel = np.flipud(np.fliplr(kernel))
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(image, ((ph, ph), (pw, pw)), mode="constant")
    out = np.zeros_like(image, dtype=float)
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            out[i, j] = np.sum(padded[i:i + kh, j:j + kw] * kernel)
    return out


# ---------- everything below only runs when you run this file ----------
def self_test(img):
    """Compare our convolve() with scipy's built-in convolve2d."""
    from scipy.signal import convolve2d
    identity = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=float)
    kernels = {
        "identity 3x3": identity,
        "box blur 3x3": np.ones((3, 3)) / 9,
        "sharpen 3x3": np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=float),
        "sobel x 3x3": np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float),
        "box blur 5x5": np.ones((5, 5)) / 25,
    }
    print(f"{'kernel':<14}{'matches convolve2d':<20}max diff")
    for name, k in kernels.items():
        mine = convolve(img, k)
        ref = convolve2d(img, k, mode="same", boundary="fill", fillvalue=0)
        print(f"{name:<14}{str(np.allclose(mine, ref)):<20}{np.abs(mine - ref).max():.2e}")
    print("identity returns the original:", np.allclose(convolve(img, identity), img))
    print("output size equals input size:",
          convolve(img, kernels["box blur 3x3"]).shape == img.shape)


def show_matrices(img):
    """Print a small example and a corner of the real image as matrices."""
    np.set_printoptions(precision=1, suppress=True, linewidth=120)
    small = np.array([[10, 10, 10, 90, 90]] * 5, dtype=float)
    box = np.ones((3, 3)) / 9

    print("\n--- small example ---")
    print("Image I (5x5):\n", small)
    print("Kernel K (shown x9, real weights are 1/9):\n", box * 9)
    print("Output O = convolve(I, K):\n", convolve(small, box))

    print("\n--- real image ---")
    print("Image size (rows, columns):", img.shape)
    print("Top-left 5x5 corner of the image:\n", img[:5, :5])
    print("Same corner after box blur 3x3:\n", convolve(img, box)[:5, :5])


def save_before_after(img, out="results_A.png"):
    """Save the original and the box-blurred picture side by side."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blur = convolve(img, np.ones((3, 3)) / 9)
    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    for a, title, im in zip(ax, ["Original", "Box blur 3x3"], [img, blur]):
        a.imshow(im, cmap="gray", vmin=0, vmax=255)
        a.set_title(title)
        a.axis("off")
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    print("\nsaved", out)


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "images/circle.png"
    if os.path.exists(path):
        img = load_gray(path)
        print("using image:", path)
    elif len(sys.argv) > 1:
        sys.exit(f"File not found: {path}")
    else:
        print("no image given and images/circle.png not found: using a built-in test picture")
        img = np.zeros((120, 120))
        img[30:90, 30:90] = 200
        yy, xx = np.ogrid[:120, :120]
        img[(yy - 60) ** 2 + (xx - 60) ** 2 < 400] = 255

    self_test(img)
    show_matrices(img)
    save_before_after(img)