"""Member A: image loading and 2D convolution written from scratch.

Run the self-test:  python convolution.py [images/photo.jpg]
"""
import sys, os
import numpy as np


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


def self_test(img):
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
    print("output size equals input size:", convolve(img, kernels["box blur 3x3"]).shape == img.shape)


if __name__ == "__main__":
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        img = load_gray(sys.argv[1])
    else:
        img = np.zeros((120, 120)); img[30:90, 30:90] = 200
        yy, xx = np.ogrid[:120, :120]; img[(yy - 60) ** 2 + (xx - 60) ** 2 < 400] = 255
    self_test(img)
