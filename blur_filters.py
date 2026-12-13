"""Sinath Naihouy: box blur and Gaussian blur (3x3, 5x5) using Member A's convolve()."""
Run:  python blur_filters.py images/photo.jpg
"""
import sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter, gaussian_filter

try:
    from convolution import load_gray, convolve    # Member A's code
except ImportError:                                # stand-in so this runs alone
    def load_gray(path):
        from PIL import Image
        return np.asarray(Image.open(path).convert("L"), dtype=float)

    def convolve(image, kernel):
        kernel = np.flipud(np.fliplr(kernel))
        kh, kw = kernel.shape
        ph, pw = kh // 2, kw // 2
        padded = np.pad(image, ((ph, ph), (pw, pw)), mode="constant")
        out = np.zeros_like(image, dtype=float)
        for i in range(image.shape[0]):
            for j in range(image.shape[1]):
                out[i, j] = np.sum(padded[i:i + kh, j:j + kw] * kernel)
        return out

# ---------- kernels ----------
def box_kernel(size):
    return np.ones((size, size)) / (size * size)

def gaussian_kernel(size, sigma=1.0):
    r = size // 2
    ax = np.arange(-r, r + 1)
    xx, yy = np.meshgrid(ax, ax)
    k = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))   # G(x,y) = exp(-(x^2+y^2)/2s^2)
    return k / k.sum()                              # weights sum to 1

# ---------- filters ----------
def box_blur(img, size=3):
    return convolve(img, box_kernel(size))

def gaussian_blur(img, size=3, sigma=1.0):
    return convolve(img, gaussian_kernel(size, sigma))

# ---------- metrics ----------
def psnr(a, b):
    mse = np.mean((a - b) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255**2 / mse)

def sharpness(img):
    """Variance of the Laplacian: lower = blurrier."""
    lap = img[1:-1, :-2] + img[1:-1, 2:] + img[:-2, 1:-1] + img[2:, 1:-1] - 4 * img[1:-1, 1:-1]
    return lap.var()

# ---------- checks vs built-in ----------
def check(img, sigma=1.0):
    print(f"{'filter':<14}{'matches built-in':<18}max diff")
    for s in (3, 5):
        mine = box_blur(img, s)
        ref = uniform_filter(img, size=s, mode="constant", cval=0)
        print(f"{'box ' + str(s) + 'x' + str(s):<14}{str(np.allclose(mine, ref)):<18}{np.abs(mine-ref).max():.2e}")
    for s in (3, 5):
        mine = gaussian_blur(img, s, sigma)
        ref = gaussian_filter(img, sigma, truncate=(s // 2) / sigma, mode="constant", cval=0)
        print(f"{'gauss ' + str(s) + 'x' + str(s):<14}{str(np.allclose(mine, ref)):<18}{np.abs(mine-ref).max():.2e}")
    print("kernels sum to 1:", all(np.isclose(k.sum(), 1) for k in
          [box_kernel(3), box_kernel(5), gaussian_kernel(3), gaussian_kernel(5)]))
    print("\nGaussian 3x3 kernel (sigma=1):\n", np.round(gaussian_kernel(3), 4))
    print("Gaussian 5x5 kernel (sigma=1):\n", np.round(gaussian_kernel(5), 4))

def strength_table(img):
    print(f"\n{'filter':<14}{'sharpness (Lap var)':<22}MSE vs original")
    print(f"{'original':<14}{sharpness(img):<22.1f}0.0")
    for name, out in [("box 3x3", box_blur(img, 3)), ("box 5x5", box_blur(img, 5)),
                      ("gauss 3x3", gaussian_blur(img, 3)), ("gauss 5x5", gaussian_blur(img, 5))]:
        print(f"{name:<14}{sharpness(out):<22.1f}{np.mean((out-img)**2):.1f}")

def noise_demo(img, seed=0):
    rng = np.random.default_rng(seed)
    noisy = np.clip(img + rng.normal(0, 25, img.shape), 0, 255)
    print(f"\nNoise removal (PSNR vs clean, higher = better)\n{'noisy':<14}{psnr(img, noisy):.2f} dB")
    res = {}
    for name, out in [("box 3x3", box_blur(noisy, 3)), ("box 5x5", box_blur(noisy, 5)),
                      ("gauss 3x3", gaussian_blur(noisy, 3)), ("gauss 5x5", gaussian_blur(noisy, 5))]:
        res[name] = out
        print(f"{name:<14}{psnr(img, out):.2f} dB")
    return noisy, res

# ---------- figure ----------
def demo(img, noisy, res, out="results_B.png"):
    panels = [("Original", img), ("Box 3x3", box_blur(img, 3)), ("Box 5x5", box_blur(img, 5)),
              ("Gaussian 3x3", gaussian_blur(img, 3)), ("Gaussian 5x5", gaussian_blur(img, 5)),
              ("Noisy", noisy)]
    fig, ax = plt.subplots(2, 3, figsize=(12, 8))
    for a, (t, im) in zip(ax.ravel(), panels):
        a.imshow(im, cmap="gray", vmin=0, vmax=255); a.set_title(t); a.axis("off")
    plt.tight_layout(); plt.savefig(out, dpi=120); print("saved", out)

if __name__ == "__main__":
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        img = load_gray(sys.argv[1])
    else:
        img = np.zeros((120, 120)); img[30:90, 30:90] = 200
        yy, xx = np.ogrid[:120, :120]; img[(yy-60)**2 + (xx-60)**2 < 400] = 255
    check(img)
    strength_table(img)
    noisy, res = noise_demo(img)
    demo(img, noisy, res)