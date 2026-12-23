import matplotlib.pyplot as plt
import numpy as np


def plot_results(original, svd, haar, fourier, singular_values, k):
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))

    images = [
        (original, "Original image"),
        (svd, f"SVD reconstruction (k={k})"),
        (haar, "Haar wavelet reconstruction"),
        (fourier, "Fourier reconstruction"),
    ]

    for ax, (image, title) in zip([axes[0, 0], axes[0, 1], axes[0, 2], axes[1, 0]], images):
        ax.imshow(np.clip(image, 0, 255), cmap="gray", vmin=0, vmax=255)
        ax.set_title(title)
        ax.axis("off")

    axes[1, 1].plot(singular_values)
    axes[1, 1].axvline(k - 1, linestyle="--", label=f"Keep first {k}")
    axes[1, 1].set_title("SVD singular values")
    axes[1, 1].set_xlabel("Index")
    axes[1, 1].set_ylabel("Value")
    axes[1, 1].legend()

    axes[1, 2].axis("off")
    plt.tight_layout()
    plt.show()
