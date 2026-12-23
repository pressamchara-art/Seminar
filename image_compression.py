import numpy as np
import pywt


def keep_largest(values, keep_fraction):
    """Keep the coefficients with the largest absolute values."""
    flat = np.asarray(values).ravel()
    count = max(1, int(round(flat.size * keep_fraction)))
    indices = np.argpartition(np.abs(flat), -count)[-count:]

    result = np.zeros_like(flat)
    result[indices] = flat[indices]
    return result.reshape(values.shape)


def compress_svd(image, keep_percent):
    U, singular_values, VT = np.linalg.svd(image, full_matrices=False)

    # Keep the largest singular values
    k = max(1, int(round(len(singular_values) * keep_percent / 100)))
    reconstructed = U[:, :k] @ np.diag(singular_values[:k]) @ VT[:k, :]

    return reconstructed, singular_values, k


def compress_haar(image, keep_percent):
    fraction = keep_percent / 100

    coeffs = pywt.wavedec2(
        image, wavelet="haar", level=2
    )
    coeff_array, coeff_slices = pywt.coeffs_to_array(coeffs)

    kept = keep_largest(coeff_array, fraction)
    new_coeffs = pywt.array_to_coeffs(
        kept, coeff_slices, output_format="wavedec2"
    )

    reconstructed = pywt.waverec2(
        new_coeffs, wavelet="haar"
    )
    return reconstructed[:image.shape[0], :image.shape[1]]


def compress_fourier(image, keep_percent):
    fraction = keep_percent / 100

    coeffs = np.fft.fft2(image)
    kept = keep_largest(coeffs, fraction)

    # Inverse transform returns the reconstructed image
    return np.fft.ifft2(kept).real


def mse(original, reconstructed):
    return np.mean((original - reconstructed) ** 2)
