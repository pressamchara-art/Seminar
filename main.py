from image_loader import choose_image
from image_compression import compress_svd, compress_haar, compress_fourier, mse
from plotting import plot_results

# Choose one image
image = choose_image()

if image is None:
    raise SystemExit("No image selected.")

# Compression setting: keep this percentage of coefficients / singular values
KEEP_PERCENT = 15

# Run all three compression methods
svd_image, singular_values, k = compress_svd(image, KEEP_PERCENT)
haar_image = compress_haar(image, KEEP_PERCENT)
fourier_image = compress_fourier(image, KEEP_PERCENT)

# Print reconstruction errors
print(f"Image size: {image.shape[1]} x {image.shape[0]}")
print(f"SVD singular values kept: {k} / {len(singular_values)}")
print(f"SVD MSE:     {mse(image, svd_image):.2f}")
print(f"Haar MSE:    {mse(image, haar_image):.2f}")
print(f"Fourier MSE: {mse(image, fourier_image):.2f}")

# Display original and all three reconstructions
plot_results(image, svd_image, haar_image, fourier_image, singular_values, k)
