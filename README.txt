Three image compression methods

Files:
- main.py: run this file to choose an image and see all three results.
- image_loader.py: image selection and grayscale conversion.
- compression.py: SVD, Haar wavelet, and Fourier compression functions.
- plotting.py: plots the original image and the three reconstructions.

Install dependencies:
    pip install numpy matplotlib pillow PyWavelets

Run:
    python main.py

Change KEEP_PERCENT in main.py to change how many values/coefficients are retained.
