# Matrix-Based Image Filtering (Seminar & Project III, Project 6)

Blur, sharpen and detect edges using convolution kernels. We write the
convolution ourselves (no library convolution) and compare it with the
built-in filter.

## Team
| Member | Name              | Part                                             | File               |
| ------ | ----------------- | ------------------------------------------------ | ------------------ |
| A      | Mony Viseth Setha | Convolution basics, `convolve()`                 | `convolution.py`   |
| B      | Sinath Naihouy    | Box and Gaussian blur                            | `blur_filters.py`  |
| C      | Pres Samchara     | Sharpen + edge detection (Sobel, Laplacian)      | `edges_sharpen.py` |
| D      | [name]            | Separable kernels (outer product, rank 1, speed) | `separable.py`     |
| E      | [name]            | Color images, demo, tests, report                | `demo.py`          |

## How it works
- A grayscale image is a matrix of pixel values (0-255).
- A filter is a small kernel matrix (e.g. 3x3).
- Convolution slides the kernel over the image. At each pixel, it multiplies
  the kernel with the patch under it and adds up the products (a weighted
  dot product). The sum is the new pixel.

## Requirements
Python 3.10+ and:
```
pip install numpy pillow scipy matplotlib
```

## How to run
```
python convolution.py images/test_shapes.png     # tests our convolve()
python blur_filters.py images/test_shapes.png    # blur filters, saves results_B.png
```
Replace `images/test_shapes.png` with any image in `images/`.

## Project structure
```
convolution.py    load_gray(), convolve() written from scratch
blur_filters.py   box and Gaussian blur, comparison with scipy
images/           test images
report/           report and slides
results_B.png     blur results
```

## Results so far
- Our `convolve()` matches `scipy.signal.convolve2d` for identity, box blur,
  sharpen and Sobel kernels (max difference about 1e-13).
- Box and Gaussian blur (3x3, 5x5) match the scipy filters.
- Gaussian 3x3 gave the best noise removal in our test (about 24.6 dB
  against 22.6 dB for the noisy image).

## Status
- [x] Convolution (A)
- [x] Blur filters (B)
- [ ] Sharpen and edges (C)
- [ ] Separable kernels (D)
- [ ] Color images, demo, report (E)

## AI use statement
[Say which AI tools you used, what for (e.g. explaining convolution,
debugging), and that you understand and can explain all submitted code.]