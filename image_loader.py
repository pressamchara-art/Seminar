import numpy as np
from PIL import Image
from tkinter import Tk, filedialog


def choose_image():
    root = Tk()
    root.withdraw()
    path = filedialog.askopenfilename(
        title="Choose an image",
        filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp")]
    )
    root.destroy()

    if not path:
        return None

    image = Image.open(path).convert("L")

    # Resize large images to keep SVD reasonably fast
    max_side = 256
    if max(image.size) > max_side:
        image.thumbnail((max_side, max_side))

    return np.asarray(image, dtype=float)
