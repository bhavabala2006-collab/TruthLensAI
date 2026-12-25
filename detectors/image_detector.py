
from PIL import Image
import numpy as np


def analyze_image(uploaded_file):

    image = Image.open(uploaded_file)

    image_format = image.format

    image = image.convert("RGB")

    image_array = np.array(image)

    height, width, channels = image_array.shape

    file_size = uploaded_file.size / 1024

    result = {
        "filename": uploaded_file.name,
        "width": width,
        "height": height,
        "channels": channels,
        "file_size": round(file_size, 2),
        "format": image_format
    }

    return result

