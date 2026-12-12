import base64

import numpy as np
import pytest
from PIL import Image

from cactus.mlx.vision import load_image


@pytest.mark.parametrize("orientation, transform", [
    (2, Image.Transpose.FLIP_LEFT_RIGHT),
    (6, Image.Transpose.ROTATE_270),
])
def test_load_image_honors_exif_orientation(tmp_path, orientation, transform):
    image = Image.fromarray(np.arange(18, dtype=np.uint8).reshape(2, 3, 3))
    image.getexif()[274] = orientation
    path = tmp_path / "photo.png"
    image.save(path, exif=image.getexif())
    data_url = "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")

    expected = np.asarray(image.transpose(transform))
    for source in (image, path, data_url):
        np.testing.assert_array_equal(load_image(source), expected)
    assert image.size == (3, 2)
    assert image.getexif()[274] == orientation


def test_load_image_preserves_untagged_rgb_pixels():
    pixels = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    np.testing.assert_array_equal(load_image(pixels), pixels)
