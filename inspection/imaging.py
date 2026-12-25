"""Reads an uploaded picture. The bytes come from outside, so everything about them is checked."""

from __future__ import annotations

import io
import warnings

import numpy as np
from PIL import Image

from inspection.spec import PART

MAX_BYTES = 8 * 1024 * 1024
FORMATS = ("PNG", "JPEG")


class BadImage(ValueError):
    """The upload is not a picture this station can inspect. The message is safe to show."""


def read_image(data: bytes) -> tuple[np.ndarray, str]:
    """Returns the pixels (H x W x 3, uint8) and the format. Raises BadImage for anything else."""
    if not data:
        raise BadImage("The file is empty.")
    if len(data) > MAX_BYTES:
        raise BadImage(f"The file is larger than {MAX_BYTES // 2**20} MB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # Pillow only warns about some oversized pictures
            img = Image.open(io.BytesIO(data), formats=FORMATS)
            # Only the header has been read so far. The size is checked before any pixel is unpacked,
            # which is what stops a small file that unpacks to gigabytes.
            if img.size != tuple(PART.frame_px):
                w, h = PART.frame_px
                raise BadImage(f"The station's camera takes {w} x {h} pictures; this one is {img.size[0]} x {img.size[1]}.")
            if getattr(img, "n_frames", 1) != 1:
                raise BadImage("The file holds more than one picture.")
            if img.mode not in ("RGB", "L"):
                raise BadImage(f"Expected an 8-bit colour or grey picture, got mode {img.mode}.")
            kind = img.format
            img.load()
            return np.asarray(img.convert("RGB")), kind
    except BadImage:
        raise
    except Exception:  # Pillow raises many types for broken files; none of them says anything useful to a caller
        raise BadImage("The file is not a readable PNG or JPEG picture.") from None
