"""Uploads that are broken, hostile or simply not a picture from this camera."""

import io
import struct
import zlib

import numpy as np
import pytest
from PIL import Image

from inspection.imaging import MAX_BYTES, BadImage, read_image
from synth.render import render
from tests.conftest import png

GOOD = render("good", [31, 0]).image


def chunk(kind, body):
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))


def bomb(w, h):
    """A valid PNG header for a huge picture, with a tiny body."""
    head = chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    return b"\x89PNG\r\n\x1a\n" + head + chunk(b"IDAT", zlib.compress(b"\0" * 1000)) + chunk(b"IEND", b"")


def saved(img, fmt, **kw):
    buf = io.BytesIO()
    img.save(buf, fmt, **kw)
    return buf.getvalue()


def test_png_and_jpeg_are_read():
    image, kind = read_image(png(GOOD))
    assert kind == "PNG" and (image == GOOD).all()
    image, kind = read_image(png(GOOD, "JPEG", quality=95))
    assert kind == "JPEG" and image.shape == GOOD.shape


def test_grey_pictures_become_three_channels():
    assert read_image(saved(Image.fromarray(GOOD).convert("L"), "PNG"))[0].shape == (512, 512, 3)


@pytest.mark.parametrize(
    "data",
    [
        b"", b"\0" * 100, b"not a picture", b"<svg xmlns='http://www.w3.org/2000/svg'/>", b"%PDF-1.7", b"\x89PNG\r\n\x1a\n",
        b"\xff\xd8\xff\xe0", b"x" * (MAX_BYTES + 1),
        bomb(512, 512), bomb(100_000, 100_000), bomb(512, 60_000), bomb(0, 0), bomb(511, 512),
        saved(Image.new("RGB", (512, 512)), "GIF"), saved(Image.new("RGB", (512, 512)), "TIFF"),
        saved(Image.new("RGB", (512, 512)), "BMP"), saved(Image.new("RGB", (512, 512)), "WEBP"),
        saved(Image.new("RGBA", (512, 512)), "PNG"), saved(Image.new("CMYK", (512, 512)), "JPEG"),
        saved(Image.new("I;16", (512, 512)), "PNG"), saved(Image.new("P", (512, 512)), "PNG"),
        saved(Image.new("RGB", (512, 512)), "PNG", save_all=True, append_images=[Image.new("RGB", (512, 512), "red")]),
    ],
)  # fmt: skip
def test_everything_else_is_refused(data):
    with pytest.raises(BadImage) as e:
        read_image(data)
    assert len(str(e.value)) < 160 and "Traceback" not in str(e.value)


def test_truncated_files_are_refused():
    for fmt in ("PNG", "JPEG"):
        data = png(GOOD, fmt)
        for share in (0.02, 0.3, 0.7, 0.95):
            with pytest.raises(BadImage):
                read_image(data[: int(len(data) * share)])


def test_random_damage_never_escapes_as_another_error():
    rng = np.random.default_rng(5)
    for fmt in ("PNG", "JPEG"):
        clean = np.frombuffer(png(GOOD, fmt), np.uint8)
        for _ in range(150):
            data = clean.copy()
            where = rng.integers(0, len(data) if rng.random() < 0.5 else 200, int(rng.integers(1, 12)))
            data[where] = rng.integers(0, 256, len(where))
            try:
                image, _ = read_image(data.tobytes())
                assert image.shape == (512, 512, 3) and image.dtype == np.uint8
            except BadImage:
                pass
