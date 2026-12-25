import io

import pytest
from PIL import Image

from inspection.pipeline import Inspector


@pytest.fixture(scope="session")
def station():
    return Inspector.active(threads=2)


def png(image, fmt="PNG", **kw):
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, fmt, **kw)
    return buf.getvalue()
