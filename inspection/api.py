"""The HTTP interface. Run it with: python -m inspection.api"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import sys
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.security import APIKeyHeader

from inspection.imaging import MAX_BYTES, BadImage, read_image
from inspection.pipeline import Inspector
from inspection.spec import PART, ROOT
from inspection.store import Store

key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def _keys() -> dict[str, str]:
    """INSPECT_API_KEYS is "name:key,name:key". Without it, one key is made up at start and printed."""
    raw = os.environ.get("INSPECT_API_KEYS", "").strip()
    if not raw:
        key = secrets.token_urlsafe(24)
        print(f"INSPECT_API_KEYS is not set. Key for this run only: {key}", file=sys.stderr, flush=True)
        return {"local": key}
    keys = {}
    for item in raw.split(","):
        name, sep, key = item.strip().partition(":")
        if not sep or not name or len(key) < 16:
            raise SystemExit("INSPECT_API_KEYS must look like name:key, with keys of at least 16 characters")
        keys[name] = key
    return keys


def caller(request: Request, key: str | None = Depends(key_header)) -> str:
    who = None
    for name, known in request.app.state.keys.items():
        if hmac.compare_digest((key or "").encode(), known.encode()):
            who = name
    if who is None:
        raise HTTPException(401, "Send a valid key in the X-API-Key header.")
    return who


async def _body(request: Request) -> bytes:
    """Reads the body, giving up as soon as it is too long, whatever Content-Length claims."""
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > MAX_BYTES:
            raise HTTPException(413, f"The file is larger than {MAX_BYTES // 2**20} MB.")
    return bytes(data)


def create_app(*, inspector: Inspector | None = None, store: Store | None = None, keys: dict | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        app.state.inspector = inspector or Inspector.active()
        app.state.store = store or Store(Path(os.environ.get("INSPECT_DATA", ROOT / "var")) / "station.sqlite3")
        app.state.keys = keys or _keys()
        yield
        if store is None:
            app.state.store.close()

    app = FastAPI(title="Visual inspection station", version="0.1.0", lifespan=lifespan)

    @app.get("/api/health")
    def health():
        return {"status": "ok"}

    @app.get("/api/model")
    def model(who: str = Depends(caller)):
        i = app.state.inspector
        return {"model": i.name, "part": PART.name, "threads": i.threads, "thresholds": i.thresholds.as_dict()}

    @app.post(
        "/api/inspections",
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {t: {"schema": {"type": "string", "format": "binary"}} for t in ("image/png", "image/jpeg")},
            }
        },
    )
    async def inspect(request: Request, who: str = Depends(caller)):
        """Send one PNG or JPEG as the request body. Sending the same picture again returns the first record."""
        data = await _body(request)
        try:
            image, _ = await run_in_threadpool(read_image, data)
        except BadImage as e:
            raise HTTPException(422, str(e)) from None
        # Hash the pixels, not the file: the same picture saved twice is still the same picture.
        digest = hashlib.sha256(image.tobytes()).hexdigest()
        known = app.state.store.by_image(digest)
        if known:
            return {**known, "duplicate": True}
        r = await run_in_threadpool(app.state.inspector.inspect, image)
        record, new = app.state.store.add(
            image_sha256=digest, received_by=who, model=app.state.inspector.name, verdict=r.decision.verdict,
            headline=r.decision.headline, findings=[asdict(f) for f in r.decision.findings], milliseconds=r.milliseconds,
        )  # fmt: skip
        return {**record, "duplicate": not new}

    return app


def main():
    import uvicorn

    host, port = os.environ.get("INSPECT_HOST", "127.0.0.1"), int(os.environ.get("INSPECT_PORT", "8280"))
    uvicorn.run(create_app(), host=host, port=port)


if __name__ == "__main__":
    main()
