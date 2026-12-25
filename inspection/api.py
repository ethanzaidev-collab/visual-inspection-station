"""The HTTP interface and the pages behind it.

python -m inspection.api           a station for real use: accounts, API keys, no simulated camera
python -m inspection.api --demo    a station to look at: simulated camera, one click to sign in, this computer only
"""

from __future__ import annotations

import argparse
import hmac
import io
import os
import secrets
import sys
from contextlib import asynccontextmanager
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi import Path as PathParameter
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, FiniteFloat, StringConstraints
from starlette.middleware.trustedhost import TrustedHostMiddleware

from inspection import accounts, report
from inspection.accounts import MAY
from inspection.camera import SimulatedCamera
from inspection.decision import CARE_TO_CHOOSE as CARE
from inspection.decision import CERTAINTY, OperatingPoint
from inspection.imaging import MAX_BYTES, BadImage
from inspection.registry import ModelError
from inspection.station import KINDS, MIN_REVIEWED, NotAllowed, Station
from inspection.store import Conflict

PAGES = Path(__file__).parent / "pages"
COOKIE = "station_session"
DEMO_PEOPLE = {"operator": "Ines Halvard", "reviewer": "Mara Quint", "supervisor": "Theo Brandvik"}
MAX_JSON = 64 * 1024
LARGEST = 2**63 - 1  # what the database can hold
# Plain digits only: int() would also take "1.0", " 1" and the digits of other scripts.
Number = Annotated[str, PathParameter(pattern=r"^[1-9][0-9]{0,17}$"), AfterValidator(int)]

HEADERS = {
    "Content-Security-Policy": "default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; "
    "object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class SignIn(Body):
    name: Annotated[str, StringConstraints(max_length=60)]
    password: Annotated[str, StringConstraints(max_length=200)]


class DemoSignIn(Body):
    role: Literal["operator", "reviewer", "supervisor"]


class Review(Body):
    good: bool
    kind: Literal[KINDS] | None = None
    box: Annotated[list[Annotated[int, Field(ge=0, le=448)]], Field(min_length=4, max_length=4)] | None = None
    note: Annotated[str, StringConstraints(max_length=300)] = ""
    replaces: int | None = None


class Point(Body):
    care: Annotated[FiniteFloat, Field(ge=CARE[0], le=CARE[1])]
    certainty: Annotated[FiniteFloat, Field(ge=CERTAINTY[0], le=CERTAINTY[1])]


class CameraSettings(Body):
    running: bool | None = None
    dim: bool | None = None
    moved: bool | None = None


class NextPart(Body):
    kind: Annotated[str, StringConstraints(max_length=30)]


def api_keys() -> dict[str, str]:
    """INSPECT_API_KEYS is "name:key,name:key". Without it no machine can send pictures."""
    keys = {}
    for item in filter(None, (x.strip() for x in os.environ.get("INSPECT_API_KEYS", "").split(","))):
        name, sep, key = item.partition(":")
        if not sep or not name or len(key) < 16:
            raise SystemExit("INSPECT_API_KEYS must look like name:key, with keys of at least 16 characters")
        keys[name] = key
    return keys


class Caller(BaseModel):
    name: str
    role: str


def identify(request: Request) -> Caller | None:
    given = request.headers.get("x-api-key")
    if given is not None:
        who = None
        for name, known in request.app.state.keys.items():
            if hmac.compare_digest(given.encode(), known.encode()):
                who = Caller(name=name, role="machine")
        return who
    token = request.cookies.get(COOKIE)
    if token:
        user = request.app.state.station.store.session_user(accounts.token_hash(token))
        if user:
            return Caller(name=user["name"], role=user["role"])
    return None


def allowed_to(what: str):
    """A dependency that lets a request through only if the caller's role may do ``what``."""
    roles = MAY[what]

    def check(request: Request) -> Caller:
        who = identify(request)
        if who is None:
            raise HTTPException(401, "Sign in, or send a valid key in the X-API-Key header.")
        if who.role not in roles:
            raise HTTPException(403, f"This needs the role {' or '.join(sorted(roles - {'machine'}))}.")
        return who

    check.what = what
    return Depends(check)


async def _body(request: Request, most: int) -> bytes:
    """Reads the body, giving up as soon as it is too long, whatever Content-Length claims."""
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > most:
            raise HTTPException(413, f"The file is larger than {most // 2**20} MB.")
    return bytes(data)


def public(row: dict) -> dict:
    """An inspection as callers see it: without the raw measurements."""
    hidden = {"evidence", "stats", "good", "kind", "note", "reviewer", "reviewed_at", "review_id"}
    out = {k: v for k, v in row.items() if k not in hidden}
    out["tightened"] = bool(row["tightened"])
    out["review"] = (
        {
            "id": row["review_id"],
            "by": row["reviewer"],
            "at": row["reviewed_at"],
            "good": bool(row["good"]),
            "kind": row["kind"],
            "note": row["note"],
        }
        if row["review_id"] is not None
        else None
    )
    return out


def create_app(
    station: Station, *, demo: bool = False, keys: dict[str, str] | None = None, takt: float | None = None, hosts=None
) -> FastAPI:
    throttle = accounts.Throttle()

    @asynccontextmanager
    async def lifespan(app):
        yield
        if app.state.camera:
            await run_in_threadpool(app.state.camera.close)
        station.close()

    # The built-in documentation pages load scripts from another server. docs/api.md takes their place.
    app = FastAPI(
        title="Visual inspection station", version="1.0.0", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None
    )
    app.state.station, app.state.keys = station, keys or {}
    app.state.camera = SimulatedCamera(station, takt) if demo else None
    if demo:
        for role, name in DEMO_PEOPLE.items():
            if station.store.user(name) is None:
                station.store.add_user(name, role, accounts.hash_password(secrets.token_hex(16)), by="demo")
    # Refusing other host names keeps a page elsewhere from reaching this server under a name of its own.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts or ["127.0.0.1", "localhost"])

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if (
            request.method not in ("GET", "HEAD")
            and "x-api-key" not in request.headers
            and request.headers.get("x-station") != "1"
        ):
            # A form on another site can send a request, but it cannot add a header to it.
            response = JSONResponse({"detail": "The X-Station header is missing."}, 403)
        elif int(length if (length := request.headers.get("content-length", "")).isdigit() else 0) > (
            MAX_BYTES if request.url.path == "/api/inspections" else MAX_JSON
        ):
            response = JSONResponse({"detail": "The request is too large."}, 413)
        else:
            response = await call_next(request)
        for k, v in HEADERS.items():
            response.headers.setdefault(k, v)
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid(_, e: RequestValidationError):
        first = e.errors()[0]
        where = ".".join(str(x) for x in first["loc"][1:]) or "request"
        return JSONResponse({"detail": f"{where}: {first['msg']}"}, 422)

    @app.exception_handler(ModelError)
    async def no_model(_, e):
        return JSONResponse({"detail": str(e)}, 404)

    @app.exception_handler(NotAllowed)
    @app.exception_handler(Conflict)
    async def refused(_, e):
        return JSONResponse({"detail": str(e)}, 409)

    # --- signing in

    @app.get("/api/health")
    def health():
        return {"status": "ok"}

    @app.get("/api/session")
    def me(request: Request):
        who = identify(request)
        people = [{"role": r, "name": n} for r, n in DEMO_PEOPLE.items()] if demo else []
        may = sorted(k for k, roles in MAY.items() if who and who.role in roles)
        return {"name": who and who.name, "role": who and who.role, "may": may, "demo": demo, "demo_people": people}

    def welcome(response: Response, request: Request, user: dict) -> dict:
        response.set_cookie(
            COOKIE, accounts.open_session(station.store, user), max_age=accounts.SESSION_HOURS * 3600, httponly=True, samesite="strict",
            secure=request.url.scheme == "https",
        )  # fmt: skip
        return {"name": user["name"], "role": user["role"]}

    @app.post("/api/session")
    def sign_in(body: SignIn, request: Request, response: Response):
        wait = throttle.wait(body.name)
        if wait > 0:
            raise HTTPException(
                429, f"Too many wrong passwords. Try again in {wait:.0f} seconds.", {"Retry-After": str(int(wait) + 1)}
            )
        user = station.store.user(body.name)
        if not accounts.password_fits(body.password, user["password"] if user else None):
            throttle.failed(body.name)
            raise HTTPException(401, "The name or the password is wrong.")
        throttle.worked(body.name)
        return welcome(response, request, user)

    if demo:

        @app.post("/api/session/demo")
        def demo_sign_in(body: DemoSignIn, request: Request, response: Response):
            return welcome(response, request, station.store.user(DEMO_PEOPLE[body.role]))

    @app.delete("/api/session")
    def sign_out(request: Request, response: Response):
        token = request.cookies.get(COOKIE)
        if token:
            station.store.end_session(accounts.token_hash(token))
        response.delete_cookie(COOKIE, httponly=True, samesite="strict")
        return {"name": None}

    # --- parts

    @app.post("/api/inspections")
    async def inspect(request: Request, who: Annotated[Caller, allowed_to("send pictures")]):
        """One PNG or JPEG as the request body. Sending the same picture again returns the first record."""
        data = await _body(request, MAX_BYTES)
        try:
            record, new = await run_in_threadpool(station.receive, data, who.name)
        except BadImage as e:
            raise HTTPException(422, str(e)) from None
        return {**public(record), "duplicate": not new}

    @app.get("/api/inspections/{number}")
    def one(number: Number, who: Annotated[Caller, allowed_to("see parts")]):
        row = station.store.inspection(number)
        if row is None:
            raise HTTPException(404, "There is no such part.")
        return {**public(row), "reviews": station.store.reviews_of(number)}

    @app.get("/api/inspections/{number}/picture")
    def picture(number: Number, who: Annotated[Caller, allowed_to("see parts")], view: Literal["plate", "frame"] = "plate"):
        got = station.picture(number, straight=view == "plate")
        if got is None or (isinstance(got, Path) and not got.is_file()):
            raise HTTPException(404, "There is no such picture.")
        cache = {"Cache-Control": "private, max-age=3600"}
        if isinstance(got, np.ndarray):
            buf = io.BytesIO()
            Image.fromarray(got).save(buf, "PNG", compress_level=1)
            return Response(buf.getvalue(), media_type="image/png", headers=cache)
        return FileResponse(got, media_type="image/png", headers=cache)

    @app.get("/api/line")
    def line(
        who: Annotated[Caller, allowed_to("see parts")],
        after: Annotated[int, Query(ge=0, le=LARGEST)] = 0,
        limit: Annotated[int, Query(ge=1, le=60)] = 24,
    ):
        """What a screen beside the line needs. ``after`` leaves out parts the caller already has."""
        day, shift = report.shift_at(datetime.now(UTC))
        return {
            "parts": [public(p) for p in station.store.recent(after, limit)],
            "shift": report.so_far(station.store, day, shift),
            "drift": station.drift_state(),
            "model": station.inspector.name,
            "waiting": station.store.waiting_count(),
            "camera": app.state.camera.state() if app.state.camera else None,
        }

    def camera() -> SimulatedCamera:
        if app.state.camera is None:
            raise HTTPException(404, "This station has no simulated camera.")
        return app.state.camera

    @app.post("/api/camera")
    def set_camera(body: CameraSettings, who: Annotated[Caller, allowed_to("run the line")]):
        changed = body.model_dump(exclude_none=True)
        camera().set(**changed)
        if changed:
            station.store.note(who.name, "simulated camera changed", **changed)
        return camera().state()

    @app.post("/api/camera/next")
    def next_part(body: NextPart, who: Annotated[Caller, allowed_to("run the line")]):
        try:
            camera().ask_for(body.kind)
        except ValueError as e:
            raise HTTPException(422, str(e)) from None
        return camera().state()

    # --- reviews

    @app.get("/api/reviews/waiting")
    def waiting(who: Annotated[Caller, allowed_to("review")]):
        return {"parts": [public(p) for p in station.store.waiting()], "count": station.store.waiting_count(), "kinds": KINDS}

    @app.post("/api/inspections/{number}/review")
    def review(number: Number, body: Review, who: Annotated[Caller, allowed_to("review")]):
        try:
            box = tuple(body.box) if body.box else None
            row = station.review(
                number, who.name, good=body.good, kind=body.kind, box=box, note=body.note, replaces=body.replaces
            )
        except KeyError:
            raise HTTPException(404, "There is no such part.") from None
        return public(row)

    # --- the operating point

    @app.get("/api/operating-point")
    def operating_point(who: Annotated[Caller, allowed_to("see settings")]):
        p = station.chosen
        return {
            "care": p.care, "certainty": p.certainty, "ranges": {"care": CARE, "certainty": CERTAINTY}, "model": station.inspector.name,
            "tightened": station.monitor.active, "measured": station.measured(p), "history": station.store.operating_points(20),
        }  # fmt: skip

    @app.get("/api/operating-point/preview")
    def preview(
        who: Annotated[Caller, allowed_to("see settings")],
        care: Annotated[FiniteFloat, Query(ge=CARE[0], le=CARE[1])],
        certainty: Annotated[FiniteFloat, Query(ge=CERTAINTY[0], le=CERTAINTY[1])],
    ):
        return station.measured(OperatingPoint(care, certainty))

    @app.put("/api/operating-point")
    def set_operating_point(body: Point, who: Annotated[Caller, allowed_to("change settings")]):
        return station.set_operating_point(who.name, body.care, body.certainty)

    # --- models

    @app.get("/api/models")
    def models(who: Annotated[Caller, allowed_to("see settings")]):
        jobs = station.store.jobs()
        running = next((j for j in jobs if j["state"] == "running"), None)
        return {
            "models": station.models(), "jobs": jobs, "reviewed": len(station.store.reviewed()), "needed": MIN_REVIEWED,
            "cannot_train": station.can_train(), "progress": station.training_progress(running["model"]) if running else [],
        }  # fmt: skip

    @app.get("/api/models/{name}/comparison")
    def comparison(name: str, who: Annotated[Caller, allowed_to("see settings")]):
        return station.compare(name)

    @app.post("/api/models/{name}/use")
    def use(name: str, who: Annotated[Caller, allowed_to("change settings")]):
        return {"done": station.activate(name, who.name), "model": station.inspector.name}

    @app.post("/api/models")
    def train(who: Annotated[Caller, allowed_to("train")]):
        return {"model": station.start_training(who.name)}

    # --- report and log

    def which(day: date | None, shift: str | None) -> tuple[date, str]:
        today, current = report.shift_at(datetime.now(UTC))
        if shift is not None and shift not in report.SHIFTS:
            raise HTTPException(422, f"shift: one of {', '.join(report.SHIFTS)}")
        if day is not None and not date(2000, 1, 1) <= day <= date(2199, 12, 31):
            raise HTTPException(422, "day: out of range")
        return day or today, shift or current

    @app.get("/api/report")
    def shift_report(who: Annotated[Caller, allowed_to("see parts")], day: date | None = None, shift: str | None = None):
        return {**report.build(station.store, *which(day, shift)), "shifts": list(report.SHIFTS)}

    @app.get("/api/report.csv")
    def shift_csv(who: Annotated[Caller, allowed_to("see parts")], day: date | None = None, shift: str | None = None):
        d, s = which(day, shift)
        name = f"inspection-{d.isoformat()}-{s}.csv"
        return PlainTextResponse(
            report.as_csv(station.store, d, s),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{name}"'},
        )

    @app.get("/api/log")
    def log(who: Annotated[Caller, allowed_to("read the log")], before: Annotated[int | None, Query(ge=1, le=LARGEST)] = None):
        intact, n = station.store.log_is_intact()
        return {"entries": station.store.log(before), "intact": intact, "count": n}

    @app.api_route("/api/{rest:path}", methods=["GET", "POST", "PUT", "DELETE"], include_in_schema=False)
    def nothing(rest: str):
        raise HTTPException(404, "There is nothing here.")

    if PAGES.is_dir():
        app.mount("/", StaticFiles(directory=PAGES, html=True), name="pages")
    return app


def main():
    import uvicorn

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true")
    demo = ap.parse_args().demo
    host, port = os.environ.get("INSPECT_HOST", "127.0.0.1"), int(os.environ.get("INSPECT_PORT", "8280"))
    if demo and host not in ("127.0.0.1", "localhost"):
        # Anyone who can open the demo can sign in as anyone.
        raise SystemExit("The demo only listens on this computer. Unset INSPECT_HOST, or run without --demo.")
    hosts = [h for h in os.environ.get("INSPECT_ALLOWED_HOSTS", "").split(",") if h] or None
    # A demo keeps its own records: its one-click accounts must never open a real station's data.
    station = Station(accounts.data_folder() / "demo" if demo else accounts.data_folder())
    app = create_app(station, demo=demo, keys=api_keys(), hosts=hosts)
    print(f"Open http://{host}:{port}", file=sys.stderr, flush=True)
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
