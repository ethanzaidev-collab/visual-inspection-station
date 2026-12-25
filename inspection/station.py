"""The running station: pictures come in, verdicts, records and alarms come out."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import threading
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image

from inspection import gate, registry
from inspection.decision import PASS, OperatingPoint, spot_check
from inspection.drift import LIMIT, SIGNALS, Monitor
from inspection.evidence import pack
from inspection.imaging import read_image
from inspection.locate import Pose, straighten
from inspection.pipeline import Inspector
from inspection.regions import CLASSES
from inspection.spec import ROOT
from inspection.store import Conflict, Store

KINDS = (*CLASSES, "missing_hole", "hole_size", "other")
MIN_REVIEWED = 10
SPOT_CHECK_EVERY = 4  # while drift is reported


class NotAllowed(Exception):
    """A rule of the station forbids it. The message is for the person who asked."""


class Station:
    def __init__(self, data: Path, *, store: Store | None = None, inspector: Inspector | None = None, retrain_settings="retrain"):
        self.data = data
        self.images = data / "images"
        self.images.mkdir(parents=True, exist_ok=True)
        self.store = store or Store(data / "station.sqlite3")
        self.roots = (registry.MODELS, data / "models")
        self.retrain_settings = retrain_settings
        self._lock = threading.RLock()  # parts are judged one after the other: drift depends on their order
        self._job: subprocess.Popen | None = None
        self._passes_in_drift = 0
        self._known: dict = {}  # the parts behind the numbers on the limits page
        used = self.store.activations()
        name = used[0]["model"] if used else registry.active_name()
        self.inspector = inspector or Inspector(self.folder(name))
        self.monitor = Monitor(self.inspector.reference)
        self._resume()

    def _resume(self):
        """After a restart: the drift chart continues where it was, and a half-finished training is given up."""
        for row in self.store.last_stats():
            if row["stats"] and row["model"] == self.inspector.name:
                self.monitor.add(row["stats"])
        open_ = self.store.open_drift()
        if open_:
            self.monitor.active = True  # only a calm stretch ends an alarm, never a restart
        elif self.monitor.active:
            self.store.drift_began(self._causes(), 0)
        for job in self.store.jobs():
            if job["state"] == "running":
                self.store.end_job(job["id"], "failed", "The station was stopped during training.")

    def close(self):
        if self._job and self._job.poll() is None:
            self._job.terminate()
            self._job.wait(10)

    def folder(self, name: str) -> Path:
        return registry.folder_of(name, *self.roots)

    # --- pictures

    @property
    def chosen(self) -> OperatingPoint:
        row = self.store.operating_point()
        return OperatingPoint(row["care"], row["certainty"]) if row else OperatingPoint()

    def receive(self, data: bytes, who: str) -> tuple[dict, bool]:
        """Inspects one upload. Returns the record and whether the picture is new. Raises BadImage."""
        image, _ = read_image(data)
        return self.receive_pixels(image, who)

    def receive_pixels(self, image: np.ndarray, who: str) -> tuple[dict, bool]:
        # Hash the pixels, not the file: the same picture saved twice is still the same picture.
        digest = hashlib.sha256(image.tobytes()).hexdigest()
        with self._lock:
            known = self.store.by_image(digest)
            if known:
                return known, False
            chosen, tight = self.chosen, self.monitor.active
            point = chosen.tightened() if tight else chosen
            r = self.inspector.inspect(image, point)
            if tight and r.decision.verdict == PASS:
                if self._passes_in_drift % SPOT_CHECK_EVERY == 0:
                    r.decision = spot_check(r.decision, SPOT_CHECK_EVERY)
                self._passes_in_drift += 1
            Image.fromarray(image).save(self.images / f"{digest}.png", compress_level=1)
            stats = r.evidence.stats if r.evidence else {}
            packed = pack(r.evidence, self.inspector.fault(r.evidence) if r.evidence else None)
            record, new = self.store.add_inspection(
                image_sha256=digest, received_by=who, model=self.inspector.name, care=point.care, certainty=point.certainty,
                tightened=int(tight), verdict=r.decision.verdict, headline=r.decision.headline,
                findings=[asdict(f) for f in r.decision.findings], evidence=packed, stats=stats, milliseconds=r.milliseconds,
            )  # fmt: skip
            if stats:
                change = self.monitor.add(stats)
                if change == "alarm":
                    self._passes_in_drift = 0
                    self.store.drift_began(self._causes(), record["id"])
                elif change == "clear":
                    self.store.drift_ended(record["id"])
        return record, new

    def picture(self, number: int, straight: bool) -> Path | np.ndarray | None:
        row = self.store.inspection(number)
        if row is None:
            return None
        path = self.images / f"{row['image_sha256']}.png"
        if not straight or not row["stats"]:
            return path
        s = row["stats"]
        with Image.open(path) as img:
            return straighten(np.asarray(img), Pose(s["x"], s["y"], np.deg2rad(s["angle"]), 0, 0))

    def _causes(self) -> list[str]:
        return [SIGNALS[k] for k in self.monitor.causes()]

    def drift_state(self) -> dict:
        with self._lock:
            d, m = self.monitor.deviations(), self.monitor
            row = self.store.open_drift()
            return {
                "active": m.active,
                "since": row["began_at"] if row else None,
                "causes": self._causes() if m.active else [],
                "signals": [{"name": k, "text": SIGNALS[k], "level": round(m.level[k], 3), "share_of_limit": round(d[k] / LIMIT, 3)} for k in SIGNALS],
                "calm_parts": m.calm,
            }  # fmt: skip

    # --- reviews

    def review(self, number: int, who: str, *, good: bool, kind: str | None, box, note: str, replaces: int | None) -> dict:
        row = self.store.inspection(number)
        if row is None:
            raise KeyError(number)
        if good:
            kind, box = None, None
        elif kind not in KINDS:
            raise NotAllowed("A defective part needs one of the defect kinds.")
        elif box is None:
            boxes = [f["box"] for f in row["findings"] if f["outcome"] != "allowed" and f["box"]]
            box = boxes[0] if boxes else None
        return self.store.add_review(number, who, good=good, kind=kind, box=box, note=note.strip(), replaces=replaces)

    # --- the operating point

    def measured(self, point: OperatingPoint) -> dict:
        """What the model in use did on parts of known condition, judged at this operating point.

        The model that comes with the repository had one run on the sealed test split. A model trained here
        never had one, and is shown on the validation parts its limits were calibrated on.
        """
        folder = self.folder(self.inspector.name)
        if folder not in self._known:
            parts = registry.tested(folder)
            source = "test" if parts else "validation"
            self._known = {folder: (source, parts or registry.seen(folder, "val") + registry.seen(folder, "proxy"))}
        source, parts = self._known[folder]
        return {**gate.judge_all(parts, self.inspector.thresholds, point)[0], "measured_on": source}

    def set_operating_point(self, who: str, care: float, certainty: float) -> dict:
        point = OperatingPoint(round(care, 2), round(certainty, 2))
        with self._lock:
            old, m = self.chosen, self.measured(point)
            expected = {k: m[k]["share"] for k in ("missed_defects", "false_rejects", "good_to_review")}
            self.store.set_operating_point(who, point.care, point.certainty, asdict(old), expected)
        return asdict(point)

    # --- models

    def models(self) -> list[dict]:
        used = [a["model"] for a in self.store.activations()]
        out = []
        for name in registry.names(*self.roots):
            card = registry.card_of(self.folder(name))
            out.append({
                "name": name, "in_use": name == self.inspector.name, "used_before": name in used or name == registry.active_name(),
                "parent": card.get("parent"), "trained_on": card["trained_on"], "validation": card["validation"],
                "unknown_stand_ins": card["unknown_stand_ins"], "built_with": card["built_with"],
                "training_seconds": sum(e["seconds"] for e in card["training_log"] if "step" in e and "seconds" in e),
            })  # fmt: skip
        return out

    def compare(self, new: str) -> dict:
        return {"base": self.inspector.name, **gate.compare(self.folder(self.inspector.name), self.folder(new), self.chosen)}

    def activate(self, name: str, who: str) -> str:
        """Puts a model in use. One that was never used has to pass the gate; one that was may always come back."""
        folder = self.folder(name)
        with self._lock:
            previous = self.inspector.name
            if name == previous:
                raise NotAllowed(f"{name} is already in use.")
            before = {a["model"] for a in self.store.activations()} | {registry.active_name()}
            comparison = self.compare(name)
            if name not in before and not comparison["allowed"]:
                self.store.note(who, "model refused", model=name, reasons=comparison["reasons"])
                raise NotAllowed("This model may not be used. " + " ".join(comparison["reasons"]))
            fresh = Inspector(folder, threads=self.inspector.threads)  # checks every file against the card
            action = "model brought back" if name in before else "model put in use"
            summary = {k: comparison[k] for k in ("base", "allowed", "reasons")}
            self.store.activate(who, name, previous, summary, action)
            self.inspector, self.monitor = fresh, self._moved_monitor(fresh)
        return action

    def _moved_monitor(self, inspector: Inspector) -> Monitor:
        """A new model must not silence an alarm: the camera is still where it was."""
        m = Monitor(inspector.reference)
        m.active = self.monitor.active
        return m

    # --- training

    def can_train(self) -> str | None:
        """Why no training can start now, or None."""
        n = len(self.store.reviewed())
        if n < MIN_REVIEWED:
            return f"{MIN_REVIEWED} reviewed parts are needed. There are {n}."
        if any(j["state"] == "running" for j in self.store.jobs()):
            return "A model is already being trained."
        if importlib.util.find_spec("torch") is None or importlib.util.find_spec("onnxscript") is None:
            return "PyTorch is not installed. See requirements-train.txt."
        return None

    def start_training(self, who: str) -> str:
        why = self.can_train()
        if why:
            raise NotAllowed(why)
        with self._lock:
            taken = [
                int(m[1])
                for n in registry.names(*self.roots) + [j["model"] for j in self.store.jobs()]
                if (m := re.fullmatch(r"v(\d+)", n))
            ]
            name = f"v{max(taken, default=0) + 1}"
            rows = self.store.reviewed()
            base = self.inspector.name
            job = self.store.start_job(who, name, base, len(rows))
            work = self.data / "training" / name
            shutil.rmtree(work, ignore_errors=True)
            work.mkdir(parents=True)
            for r in rows:
                shutil.copy(self.images / f"{r['image_sha256']}.png", work)
            items = [
                {"image": f"{r['image_sha256']}.png", "good": bool(r["good"]), "kind": r["kind"], "box": r["box"]} for r in rows
            ]
            (work / "reviewed.json").write_text(json.dumps(items))
            command = [
                sys.executable, "-m", "training.retrain", "--base", str(self.folder(base)), "--name", name,
                "--reviewed", str(work), "--settings", self.retrain_settings, "--out", str(self.data / "models"),
            ]  # fmt: skip
            log = open(work / "log.txt", "w")  # noqa: SIM115 - the child keeps it open
            try:
                self._job = subprocess.Popen(
                    command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUNBUFFERED": "1"}
                )
            except OSError as e:
                self.store.end_job(job, "failed", f"Training could not start: {e.strerror}.")
                raise NotAllowed("Training could not start.") from None
            finally:
                log.close()
        threading.Thread(target=self._wait_for, args=(self._job, job, name), daemon=True).start()
        return name

    def _wait_for(self, process, job, name):
        code = process.wait()
        try:
            if code == 0:
                self.store.end_job(job, "done", f"{name} is ready to be compared.")
            else:
                self.store.end_job(
                    job, "failed", f"Training stopped with an error. See training/{name}/log.txt in the data folder."
                )
        except Exception as e:  # the station was closed while the thread waited: nothing is left to write to
            print(f"training of {name} ended with code {code}, not recorded: {e}", file=sys.stderr)

    def training_progress(self, name: str) -> list[dict]:
        """The steps a running or finished job has written so far."""
        if not registry.NAME.fullmatch(name):
            raise registry.ModelError("not a model name")
        path = self.data / "training" / name / "log.txt"
        out = []
        for line in path.read_text(errors="replace").splitlines() if path.is_file() else []:
            if line.startswith("{"):
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue
        return out


__all__ = ["KINDS", "Conflict", "NotAllowed", "Station"]
