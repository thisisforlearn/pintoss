"""Resumable checkpoint state machine.

Kaggle sessions die. Every long stage therefore records progress in a
JSON manifest that is (a) written atomically on local disk and
(b) uploaded to the HF repo after every stage / hourly. On restart the
manifest is downloaded from HF, verified, and DONE stages/tensors are
skipped. A manifest is never trusted blindly: local files are re-hashed
before a DONE entry is believed (see kaggle_run.resume_verified).

Threading: the main pipeline thread and the hourly-uploader thread share
one manifest. All mutators and save() hold an RLock; save uses a
per-thread tmp name, fsyncs file (and directory where supported), then
os.replace — a crash can never truncate the last good manifest.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

STAGE_PENDING = "PENDING"
STAGE_RUNNING = "RUNNING"
STAGE_DONE = "DONE"
STAGE_FAILED = "FAILED"

# DONE is reachable only from RUNNING. FAILED->RUNNING is a recorded retry.
_LEGAL = {
    STAGE_PENDING: {STAGE_RUNNING},
    STAGE_RUNNING: {STAGE_DONE, STAGE_FAILED},
    STAGE_FAILED: {STAGE_RUNNING},
    STAGE_DONE: set(),
}

MAX_STAGE_ATTEMPTS = 3
_SHA256_RE = re.compile(r"\A[0-9a-f]{64}\Z")


class IllegalTransition(RuntimeError):
    pass


def sha256_file(path: str | Path, chunk: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


@dataclass
class StageRecord:
    status: str = STAGE_PENDING
    detail: str = ""
    updated_at: float = field(default_factory=time.time)
    attempts: int = 0

    def transition(self, new_status: str, detail: str = "") -> None:
        if new_status not in _LEGAL.get(self.status, set()):
            raise IllegalTransition(f"{self.status} -> {new_status} is not legal")
        self.status = new_status
        self.detail = detail
        self.updated_at = time.time()


def _safe_float(value, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


@dataclass
class CheckpointState:
    project: str = "pintoss"
    recipe: str = ""
    stages: dict[str, StageRecord] = field(default_factory=dict)
    tensors: dict[str, dict] = field(default_factory=dict)
    uploads: dict[str, dict] = field(default_factory=dict)
    history: list[dict] = field(default_factory=list)
    corrupt_loaded: bool = False
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False, compare=False)

    @property
    def lock(self) -> threading.RLock:
        return self._lock

    # -- persistence -----------------------------------------------------
    def to_dict(self) -> dict:
        with self._lock:
            return {
                "project": self.project,
                "recipe": self.recipe,
                "corrupt_loaded": bool(self.corrupt_loaded),
                "stages": {
                    k: {
                        "status": v.status,
                        "detail": v.detail,
                        "updated_at": v.updated_at,
                        "attempts": v.attempts,
                    }
                    for k, v in self.stages.items()
                },
                "tensors": {k: dict(v) for k, v in self.tensors.items() if isinstance(v, dict)},
                "uploads": {k: dict(v) for k, v in self.uploads.items() if isinstance(v, dict)},
                "history": list(self.history),
            }

    @classmethod
    def from_dict(cls, data: dict) -> "CheckpointState":
        if not isinstance(data, dict) or data.get("project") != "pintoss":
            raise ValueError("not a pintoss checkpoint manifest")
        st = cls(
            recipe=str(data.get("recipe", "")),
            corrupt_loaded=bool(data.get("corrupt_loaded", False)),
        )
        raw_stages = data.get("stages", {})
        if isinstance(raw_stages, dict):
            for name, rec in raw_stages.items():
                if not isinstance(rec, dict):
                    continue  # skip one bad record, keep the rest
                status = str(rec.get("status", STAGE_PENDING))
                if status not in (STAGE_PENDING, STAGE_RUNNING, STAGE_DONE, STAGE_FAILED):
                    status = STAGE_PENDING
                st.stages[str(name)] = StageRecord(
                    status=status,
                    detail=str(rec.get("detail", "")),
                    updated_at=_safe_float(rec.get("updated_at", 0.0)),
                    attempts=max(0, int(_safe_float(rec.get("attempts", 0)))),
                )
        for attr in ("tensors", "uploads"):
            raw = data.get(attr, {})
            if isinstance(raw, dict):
                clean = {str(k): dict(v) for k, v in raw.items() if isinstance(v, dict)}
                setattr(st, attr, clean)
        hist = data.get("history", [])
        if isinstance(hist, list):
            st.history = [h for h in hist if isinstance(h, dict)]
        return st

    def signature(self) -> str:
        """Canonical hash of SEMANTIC state (ignores volatile timestamps).

        Used to skip redundant state.json uploads: two manifests differing
        only in updated_at/history timestamps have the same signature.
        History event content (recipe/source_sha256 decisions) is retained.
        """
        import copy

        with self._lock:
            data = copy.deepcopy(self.to_dict())
        for rec in data.get("stages", {}).values():
            if isinstance(rec, dict):
                rec.pop("updated_at", None)
        for section in ("tensors", "uploads"):
            for rec in data.get(section, {}).values():
                if isinstance(rec, dict):
                    rec.pop("at", None)
        for event in data.get("history", []):
            if isinstance(event, dict):
                event.pop("at", None)
        payload = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def save(self, path: str | Path) -> None:
        path = Path(path)
        with self._lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f"{path.name}.{threading.get_ident()}.tmp")
            try:
                payload = json.dumps(self.to_dict(), indent=2, sort_keys=True)
                with open(tmp, "w", encoding="utf-8") as fh:
                    fh.write(payload)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp, path)
                # fsync the directory so the rename itself is durable (best effort)
                try:
                    dir_fd = os.open(str(path.parent), os.O_RDONLY)
                    try:
                        os.fsync(dir_fd)
                    finally:
                        os.close(dir_fd)
                except OSError:
                    pass
            finally:
                try:
                    if tmp.exists():
                        tmp.unlink()
                except OSError:
                    pass

    @classmethod
    def load(cls, path: str | Path) -> "CheckpointState":
        path = Path(path)
        if not path.is_file():
            return cls()
        try:
            return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except Exception:
            # Quarantine the bad manifest (never silently discard), flag
            # loudly, and persist the flag so hourly uploads cannot quietly
            # overwrite a good remote manifest with empty progress: callers
            # must inspect corrupt_loaded and decide explicitly.
            ts = time.strftime("%Y%m%d%H%M%S")
            quarantine = path.with_name(f"{path.name}.corrupt.{ts}")
            try:
                quarantine.write_bytes(path.read_bytes())
            except OSError:
                quarantine = path  # still flagged below
            st = cls(corrupt_loaded=True)
            st.history.append(
                {
                    "event": "corrupt_manifest_discarded",
                    "path": str(path),
                    "quarantine": str(quarantine),
                    "at": time.time(),
                }
            )
            return st

    # -- stages ----------------------------------------------------------
    def stage(self, name: str) -> StageRecord:
        with self._lock:
            return self.stages.setdefault(name, StageRecord())

    def start_stage(self, name: str, detail: str = "") -> None:
        with self._lock:
            rec = self.stage(name)
            if rec.status == STAGE_DONE:
                raise IllegalTransition(f"stage {name!r} is DONE; refusing to restart it")
            if rec.status == STAGE_RUNNING:
                # previous session died mid-stage: recorded reset, then start
                rec.status = STAGE_PENDING
                rec.detail = "reset after crash (was RUNNING)"
                rec.updated_at = time.time()
                self.history.append({"event": "stage_reset", "stage": name, "at": time.time()})
            if rec.attempts >= MAX_STAGE_ATTEMPTS and rec.status == STAGE_FAILED:
                raise IllegalTransition(f"stage {name!r} exceeded {MAX_STAGE_ATTEMPTS} attempts")
            rec.transition(STAGE_RUNNING, detail)
            rec.attempts += 1
            self.history.append(
                {"event": "stage_start", "stage": name, "attempt": rec.attempts, "at": time.time()}
            )

    def finish_stage(self, name: str, detail: str = "") -> None:
        with self._lock:
            self.stage(name).transition(STAGE_DONE, detail)
            self.history.append({"event": "stage_done", "stage": name, "at": time.time()})

    def fail_stage(self, name: str, detail: str = "") -> None:
        with self._lock:
            self.stage(name).transition(STAGE_FAILED, detail)
            self.history.append(
                {"event": "stage_failed", "stage": name, "detail": detail, "at": time.time()}
            )

    def reset_stage(self, name: str, detail: str = "") -> None:
        """Recorded reset to PENDING for a non-DONE stage (e.g. subbit skip)."""
        with self._lock:
            rec = self.stage(name)
            if rec.status == STAGE_DONE:
                raise IllegalTransition(f"cannot reset DONE stage {name!r}")
            rec.status = STAGE_PENDING
            rec.detail = detail
            rec.updated_at = time.time()
            self.history.append(
                {"event": "stage_reset", "stage": name, "detail": detail, "at": time.time()}
            )

    def is_done(self, name: str) -> bool:
        with self._lock:
            rec = self.stages.get(name)
            return bool(rec and rec.status == STAGE_DONE)

    def pending_stages(self, wanted: list[str]) -> list[str]:
        return [s for s in wanted if not self.is_done(s)]

    # -- tensors / uploads ----------------------------------------------
    def mark_tensor_done(
        self, name: str, *, sha256: str, n_bytes: int, bpw: float | None = None
    ) -> None:
        if not _SHA256_RE.match(sha256 or ""):
            raise ValueError(f"sha256 must be 64 lowercase hex chars, got {sha256!r}")
        if int(n_bytes) < 0:
            raise ValueError("n_bytes must be >= 0")
        if bpw is not None and (not math.isfinite(float(bpw)) or float(bpw) < 0):
            raise ValueError("bpw must be finite and >= 0")
        with self._lock:
            self.tensors[name] = {
                "status": "done",
                "sha256": sha256,
                "bytes": int(n_bytes),
                "bpw": bpw,
                "at": time.time(),
            }

    def tensor_done(self, name: str) -> bool:
        with self._lock:
            rec = self.tensors.get(name)
            return isinstance(rec, dict) and rec.get("status") == "done"

    def record_upload(
        self, rel_path: str, *, sha256: str, commit: str | None, n_bytes: int
    ) -> None:
        if rel_path == "state.json":
            return  # self-reference: a manifest must not hash itself (never converges)
        if not _SHA256_RE.match(sha256 or ""):
            raise ValueError(f"sha256 must be 64 lowercase hex chars, got {sha256!r}")
        with self._lock:
            self.uploads[rel_path] = {
                "sha256": sha256,
                "commit": commit,
                "bytes": int(n_bytes),
                "at": time.time(),
            }

    def uploaded_sha(self, rel_path: str) -> str | None:
        with self._lock:
            rec = self.uploads.get(rel_path)
            if not isinstance(rec, dict):
                return None
            return rec.get("sha256")
