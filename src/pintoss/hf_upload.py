"""Hourly, resumable uploads to a (public) Hugging Face repo.

Rules implemented here:

- Token comes from the environment / Kaggle Secrets by the caller and is
  only handed to HfApi; it is never logged or written to disk.
- Files are pushed to immutable paths ``ckpt/<step>/<name>``; the
  ``state.json`` manifest (inside the repo root) is uploaded *after* the
  artifacts it describes. Manifests contain hashes/commits only — no secrets.
- ``state.json`` never records its own hash (self-reference never converges);
  the uploader instead caches the last uploaded state digest in-process.
- Uploads are serialized with the manifest lock, and the local file is
  re-hashed after upload: if it changed mid-upload the recorded SHA is not
  trusted and the upload is reported as failed rather than silently wrong.
- Re-runs are idempotent: a file whose SHA-256 matches the manifest (with a
  commit recorded) AND that still exists remotely is skipped.
- ``dry_run=True`` performs no network calls and returns the plan.
"""

from __future__ import annotations

import random
import threading
import time
from pathlib import Path
from typing import Protocol

from pintoss.state import CheckpointState, sha256_file


class HubClientProtocol(Protocol):
    def create_repo(self, repo_id: str, private: bool, exist_ok: bool): ...
    def upload_file(
        self, path_or_fileobj, path_in_repo: str, repo_id: str, commit_message: str = "..."
    ): ...


_FATAL_STATUS = {400, 401, 403, 404, 422}


def _is_fatal(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None) or getattr(exc, "status", None)
    if isinstance(status, int) and status in _FATAL_STATUS:
        return True
    name = type(exc).__name__
    return any(tok in name for tok in ("Forbidden", "Unauthorized", "NotFound", "BadRequest"))


def make_hf_client(token: str | None):
    """Lazy-import huggingface_hub so unit tests need no network/deps."""
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise ImportError(
            "huggingface_hub is not installed; install with: pip install 'pintoss[kaggle]'"
        ) from exc
    return HfApi(token=token)


def _commit_of(result) -> str | None:
    if result is None:
        return None
    for attr in ("commit_hash", "oid"):
        val = getattr(result, attr, None)
        if val:
            return str(val)
    return str(result)


class HfUploader:
    def __init__(
        self,
        repo_id: str,
        *,
        token: str | None = None,
        public: bool = True,
        dry_run: bool = False,
        client=None,
        retries: int = 3,
        sleep_s: float = 5.0,
    ) -> None:
        if retries < 1:
            raise ValueError("retries must be >= 1")
        self.repo_id = repo_id
        self.public = public
        self.dry_run = dry_run
        self.retries = retries
        self._sleep_s = sleep_s
        self._token = token
        self._client = client
        self._lock = (
            threading.RLock()
        )  # reentrant: upload_file nests it under the state lock (or itself when state=None)
        self._last_state_sha: str | None = None
        self._last_state_sig: str | None = None
        self.plan: list[str] = []

    @property
    def client(self):
        if self._client is None:
            if not self._token and not self.dry_run:
                raise RuntimeError(
                    "HF token required for upload (set HF_TOKEN env or Kaggle Secret 'HF_TOKEN')"
                )
            self._client = make_hf_client(self._token)
        return self._client

    def ensure_repo(self) -> str:
        if self.dry_run:
            self.plan.append(f"create_repo {self.repo_id} private={not self.public}")
            return self.repo_id
        self.client.create_repo(self.repo_id, private=not self.public, exist_ok=True)
        info = getattr(self.client, "repo_info", None)
        if callable(info):
            try:
                repo = info(self.repo_id)
            except Exception as exc:
                # 404 right after create can be eventual-consistency; anything
                # else fails closed instead of silently skipping the check.
                name = type(exc).__name__
                if "NotFound" not in name and getattr(exc, "status_code", None) != 404:
                    raise
                return self.repo_id
            if self.public and getattr(repo, "private", False):
                raise RuntimeError(
                    f"{self.repo_id} exists and is PRIVATE; exist_ok will not flip it. "
                    "Make it public on HF or choose a new repo id."
                )
        return self.repo_id

    def _remote_exists(self, path_in_repo: str) -> bool:
        get_paths = getattr(self.client, "get_paths_info", None)
        if callable(get_paths):
            try:
                result = get_paths(self.repo_id, paths=[path_in_repo])
                return bool(result)
            except Exception:
                return False
        return True  # fake clients in tests: manifest+commit check is the gate

    def _remote_sha(self, path_in_repo: str) -> str | None:
        """LFS sha256 of the remote file at path, or None (missing/non-LFS/unknown)."""
        get_paths = getattr(self.client, "get_paths_info", None)
        if not callable(get_paths):
            return None
        try:
            result = get_paths(self.repo_id, paths=[path_in_repo])
        except Exception:
            return None
        if not result:
            return None
        info = result[0]
        lfs = getattr(info, "lfs", None)
        if isinstance(lfs, dict):
            return lfs.get("sha256")
        if lfs is not None:
            return getattr(lfs, "sha256", None)
        return None

    def _already_uploaded(
        self, state: CheckpointState | None, path_in_repo: str, digest: str
    ) -> bool:
        if path_in_repo == "state.json":
            return self._last_state_sha == digest
        # strongest dedup: identical content already at the remote path
        # (works even with a lost/stale local manifest, and across sessions)
        if self._remote_sha(path_in_repo) == digest:
            return True
        if state is None:
            return False
        if state.uploaded_sha(path_in_repo) != digest:
            return False
        record = state.uploads.get(path_in_repo, {})
        if not isinstance(record, dict) or not record.get("commit"):
            return False
        return self._remote_exists(path_in_repo)

    def upload_file(
        self,
        local_path: str | Path,
        path_in_repo: str,
        state: CheckpointState | None = None,
        *,
        commit_message: str = "",
    ) -> dict:
        local_path = Path(local_path)
        # Serialize hash+upload+record against concurrent manifest saves.
        lock = state.lock if state is not None else self._lock
        with lock:
            with self._lock:
                digest = sha256_file(local_path)
                size = local_path.stat().st_size
                if self._already_uploaded(state, path_in_repo, digest):
                    if (
                        state is not None
                        and path_in_repo != "state.json"
                        and state.uploaded_sha(path_in_repo) != digest
                    ):
                        state.record_upload(path_in_repo, sha256=digest, commit=None, n_bytes=size)
                    return {
                        "path": path_in_repo,
                        "sha256": digest,
                        "commit": None,
                        "skipped": True,
                        "bytes": size,
                        "dry_run": self.dry_run,
                    }
                if self.dry_run:
                    self.plan.append(f"upload {local_path} -> {path_in_repo} ({size} bytes)")
                    return {
                        "path": path_in_repo,
                        "sha256": digest,
                        "commit": None,
                        "skipped": False,
                        "bytes": size,
                        "dry_run": True,
                    }
                return self._upload_locked(
                    local_path, path_in_repo, state, digest, size, commit_message
                )

    def _upload_locked(self, local_path, path_in_repo, state, digest, size, commit_message) -> dict:
        commit = None
        for attempt in range(1, self.retries + 1):
            try:
                result = self.client.upload_file(
                    path_or_fileobj=str(local_path),
                    path_in_repo=path_in_repo,
                    repo_id=self.repo_id,
                    commit_message=commit_message or f"pintoss: {path_in_repo}",
                )
                commit = _commit_of(result)
                break
            except Exception as exc:
                if _is_fatal(exc) or attempt >= self.retries:
                    raise RuntimeError(
                        f"upload failed (fatal={_is_fatal(exc)}): {path_in_repo}: {exc}"
                    ) from exc
                time.sleep(min(60.0, self._sleep_s * (2 ** (attempt - 1))) + random.uniform(0, 1.0))
        # Re-hash: the file must not have changed while uploading.
        if sha256_file(local_path) != digest or local_path.stat().st_size != size:
            raise RuntimeError(
                f"local file changed during upload, refusing to record stale hash: {path_in_repo}"
            )
        if path_in_repo == "state.json":
            self._last_state_sha = digest
        elif state is not None:
            state.record_upload(path_in_repo, sha256=digest, commit=commit, n_bytes=size)
        return {
            "path": path_in_repo,
            "sha256": digest,
            "commit": commit,
            "skipped": False,
            "bytes": size,
            "dry_run": False,
        }

    def seed_state_signature(self, state: CheckpointState) -> None:
        """Seed the dedup signature from a manifest just downloaded from HF,
        so the first hourly upload in a resumed session is also skipped when
        nothing semantically changed."""
        self._last_state_sig = state.signature()

    def upload_state(self, state: CheckpointState, local_state_path: str | Path) -> dict:
        state.save(local_state_path)
        sig = state.signature()
        if sig == self._last_state_sig and self._remote_exists("state.json"):
            return {
                "path": "state.json",
                "sha256": sha256_file(local_state_path),
                "commit": None,
                "skipped": True,
                "bytes": Path(local_state_path).stat().st_size,
                "dry_run": self.dry_run,
            }
        result = self.upload_file(
            local_state_path,
            "state.json",
            state=state,
            commit_message="pintoss: checkpoint manifest",
        )
        self._last_state_sig = sig
        return result

    def upload_checkpoint_files(
        self,
        files: list[tuple[str | Path, str]],
        state: CheckpointState,
        local_state_path: str | Path,
    ) -> list[dict]:
        """Upload artifacts first, then the manifest describing them.

        After each artifact the manifest is flushed (saved + uploaded, best
        effort) so a failure mid-batch never loses earlier progress.
        """
        results = []
        for local, rel in files:
            try:
                results.append(self.upload_file(local, rel, state=state))
            finally:
                try:
                    self.upload_state(state, local_state_path)
                except Exception:
                    if rel == files[-1][1]:
                        raise
        results.append(self.upload_state(state, local_state_path))
        return results


def file_sha256(path: str | Path) -> str:
    """Streaming SHA-256 (never loads a multi-GB file into RAM)."""
    return sha256_file(path)
