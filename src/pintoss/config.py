"""pintoss configuration: TOML file + PINTOSS_* env overrides.

Secrets are never read from config files. HF_TOKEN comes from the
environment or Kaggle Secrets only (see kaggle_run.get_hf_token).
All validation failures raise ConfigError (never bare TypeError/ValueError
from coercion), and floats must be finite.
"""

from __future__ import annotations

import math
import os
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class PintossConfig:
    # Hugging Face destination (public from the start, per project owner).
    hf_repo_id: str = "neko-i-am-a-cat/pintoss"
    hf_public: bool = True
    # Source model on HF.
    source_model: str = "openai/gpt-oss-20b"
    # Direct MXFP4 GGUF source (fast path on Kaggle: no local conversion).
    source_gguf_repo: str = "ggml-org/gpt-oss-20b-GGUF"
    source_gguf_file: str = "gpt-oss-20b-MXFP4.gguf"
    source_mode: str = "gguf"  # "gguf" | "convert"
    # Kaggle / local workdir (relative to project root unless absolute).
    workdir: str = "work"
    # Which ladder rungs to attempt, in order (includes the Q4 safety rung).
    recipes: tuple[str, ...] = (
        "pintoss-subbit-08",
        "pintoss-iq1-mix",
        "pintoss-iq2-mix",
        "pintoss-q2-mix",
        "pintoss-q4-mix",
    )
    run_subbit: bool = True
    # QAT-style activation-weighted PQ refinement (see pintoss.qat).
    run_qat: bool = False
    qat_importance_file: str = ""
    qat_iters: int = 8
    # Export the ~1.2-1.5GB phone .pint from the MXFP4 GGUF source (stage
    # runs before finalize deletes the source; failure is non-fatal).
    export_pint_phone: bool = False
    pint_profile: str = "phone-fast-v2"
    # Optional dir of FLOAT safetensors shards for the subbit track.
    subbit_source_dir: str = ""
    # Quality gate thresholds (actually consumed by kaggle_run -> evalgate).
    max_ppl_ratio: float = 1.10
    max_qa_relative_drop: float = 0.10
    max_hallucinations: int = 2
    # Checkpoint uploads to HF (seconds). Default 30 min.
    checkpoint_interval_s: int = 1800
    # Kaggle GPU sessions: never silently burn GPU quota on a CPU fallback
    # build. If GPUs are present but the CUDA build fails, fail loudly.
    require_gpu: bool = False  # pintoss.toml (Kaggle profile) sets true
    # llama.cpp pin (branch name or full commit SHA; checked out explicitly).
    llama_cpp_repo: str = "https://github.com/ggml-org/llama.cpp"
    llama_cpp_ref: str = "master"
    n_threads: int = 4
    # 0 = auto-detect GPUs (nvidia-smi); >=2 enables llama.cpp --tensor-split
    # layer mode across that many GPUs for imatrix/perplexity/chat.
    gpu_count: int = 0
    imatrix_ctx: int = 2048
    dry_run: bool = False
    extra: dict = field(default_factory=dict)

    def validate(self) -> "PintossConfig":
        from pintoss.recipes import RECIPES

        # type guards first: direct-API misuse must raise ConfigError, never bare TypeError
        if not isinstance(self.hf_repo_id, str):
            raise ConfigError(f"hf_repo_id must be str, got {type(self.hf_repo_id).__name__}")
        if not isinstance(self.source_mode, str):
            raise ConfigError(f"source_mode must be str, got {type(self.source_mode).__name__}")
        if isinstance(self.n_threads, bool) or not isinstance(self.n_threads, int):
            raise ConfigError(f"n_threads must be int, got {self.n_threads!r}")
        if isinstance(self.imatrix_ctx, bool) or not isinstance(self.imatrix_ctx, int):
            raise ConfigError(f"imatrix_ctx must be int, got {self.imatrix_ctx!r}")
        if (
            isinstance(self.gpu_count, bool)
            or not isinstance(self.gpu_count, int)
            or not (0 <= self.gpu_count <= 8)
        ):
            raise ConfigError(f"gpu_count must be int 0..8 (0=auto), got {self.gpu_count!r}")
        if not isinstance(self.run_qat, bool):
            raise ConfigError(f"run_qat must be bool, got {self.run_qat!r}")
        if (
            isinstance(self.qat_iters, bool)
            or not isinstance(self.qat_iters, int)
            or self.qat_iters < 1
        ):
            raise ConfigError(f"qat_iters must be int >= 1, got {self.qat_iters!r}")
        if not isinstance(self.qat_importance_file, str):
            raise ConfigError("qat_importance_file must be str")
        if not isinstance(self.export_pint_phone, bool):
            raise ConfigError(f"export_pint_phone must be bool, got {self.export_pint_phone!r}")
        if not isinstance(self.require_gpu, bool):
            raise ConfigError(f"require_gpu must be bool, got {self.require_gpu!r}")
        if self.pint_profile not in ("phone-fast-v2", "phone-fast", "phone"):
            raise ConfigError(
                f"pint_profile must be phone-fast-v2|phone-fast|phone, got {self.pint_profile!r}"
            )
        if isinstance(self.checkpoint_interval_s, bool) or not isinstance(
            self.checkpoint_interval_s, int
        ):
            raise ConfigError(
                f"checkpoint_interval_s must be int, got {self.checkpoint_interval_s!r}"
            )
        if isinstance(self.max_hallucinations, bool) or not isinstance(
            self.max_hallucinations, int
        ):
            raise ConfigError(f"max_hallucinations must be int, got {self.max_hallucinations!r}")
        if not isinstance(self.recipes, (tuple, list)) or not all(
            isinstance(r, str) for r in self.recipes
        ):
            raise ConfigError("recipes must be a tuple/list of str")
        for _f in ("max_ppl_ratio", "max_qa_relative_drop"):
            _v = getattr(self, _f)
            if isinstance(_v, bool) or not isinstance(_v, (int, float)):
                raise ConfigError(f"{_f} must be a number, got {_v!r}")
        if self.source_mode not in ("gguf", "convert"):
            raise ConfigError(f"source_mode must be 'gguf' or 'convert', got {self.source_mode!r}")
        if (
            "/" not in self.hf_repo_id
            or self.hf_repo_id.startswith("/")
            or self.hf_repo_id.endswith("/")
        ):
            raise ConfigError(f"hf_repo_id must be 'owner/name', got {self.hf_repo_id!r}")
        if not self.recipes:
            raise ConfigError("recipes must not be empty")
        for name in self.recipes:
            if name not in RECIPES:
                raise ConfigError(f"unknown recipe {name!r}; known: {sorted(RECIPES)}")
        for fname in ("max_ppl_ratio", "max_qa_relative_drop"):
            val = getattr(self, fname)
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(float(val))
            ):
                raise ConfigError(f"{fname} must be a finite number, got {val!r}")
        if not (1.0 <= float(self.max_ppl_ratio) <= 10.0):
            raise ConfigError("max_ppl_ratio must be in [1.0, 10.0]")
        if not (0.0 <= float(self.max_qa_relative_drop) <= 1.0):
            raise ConfigError("max_qa_relative_drop must be in [0, 1]")
        if (
            isinstance(self.max_hallucinations, bool)
            or int(self.max_hallucinations) < 0
            or int(self.max_hallucinations) > 100
        ):
            raise ConfigError("max_hallucinations must be an int in [0, 100]")
        if self.checkpoint_interval_s < 60:
            raise ConfigError("checkpoint_interval_s must be >= 60")
        if self.n_threads < 1:
            raise ConfigError("n_threads must be >= 1")
        if self.imatrix_ctx < 128:
            raise ConfigError("imatrix_ctx must be >= 128")
        if not isinstance(self.extra, dict):
            raise ConfigError("extra must be a TOML table")
        return self

    def with_overrides(self, **kw) -> "PintossConfig":
        return replace(self, **kw).validate()


_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def _coerce(key: str, value, current):
    try:
        if isinstance(current, bool):
            if isinstance(value, bool):
                return value
            if isinstance(value, str):
                v = value.strip().lower()
                if v in _TRUE:
                    return True
                if v in _FALSE:
                    return False
                raise ConfigError(f"{key}: invalid boolean {value!r} (use true/false)")
            raise ConfigError(f"{key}: expected boolean, got {type(value).__name__}")
        if isinstance(current, int):
            if isinstance(value, bool):
                raise ConfigError(f"{key}: expected int, got bool")
            if isinstance(value, float):
                if not math.isfinite(value) or value != int(value):
                    raise ConfigError(f"{key}: expected integral value, got {value!r}")
                return int(value)
            return int(value)
        if isinstance(current, float):
            if isinstance(value, bool):
                raise ConfigError(f"{key}: expected float, got bool")
            out = float(value)
            if not math.isfinite(out):
                raise ConfigError(f"{key}: must be finite, got {value!r}")
            return out
        if isinstance(current, tuple):
            if isinstance(value, str):
                return tuple(v.strip() for v in value.split(",") if v.strip())
            if isinstance(value, (list, tuple)):
                return tuple(str(v) for v in value)
            raise ConfigError(f"{key}: expected list or comma-separated string")
        if isinstance(current, dict):
            raise ConfigError(f"{key}: use a TOML table, not a scalar env value")
        return str(value)
    except ConfigError:
        raise
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{key}: cannot coerce {value!r}: {exc}") from exc


def load_config(
    path: str | Path | None = None, *, env: dict | None = None, root: Path | None = None
) -> PintossConfig:
    """Load TOML (default: ./pintoss.toml if present) then PINTOSS_* env.

    An explicitly given path MUST exist. ``extra`` is preserved from TOML
    and is excluded from env coercion.
    """
    env = os.environ if env is None else env
    data: dict = {}
    if path:
        cand = Path(path)
        if not cand.is_file():
            raise ConfigError(f"explicit config path does not exist: {cand}")
        chosen = cand
    else:
        candidates = []
        if root:
            candidates.append(root / "pintoss.toml")
        candidates.append(Path.cwd() / "pintoss.toml")
        chosen = next((c for c in candidates if c.is_file()), None)

    if chosen is not None:
        try:
            with open(chosen, "rb") as fh:
                data = tomllib.load(fh)
        except (tomllib.TOMLDecodeError, OSError) as exc:
            raise ConfigError(f"cannot parse {chosen}: {exc}") from exc
        if "pintoss" in data and isinstance(data["pintoss"], dict):
            data = data["pintoss"]

    known = set(PintossConfig.__dataclass_fields__)  # noqa: SLF001 - intentional
    unknown = set(data) - known
    if unknown:
        raise ConfigError(f"unknown config keys: {sorted(unknown)}")

    cfg = PintossConfig()
    values: dict = {}
    for key, value in data.items():
        values[key] = value if key == "extra" else _coerce(key, value, getattr(cfg, key))
    cfg = PintossConfig(**{**cfg.__dict__, **values})

    for key in PintossConfig.__dataclass_fields__:  # noqa: SLF001
        if key == "extra":
            continue
        env_key = f"PINTOSS_{key.upper()}"
        if env_key in env:
            values[key] = _coerce(key, env[env_key], getattr(cfg, key))
    if values:
        cfg = PintossConfig(**{**cfg.__dict__, **values})
    return cfg.validate()
