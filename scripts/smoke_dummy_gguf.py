"""Offline smoke: minimal GGUF-v3 header + BPW + checkpoint/resume + dry upload.

No network, no llama.cpp, no torch. Stdlib + pintoss only.
Run: python scripts/smoke_dummy_gguf.py
"""

import struct
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from pintoss.hf_upload import HfUploader  # noqa: E402
from pintoss.recipes import GPT_OSS_20B_PARAMS, actual_bpw  # noqa: E402
from pintoss.state import CheckpointState, sha256_file  # noqa: E402


def write_dummy_gguf(path: Path) -> None:
    """Minimal GGUF v3: magic, version, tensor_count=0, metadata_count=1, general.name."""
    out = bytearray()
    out += b"GGUF"  # magic little-endian uint32
    out += struct.pack("<I", 3)  # version
    out += struct.pack("<Q", 0)  # tensor_count
    out += struct.pack("<Q", 1)  # metadata_kv_count
    key = b"general.name"
    out += struct.pack("<Q", len(key)) + key
    out += struct.pack("<I", 8)  # GGUF_METADATA_VALUE_TYPE_STRING = 8
    val = b"pintoss-smoke-dummy"
    out += struct.pack("<Q", len(val)) + val
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(out))


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        model = root / "dummy.gguf"
        write_dummy_gguf(model)
        assert model.read_bytes()[:4] == b"GGUF"

        # BPW with a declared (fake) param count: 4 KiB dummy at 1M params
        bpw = actual_bpw(model.stat().st_size, 1_000_000)
        assert bpw < 1.0

        # checkpoint + simulated crash mid-stage + resume
        state = CheckpointState(recipe="smoke")
        state.start_stage("quantize_ladder")
        state.mark_tensor_done(model.name, sha256=sha256_file(model), n_bytes=model.stat().st_size)
        state_path = root / "state.json"
        state.save(state_path)  # "crash" here: stage still RUNNING in manifest

        resumed = CheckpointState.load(state_path)
        resumed.start_stage("quantize_ladder")  # RUNNING -> restartable
        resumed.finish_stage("quantize_ladder")
        resumed.save(state_path)

        uploader = HfUploader("neko-i-am-a-cat/pintoss", dry_run=True)
        results = uploader.upload_checkpoint_files(
            [(model, "ckpt/smoke/dummy.gguf")], resumed, state_path
        )
        assert [r["path"] for r in results] == ["ckpt/smoke/dummy.gguf", "state.json"]
        print(
            f"smoke_dummy_gguf: OK (dummy BPW at 1M params = {bpw:.4f}, real model = {GPT_OSS_20B_PARAMS['total'] / 1e9:.1f}B params)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
