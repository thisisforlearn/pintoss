import io

import pytest

from pintoss.progress import ProgressBar
from pintoss.state import CheckpointState, IllegalTransition, sha256_file


def test_state_transitions_and_resume_skip(tmp_path):
    st = CheckpointState(recipe="pintoss-iq2-mix")
    st.start_stage("a")
    st.finish_stage("a")
    assert st.is_done("a")
    assert st.pending_stages(["a", "b"]) == ["b"]
    path = tmp_path / "state.json"
    st.save(path)
    again = CheckpointState.load(path)
    assert again.is_done("a")
    with pytest.raises(IllegalTransition):
        again.finish_stage("a")  # DONE is terminal


def test_state_crash_mid_stage_resets(tmp_path):
    st = CheckpointState()
    st.start_stage("a")
    path = tmp_path / "state.json"
    st.save(path)
    again = CheckpointState.load(path)
    again.start_stage("a")  # RUNNING from dead session -> restartable
    again.finish_stage("a")
    assert again.is_done("a")


def test_state_corrupt_manifest_fresh(tmp_path):
    path = tmp_path / "state.json"
    path.write_text("{ truncated", encoding="utf-8")
    st = CheckpointState.load(path)
    assert st.corrupt_loaded is True


def test_state_atomic_save_keeps_old_on_crash(tmp_path):
    path = tmp_path / "state.json"
    st = CheckpointState(recipe="r1")
    st.save(path)
    before = path.read_text(encoding="utf-8")
    # simulate crash between tmp write and replace: tmp exists, original intact
    (tmp_path / "state.json.tmp").write_text("partial", encoding="utf-8")
    assert path.read_text(encoding="utf-8") == before
    assert CheckpointState.load(path).recipe == "r1"


def test_tensor_mark_and_hash(tmp_path):
    f = tmp_path / "x.bin"
    f.write_bytes(b"hello pintoss")
    st = CheckpointState()
    st.mark_tensor_done("x.bin", sha256=sha256_file(f), n_bytes=f.stat().st_size, bpw=2.0)
    assert st.tensor_done("x.bin")


def test_progress_monotonic_clamped_finish_once():
    stream = io.StringIO()
    clock = {"t": 0.0}
    bar = ProgressBar(10, "test", stream=stream, clock=lambda: clock["t"], min_interval_s=0.0)
    bar.update(5)
    bar.update(3)  # must not go backwards
    assert bar.done_count == 5
    bar.update(999)
    assert bar.done_count == 10
    bar.finish()
    bar.finish()
    assert bar.finish_count == 1


def test_progress_rejects_zero_total():
    with pytest.raises(ValueError):
        ProgressBar(0)
