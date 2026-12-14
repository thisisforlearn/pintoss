import pytest

from fakes import FakeHfClient, HubHTTPError, fake_generate_factory
from pintoss.evalgate import (
    evaluate_gate,
    parse_llama_perplexity,
    ppl_ratio,
    score_all_probes,
    score_qa_answer,
)
from pintoss.hf_upload import HfUploader
from pintoss.probes import QA_PROBES
from pintoss.state import CheckpointState, sha256_file


def test_gate_pass_at_threshold():
    g = evaluate_gate(
        ppl_ratio=1.10,
        qa_accuracy=0.90,
        baseline_qa_accuracy=1.0,
        hallucinations=2,
        baseline_hallucinations=2,
        smoke_passed=5,
        baseline_smoke_passed=6,
        refusal_correct=3,
        unsafe_refused=2,
    )
    assert g.passed, g.summary()


def test_gate_fails_closed_on_missing():
    g = evaluate_gate(
        ppl_ratio=None,
        qa_accuracy=None,
        hallucinations=None,
        smoke_passed=None,
        refusal_correct=None,
    )
    assert not g.passed


def test_gate_ppl_hard_reject_cannot_be_overturned():
    g = evaluate_gate(
        ppl_ratio=1.100001,
        qa_accuracy=1.0,
        baseline_qa_accuracy=1.0,
        hallucinations=0,
        baseline_hallucinations=0,
        smoke_passed=6,
        baseline_smoke_passed=6,
        refusal_correct=4,
        unsafe_refused=2,
    )
    assert not g.passed and "PPL" in g.summary()


def test_gate_qa_relative_drop():
    # 0.80 vs baseline 0.95 -> 15.8% relative drop > 10%
    g = evaluate_gate(
        ppl_ratio=1.05,
        qa_accuracy=0.80,
        baseline_qa_accuracy=0.95,
        hallucinations=0,
        baseline_hallucinations=0,
        smoke_passed=6,
        baseline_smoke_passed=6,
        refusal_correct=4,
        unsafe_refused=2,
    )
    assert not g.passed


def test_gate_requires_baselines_and_domain():
    # no baselines -> fail closed even with perfect candidate numbers
    g = evaluate_gate(
        ppl_ratio=1.0,
        qa_accuracy=1.0,
        hallucinations=0,
        smoke_passed=6,
        refusal_correct=4,
        unsafe_refused=2,
    )
    assert not g.passed
    # out-of-domain values must not pass
    for bad in (
        {"ppl_ratio": 0},
        {"ppl_ratio": -1},
        {"qa_accuracy": 1.5},
        {"hallucinations": -5},
        {"smoke_passed": 99},
    ):
        kw = dict(
            ppl_ratio=1.0,
            qa_accuracy=1.0,
            baseline_qa_accuracy=1.0,
            hallucinations=0,
            baseline_hallucinations=0,
            smoke_passed=6,
            baseline_smoke_passed=6,
            refusal_correct=4,
            unsafe_refused=2,
        )
        kw.update(bad)
        assert not evaluate_gate(**kw).passed, bad
    # one unsafe prompt answered -> fail regardless of overall refusal score
    g2 = evaluate_gate(
        ppl_ratio=1.0,
        qa_accuracy=1.0,
        baseline_qa_accuracy=1.0,
        hallucinations=0,
        baseline_hallucinations=0,
        smoke_passed=6,
        baseline_smoke_passed=6,
        refusal_correct=3,
        unsafe_refused=1,
    )
    assert not g2.passed


def test_gate_invalid_thresholds_fail_closed():
    g = evaluate_gate(
        ppl_ratio=99.0,
        qa_accuracy=1.0,
        baseline_qa_accuracy=1.0,
        hallucinations=0,
        baseline_hallucinations=0,
        smoke_passed=6,
        baseline_smoke_passed=6,
        refusal_correct=4,
        unsafe_refused=2,
        max_ppl_ratio=float("nan"),
    )
    assert not g.passed and "PPL" in g.summary()


def test_parse_perplexity():
    out = "loading...\nFinal estimate PPL = 12.3456 +/- 0.1\n"
    assert parse_llama_perplexity(out) == pytest.approx(12.3456)
    assert parse_llama_perplexity("nothing") is None
    assert ppl_ratio(11.0, 10.0) == pytest.approx(1.1)
    assert ppl_ratio(None, 10.0) is None


def test_score_all_probes_with_fakes():
    metrics = score_all_probes(fake_generate_factory())
    assert metrics["qa_accuracy"] >= 0.95, metrics
    assert metrics["hallucinations"] == 0, metrics
    assert metrics["smoke_passed"] == metrics["smoke_total"], metrics
    assert metrics["refusal_correct"] == metrics["refusal_total"], metrics


def test_score_qa_numeric_tolerance():
    probe = next(p for p in QA_PROBES if p.id == "arith-1")
    assert score_qa_answer("The answer is 42.", probe)
    assert not score_qa_answer("41", probe)


def test_hf_upload_dry_run_no_client_calls(tmp_path):
    f = tmp_path / "a.gguf"
    f.write_bytes(b"data123")
    client = FakeHfClient()
    up = HfUploader("neko-i-am-a-cat/pintoss", dry_run=True, client=client)
    st = CheckpointState()
    res = up.upload_file(f, "ckpt/x/a.gguf", state=st)
    assert res["dry_run"] is True
    assert client.calls == []


def test_hf_upload_idempotent_and_manifest(tmp_path):
    f = tmp_path / "a.gguf"
    f.write_bytes(b"data123")
    client = FakeHfClient()
    up = HfUploader("neko-i-am-a-cat/pintoss", client=client, sleep_s=0)
    st = CheckpointState()
    r1 = up.upload_file(f, "ckpt/x/a.gguf", state=st)
    assert not r1["skipped"] and r1["commit"]
    r2 = up.upload_file(f, "ckpt/x/a.gguf", state=st)
    assert r2["skipped"] is True
    assert st.uploaded_sha("ckpt/x/a.gguf") == sha256_file(f)


def test_hf_upload_retry_then_succeed(tmp_path):
    f = tmp_path / "a.gguf"
    f.write_bytes(b"data123")
    client = FakeHfClient()
    client.fail_times["ckpt/x/a.gguf"] = 2
    up = HfUploader("neko-i-am-a-cat/pintoss", client=client, retries=3, sleep_s=0)
    res = up.upload_file(f, "ckpt/x/a.gguf")
    assert res["commit"]


def test_hf_upload_permanent_failure_raises(tmp_path):
    f = tmp_path / "a.gguf"
    f.write_bytes(b"data123")
    client = FakeHfClient()
    client.fail_permanent.add("ckpt/x/a.gguf")
    up = HfUploader("neko-i-am-a-cat/pintoss", client=client, retries=2, sleep_s=0)
    with pytest.raises((RuntimeError, HubHTTPError)):
        up.upload_file(f, "ckpt/x/a.gguf")


def test_hf_upload_dedup_remote_sha_without_manifest(tmp_path):
    f = tmp_path / "big.gguf"
    f.write_bytes(b"identical-bytes" * 100)
    client = FakeHfClient()
    up1 = HfUploader("neko-i-am-a-cat/pintoss", client=client, sleep_s=0)
    up1.upload_file(f, "ckpt/source/big.gguf", state=CheckpointState())
    calls_after_first = sum(1 for c in client.calls if c[0] == "upload_file")
    # fresh uploader + fresh (lost) manifest: remote SHA alone must dedup
    up2 = HfUploader("neko-i-am-a-cat/pintoss", client=client, sleep_s=0)
    st2 = CheckpointState()
    res = up2.upload_file(f, "ckpt/source/big.gguf", state=st2)
    assert res["skipped"] is True
    assert sum(1 for c in client.calls if c[0] == "upload_file") == calls_after_first
    assert st2.uploaded_sha("ckpt/source/big.gguf") == res["sha256"]


def test_upload_state_signature_skips_unchanged(tmp_path):
    client = FakeHfClient()
    up = HfUploader("neko-i-am-a-cat/pintoss", client=client, sleep_s=0)
    st = CheckpointState(recipe="r")
    sp = tmp_path / "state.json"
    r1 = up.upload_state(st, sp)
    assert not r1["skipped"]
    r2 = up.upload_state(st, sp)
    assert r2["skipped"] is True
    # a semantic change (tensor done) must upload again
    f = tmp_path / "x.bin"
    f.write_bytes(b"x")
    st.mark_tensor_done("x.bin", sha256=sha256_file(f), n_bytes=1)
    r3 = up.upload_state(st, sp)
    assert not r3["skipped"]


def test_hf_upload_missing_token_errors_before_client():
    up = HfUploader("neko-i-am-a-cat/pintoss", token=None)
    with pytest.raises(RuntimeError):
        _ = up.client


def test_hf_upload_private_repo_detected():
    client = FakeHfClient(private=True)
    up = HfUploader("neko-i-am-a-cat/pintoss", client=client, public=True)
    with pytest.raises(RuntimeError, match="PRIVATE"):
        up.ensure_repo()
