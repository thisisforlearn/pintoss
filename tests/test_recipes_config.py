import pytest

from pintoss.config import ConfigError, PintossConfig, load_config
from pintoss.recipes import (
    GPT_OSS_20B_PARAMS,
    QUANT_RAW_BPW,
    actual_bpw,
    expected_bytes,
    get_recipe,
    recipe_table,
)


def test_actual_bpw_math():
    assert actual_bpw(1_000_000_000, 1_000_000_000) == 8.0
    assert actual_bpw(12_109_566_624, GPT_OSS_20B_PARAMS["total"]) == pytest.approx(4.637, abs=0.01)


def test_actual_bpw_rejects_bad_inputs():
    with pytest.raises(ValueError):
        actual_bpw(0, 10)
    with pytest.raises(ValueError):
        actual_bpw(10, 0)
    with pytest.raises(ValueError):
        expected_bytes(-1, 10)


def test_quant_table_sanity():
    assert QUANT_RAW_BPW["IQ1_S"] == pytest.approx(1.5625)
    assert QUANT_RAW_BPW["MXFP4"] == pytest.approx(4.25)
    assert QUANT_RAW_BPW["IQ1_S"] < QUANT_RAW_BPW["IQ2_XS"] < QUANT_RAW_BPW["Q2_K"]


def test_recipe_table_monotonic_and_subbit_sub1():
    rows = recipe_table()
    by_name = {r["name"]: r for r in rows}
    assert by_name["pintoss-iq1-mix"]["est_avg_bpw"] < by_name["pintoss-q2-mix"]["est_avg_bpw"]
    # subbit projected whole-model BPW (rest at Q2_K) must be under the 0.80 target line
    assert by_name["pintoss-subbit-08"]["est_avg_bpw"] < 0.80
    assert get_recipe("pintoss-iq2-mix").track == "gguf"


def test_unknown_recipe_raises():
    with pytest.raises(KeyError):
        get_recipe("nope")


def test_config_defaults_public_hf():
    cfg = PintossConfig()
    assert cfg.hf_repo_id == "neko-i-am-a-cat/pintoss"
    assert cfg.hf_public is True
    assert cfg.max_ppl_ratio == 1.10


def test_config_env_override(tmp_path):
    cfg = load_config(
        env={"PINTOSS_HF_REPO_ID": "someone/other", "PINTOSS_N_THREADS": "8"},
        root=tmp_path,
    )
    assert cfg.hf_repo_id == "someone/other"
    assert cfg.n_threads == 8


def test_config_rejects_bad_values():
    with pytest.raises(ConfigError):
        PintossConfig(source_mode="bogus").validate()
    with pytest.raises(ConfigError):
        PintossConfig(hf_repo_id="noslash").validate()
    with pytest.raises(ConfigError):
        PintossConfig(checkpoint_interval_s=5).validate()


def test_config_type_guards_raise_config_error():
    with pytest.raises(ConfigError):
        PintossConfig(hf_repo_id=123).validate()  # type: ignore[arg-type]
    with pytest.raises(ConfigError):
        PintossConfig(n_threads=True).validate()  # type: ignore[arg-type]
    with pytest.raises(ConfigError):
        PintossConfig(max_hallucinations=2.9).validate()  # type: ignore[arg-type]
    with pytest.raises(ConfigError):
        PintossConfig(n_threads="4").validate()  # type: ignore[arg-type]


def test_config_toml_and_unknown_keys(tmp_path):
    good = tmp_path / "pintoss.toml"
    good.write_text(
        '[pintoss]\nhf_repo_id = "a/b"\nn_threads = 2\nrecipes = ["pintoss-iq2-mix"]\n',
        encoding="utf-8",
    )
    cfg = load_config(good, env={})
    assert cfg.hf_repo_id == "a/b" and cfg.recipes == ("pintoss-iq2-mix",)
    bad = tmp_path / "bad.toml"
    bad.write_text("[pintoss]\nunknown_key = 1\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(bad, env={})
