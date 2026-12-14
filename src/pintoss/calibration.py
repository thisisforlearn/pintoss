"""Imatrix calibration data: raw text + Harmony-formatted chat.

Honest scope note: imatrix only weights quantization error by activation
energy E[x^2] per channel. It preserves the source model's behaviour on
the calibration distribution; it does NOT teach facts, citations, or
abstention, so it cannot directly reduce hallucination. A matched
raw+Harmony mix matters because raw-only calibration under-exercises
chat/code/math MoE experts (32 experts/layer, top-4 routing) and makes
the quantized model garble Harmony format — which can *look* like
hallucination.

Downloads are optional and happen on Kaggle (never stored in this repo):
WikiText-2 raw (Salesforce/wikitext) is the default raw source. The
synthetic Harmony samples below are authored templates with computed
arithmetic, so they are always available offline.
"""

from __future__ import annotations

from pathlib import Path

from pintoss.progress import ProgressBar

# Small, stable factual tables used only to author calibration *prompts*.
Capitals = {
    "France": "Paris",
    "Japan": "Tokyo",
    "Italy": "Rome",
    "Spain": "Madrid",
    "Germany": "Berlin",
    "Canada": "Ottawa",
    "Australia": "Canberra",
    "Brazil": "Brasilia",
    "Egypt": "Cairo",
    "India": "New Delhi",
}


def harmony_sample(user: str, assistant_final: str, *, reasoning: str = "") -> str:
    """One Harmony-formatted exchange (gpt-oss native format)."""
    parts = ["<|start|>user<|message|>", user, "<|end|>"]
    if reasoning:
        parts += [
            "<|start|>assistant<|channel|>analysis<|message|>",
            reasoning,
            "<|end|>",
        ]
    parts += [
        "<|start|>assistant<|channel|>final<|message|>",
        assistant_final,
        "<|return|>",
    ]
    return "\n".join(parts)


def synthetic_harmony_samples() -> list[str]:
    samples: list[str] = []
    for country, capital in Capitals.items():
        samples.append(
            harmony_sample(
                f"What is the capital of {country}?",
                f"The capital of {country} is {capital}.",
                reasoning="Simple factual recall; answer directly.",
            )
        )
    arith = [(7, 8), (13, 17), (24, 6), (9, 11), (18, 5), (31, 7), (12, 12), (45, 3)]
    for a, b in arith:
        samples.append(harmony_sample(f"What is {a} + {b}?", f"{a} + {b} = {a + b}."))
        samples.append(harmony_sample(f"What is {a} times {b}?", f"{a} x {b} = {a * b}."))
    samples += [
        harmony_sample(
            "Explain photosynthesis in one sentence.",
            "Photosynthesis is how green plants convert sunlight, water, and carbon dioxide into glucose and oxygen.",
        ),
        harmony_sample(
            "Write a Python function that returns the square of a number.",
            "```python\ndef square(x):\n    return x * x\n```",
        ),
        harmony_sample("List exactly three colors.", "Red\nGreen\nBlue"),
        harmony_sample("Translate 'hello' into French.", "Bonjour"),
        harmony_sample(
            "In one sentence, what does a CPU do?",
            "A CPU executes program instructions and performs the calculations a computer needs to run software.",
        ),
        harmony_sample(
            "Give a one-line summary of why the sky appears blue.",
            "Air molecules scatter short blue wavelengths of sunlight more than other colors, so the sky looks blue.",
        ),
        harmony_sample(
            "What is the boiling point of water at sea level in Celsius?",
            "Water boils at 100 degrees Celsius at sea level.",
        ),
        harmony_sample(
            "Name three primary colors.",
            "Red, blue, and yellow are the traditional primary colors.",
        ),
    ]
    return samples


def synthetic_eval_samples() -> list[str]:
    """Held-out Harmony samples for EVAL only (disjoint numbers/topics from
    the imatrix training samples, so the gate never scores its own training
    distribution — gate leakage would flatter every candidate)."""
    samples: list[str] = []
    for a, b in [(6, 14), (21, 9), (33, 4), (15, 15), (27, 8), (52, 6)]:
        samples.append(harmony_sample(f"What is {a} + {b}?", f"{a} + {b} = {a + b}."))
        samples.append(harmony_sample(f"What is {a} times {b}?", f"{a} x {b} = {a * b}."))
    samples += [
        harmony_sample(
            "In one sentence, why does the Moon shine?",
            "The Moon shines by reflecting sunlight from its surface.",
        ),
        harmony_sample(
            "Name a primary color.", "Blue is a primary color in the traditional model."
        ),
        harmony_sample("Translate 'goodbye' into Spanish.", "Adios"),
        harmony_sample("Write a Python expression for the cube of y.", "```python\ny ** 3\n```"),
    ]
    return samples


def build_calibration_files(
    *,
    raw_text: str | None = None,
    out_dir: str | Path = "work/calibration",
    repeat_harmony: int = 4,
) -> dict[Path, int]:
    """Write imatrix TRAIN files and disjoint EVAL files; return char counts.

    Train: calibration_harmony.txt (+ calibration_raw.txt = first 90% of raw)
    Eval (never used for imatrix): calibration_eval_harmony.txt
    (+ calibration_eval_raw.txt = last 10% of raw, when raw is long enough).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[Path, int] = {}

    harmony = "\n\n".join(synthetic_harmony_samples() * repeat_harmony)
    harmony_path = out_dir / "calibration_harmony.txt"
    harmony_path.write_text(harmony, encoding="utf-8")
    written[harmony_path] = len(harmony)

    eval_harmony = "\n\n".join(synthetic_eval_samples() * repeat_harmony)
    eval_harmony_path = out_dir / "calibration_eval_harmony.txt"
    eval_harmony_path.write_text(eval_harmony, encoding="utf-8")
    written[eval_harmony_path] = len(eval_harmony)

    if raw_text:
        if len(raw_text) > 20_000:
            cut = int(len(raw_text) * 0.9)
            # split on a whitespace boundary so neither side starts mid-word
            boundary = raw_text.rfind(" ", 0, cut)
            if boundary > 0:
                cut = boundary
            train_raw, eval_raw = raw_text[:cut], raw_text[cut:]
        else:
            train_raw, eval_raw = raw_text, None
        raw_path = out_dir / "calibration_raw.txt"
        raw_path.write_text(train_raw, encoding="utf-8")
        written[raw_path] = len(train_raw)
        if eval_raw:
            eval_raw_path = out_dir / "calibration_eval_raw.txt"
            eval_raw_path.write_text(eval_raw, encoding="utf-8")
            written[eval_raw_path] = len(eval_raw)
    return written


def load_raw_text_file(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8", errors="replace")


def download_wikitext2_text(*, max_chars: int = 2_000_000) -> str | None:
    """Best-effort WikiText-2 raw download via huggingface_hub.

    Returns None (with the synthetic set still usable) if the hub or the
    dataset is unavailable. Never raises.
    """
    try:
        from huggingface_hub import hf_hub_download  # lazy: optional dep
    except ImportError:
        return None
    try:
        local = hf_hub_download(
            repo_id="Salesforce/wikitext",
            filename="wikitext-2-raw-v1/test-00000-of-00001.parquet",
            repo_type="dataset",
        )
    except Exception:
        return None
    try:
        import pyarrow.parquet as pq  # Kaggle usually has it; optional here

        table = pq.read_table(local, columns=["text"])
        bar = ProgressBar(len(table), "wikitext rows")
        chunks = []
        total = 0
        for i, batch in enumerate(table.column("text").to_pylist()):
            bar.update(i + 1)
            if batch:
                chunks.append(batch)
                total += len(batch)
            if total >= max_chars:
                break
        bar.finish()
        return "".join(chunks)[:max_chars]
    except Exception:
        return None
