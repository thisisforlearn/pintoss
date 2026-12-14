# pintoss — releasing to GitHub (canonical) + GitLab (mirror) + HF

Author: Vaibhav · GitHub: https://github.com/thisisforlearn · GitLab: https://gitlab.com/neko-meow · HF: https://huggingface.co/neko-i-am-a-cat

Repos do **not** exist yet (owner decision, 2026-12-14: local-first, then push with the exact URLs below). Nothing in the code hard-codes a different URL — search for `thisisforlearn/pintoss`: README, notebook one-command, model-card template.

## 1. Create + push GitHub (canonical, most updated)

```powershell
cd D:\model-20b   # rename folder to `pintoss` first if you like; git clone creates `pintoss` for Kaggle users anyway
git init -b main
git config user.name "Vaibhav"
git config user.email "nekomeowpurr@proton.me"
git add -A
git commit -m "pintoss: Kaggle one-command GPT-OSS-20B quantization pipeline with <=10% quality gate"
gh repo create thisisforlearn/pintoss --public --source=. --remote=origin --push
```

Verify: https://github.com/thisisforlearn/pintoss — then the Kaggle one-paste works verbatim:

```bash
!git clone https://github.com/thisisforlearn/pintoss.git && cd pintoss && bash kaggle/run.sh
```

## 2. Push GitLab mirror (same commit)

```powershell
glab repo create neko-meow/pintoss --public   # or create at https://gitlab.com/neko-meow/pintoss
git remote add gitlab git@gitlab.com:neko-meow/pintoss.git
git push gitlab main
```

Keep GitHub canonical: push to GitHub first, then mirror the identical commit to GitLab.

## 3. Hugging Face checkpoint repo

The Kaggle script creates `neko-i-am-a-cat/pintoss` automatically with a write-scoped `HF_TOKEN` (Kaggle Secret, fine-grained, that repo only). It verifies the repo is public (owner choice: public from the start). No manual step needed unless you pre-create it — if you do, make it public yourself; `exist_ok=True` never flips visibility.

## 4. Pre-push checks (project rules)

```powershell
$env:PYTHONPATH="src"
python -m ruff check src tests scripts
python -m ruff format --check src tests scripts
python -m pytest -q
python -m pintoss smoke
rg -n "hf_[A-Za-z0-9]{20,}|HF_TOKEN\s*=\s*\S+|[B]EGIN .*PRIVATE KEY|ghp_[A-Za-z0-9]{20,}" . -g "!.git" -g "!docs/RELEASING.md"
git status --short   # work/, *.gguf, tools/, .env* must NOT appear (gitignored)
```

`ty`/`pyright` were not installed on this machine and were not installed into C: (owner rule); install into a project venv if you want them, then run `ty check src` / `pyright src`.

## 5. After the Kaggle run

1. Confirm `final/<model>.gguf` + model-card `README.md` on HF, and per-rung `ckpt/<recipe>/gate.json`.
2. Download the winning GGUF, bench on the laptop:
   `llama-bench -m <model> -ngl 99 -c 4096` vs `-ngl 0 -t 8 -c 4096`.
3. Chat-test it (`scripts\run_local.ps1`), record tokens/s + first impressions in a GitHub issue/release.
4. Tag the exact code commit that produced the shipped weights: `git tag pintoss-quant-v1 && git push origin pintoss-quant-v1 && git push gitlab pintoss-quant-v1`.
