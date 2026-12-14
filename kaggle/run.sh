#!/usr/bin/env bash
# pintoss Kaggle entrypoint. Run from the cloned repo root:
#   bash kaggle/run.sh
# The one-paste notebook cell does: clone (idempotent) + cd + this script.
set -euo pipefail

# Work in ephemeral scratch, NOT /kaggle/working (20 GB capped version output).
# Hourly HF uploads are the persistence layer; /tmp may vanish with the session.
export PINTOSS_WORKDIR="${PINTOSS_WORKDIR:-/tmp/pintoss-work}"
mkdir -p "$PINTOSS_WORKDIR"

# HF_TOKEN: from the Kaggle Secret via command substitution into THIS shell's
# environment only. Never written to disk, never printed, never sourced from
# a token-bearing file.
if [ -z "${HF_TOKEN:-}" ]; then
  HF_TOKEN="$(python3 -c 'from kaggle_secrets import UserSecretsClient; print(UserSecretsClient().get_secret("HF_TOKEN"))' 2>/dev/null || true)"
  export HF_TOKEN
  if [ -z "$HF_TOKEN" ]; then
    echo "HF_TOKEN not available. In Kaggle: Add-ons -> Secrets -> add HF_TOKEN (fine-grained token: write to neko-i-am-a-cat/pintoss only), then rerun." >&2
    exit 1
  fi
fi

python3 -m pip install -q -e ".[kaggle]" || python3 -m pip install -q -e .
python3 -m pintoss kaggle --config pintoss.toml | tee "$PINTOSS_WORKDIR/pintoss.log"
