# Third-party notices

pintoss owner/author: Vaibhav · https://github.com/thisisforlearn · https://gitlab.com/neko-meow · https://huggingface.co/neko-i-am-a-cat · nekomeowpurr@proton.me (priority), nekosite@proton.me (backup)

## llama.cpp (MIT License)

Conversion/quantization/inference tooling: llama.cpp, Copyright © llama.cpp
contributors, https://github.com/ggml-org/llama.cpp (MIT License).
pintoss shells out to llama.cpp binaries; it does not redistribute llama.cpp
code in this repository. If you redistribute llama.cpp binaries, include its
MIT notice with them.

## Base model — openai/gpt-oss-20b (Apache-2.0)

Copyright © OpenAI. pintoss weights are a quantized derivative; see
`weights/LICENSE-APACHE-2.0` and `weights/NOTICE`. Unofficial community
redistribution; not affiliated with or endorsed by OpenAI.

## Calibration data (downloaded at run time, not redistributed here)

- `Salesforce/wikitext` (wikitext-2-raw-v1): used only as imatrix
  calibration text on Kaggle. See that dataset's license.
- Synthetic Harmony samples are authored in `src/pintoss/calibration.py`
  (GPL-3.0, this project) with programmatically computed arithmetic.
