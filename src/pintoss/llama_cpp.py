"""Exact llama.cpp command builders for the pintoss pipeline.

Pinned facts this module encodes (llama.cpp >= Aug-2025 gpt-oss support):

- Conversion: ``python convert_hf_to_gguf.py --remote openai/gpt-oss-20b
  --outtype bf16 --outfile gpt-oss-20b-BF16.gguf``. Despite "bf16", experts
  stay packed MXFP4 (``repack_mxfp4``); only attention/embeds become BF16.
- Quantization from MXFP4 requires ``--allow-requantize`` (double
  quantization — quality damage is expected and gated, never hidden).
- The MXFP4 rebuild type is spelled ``MXFP4_MOE`` on current master and
  ``MXFP4`` on older builds; ``quantize`` asserts the requested name is in
  the installed build's advertised list when ``--help`` output is provided.
- Imatrix: separate raw and Harmony passes merged with ``--in-file``;
  ``--parse-special`` only for the Harmony file.

All builders return argv lists (no shell string interpolation of user data).
"""

from __future__ import annotations

from pathlib import Path


def convert_command(
    *,
    model_id: str = "openai/gpt-oss-20b",
    outfile: str | Path = "gpt-oss-20b-BF16.gguf",
    outtype: str = "bf16",
    llama_cpp_dir: str | Path = "llama.cpp",
    python: str = "python",
) -> list[str]:
    script = Path(llama_cpp_dir) / "convert_hf_to_gguf.py"
    return [
        python,
        str(script),
        "--remote",
        model_id,
        "--outtype",
        outtype,
        "--outfile",
        str(outfile),
    ]


def build_commands(
    *,
    source_dir: str | Path = "llama.cpp",
    build_dir: str | Path = "llama.cpp/build",
    jobs: int = 4,
    cuda: bool = True,
    project_include: str | None = None,
    cuda_no_vmm: bool = False,
    cuda_arch: str | None = None,
) -> list[str]:
    # -S is mandatory: without it cmake configures the CWD (the pintoss repo
    # root, which has no CMakeLists.txt), not the llama.cpp clone. No -G
    # Ninja: the default generator is always present; -j goes to the build.
    cmd = ["cmake", "-S", str(source_dir), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release"]
    cmd.append("-DGGML_CUDA=ON" if cuda else "-DGGML_CUDA=OFF")
    if cuda and project_include:
        cmd.append(f"-DCMAKE_PROJECT_TOP_LEVEL_INCLUDES={project_include}")
    if cuda and cuda_no_vmm:
        # upstream switch: skips linking CUDA::cuda_driver entirely (the
        # target FindCUDAToolkit fails to create on Kaggle CUDA 13 images)
        cmd.append("-DGGML_CUDA_NO_VMM=ON")
    if cuda and cuda_arch:
        cmd.append(f"-DCMAKE_CUDA_ARCHITECTURES={cuda_arch}")
    return cmd


def build_target_command(
    build_dir: str | Path = "llama.cpp/build",
    jobs: int = 4,
    targets: tuple[str, ...] = (
        "llama-quantize",
        "llama-imatrix",
        "llama-perplexity",
        "llama-cli",
        "llama-bench",
    ),
) -> list[str]:
    return [
        "cmake",
        "--build",
        str(build_dir),
        "-j",
        str(jobs),
        "--target",
        *targets,
    ]


def tensor_split_for(gpu_count: int) -> str | None:
    """Equal --tensor-split ratios for N>=2 GPUs (llama.cpp multi-GPU), else None."""
    if gpu_count < 2:
        return None
    each = 1.0 / gpu_count
    parts = []
    for _ in range(gpu_count):
        s = f"{each:.4f}".rstrip("0").rstrip(".")
        parts.append(s if s else "0")
    return ",".join(parts)


def imatrix_command(
    *,
    model: str | Path,
    calib_file: str | Path,
    outfile: str | Path,
    binary: str | Path = "llama.cpp/build/bin/llama-imatrix",
    ctx: int = 4096,
    ngl: int = 99,
    parse_special: bool = False,
    chunks: int | None = None,
    save_frequency: int | None = None,
    tensor_split: str | None = None,
) -> list[str]:
    cmd = [
        str(binary),
        "-m",
        str(model),
        "-f",
        str(calib_file),
        "-o",
        str(outfile),
        "--output-format",
        "gguf",
        "-ngl",
        str(ngl),
        "-c",
        str(ctx),
        "--no-ppl",
    ]
    if parse_special:
        cmd.append("--parse-special")
    if tensor_split:
        cmd += ["--tensor-split", tensor_split, "--split-mode", "layer"]
    if chunks is not None:
        cmd += ["--chunks", str(chunks)]
    if save_frequency is not None:
        cmd += ["--save-frequency", str(save_frequency)]
    return cmd


def imatrix_merge_command(
    *,
    outfile: str | Path,
    in_files: list[str | Path],
    binary: str | Path = "llama.cpp/build/bin/llama-imatrix",
) -> list[str]:
    cmd = [str(binary), "-o", str(outfile)]
    for f in in_files:
        cmd += ["--in-file", str(f)]
    return cmd


def quantize_command(
    *,
    infile: str | Path,
    outfile: str | Path,
    quant_type: str,
    binary: str | Path = "llama.cpp/build/bin/llama-quantize",
    imatrix: str | Path | None = None,
    token_embedding_type: str | None = None,
    output_tensor_type: str | None = None,
    threads: int | None = None,
) -> list[str]:
    # ALL options precede the positionals: llama-quantize stops option
    # parsing at the first positional (infile) and then expects
    # [outfile, type, nthread?] — options after infile are parsed as the
    # bare thread count and fail. Threads go last as a bare integer.
    cmd = [str(binary), "--allow-requantize"]
    if imatrix:
        cmd += ["--imatrix", str(imatrix)]
    if token_embedding_type:
        cmd += ["--token-embedding-type", token_embedding_type]
    if output_tensor_type:
        cmd += ["--output-tensor-type", output_tensor_type]
    cmd += [str(infile), str(outfile), quant_type]
    if threads:
        cmd.append(str(threads))
    return cmd


def perplexity_command(
    *,
    model: str | Path,
    calib_file: str | Path,
    binary: str | Path = "llama.cpp/build/bin/llama-perplexity",
    ctx: int = 1024,
    ngl: int = 99,
    chunks: int | None = None,
    threads: int | None = None,
    parse_special: bool = False,
    tensor_split: str | None = None,
) -> list[str]:
    cmd = [
        str(binary),
        "-m",
        str(model),
        "-f",
        str(calib_file),
        "-c",
        str(ctx),
        "-ngl",
        str(ngl),
    ]
    if tensor_split:
        cmd += ["--tensor-split", tensor_split, "--split-mode", "layer"]
    if parse_special:
        cmd.append("--parse-special")
    if chunks is not None:
        cmd += ["--chunks", str(chunks)]
    if threads:
        cmd += ["-t", str(threads)]
    return cmd


def chat_command(
    *,
    model: str | Path,
    prompt: str,
    binary: str | Path = "llama.cpp/build/bin/llama-cli",
    n_predict: int = 256,
    ctx: int = 2048,
    ngl: int = 99,
    threads: int | None = None,
    temp: float = 0.0,
    seed: int = 42,
    reasoning_effort: str = "low",
    tensor_split: str | None = None,
) -> list[str]:
    # Harmony format is mandatory for gpt-oss; llama-cli applies the GGUF
    # chat template in converse mode. Reasoning effort is a system-level
    # knob in Harmony; we pass it as a prefix instruction for smoke tests.
    full_prompt = f"Reasoning: {reasoning_effort}\n\n{prompt}"
    cmd = [
        str(binary),
        "-m",
        str(model),
        "-n",
        str(n_predict),
        "-c",
        str(ctx),
        "-ngl",
        str(ngl),
        "--temp",
        str(temp),
        "--seed",
        str(seed),
        "-p",
        full_prompt,
        "--no-display-prompt",
    ]
    if tensor_split:
        cmd += ["--tensor-split", tensor_split, "--split-mode", "layer"]
    if threads:
        cmd += ["-t", str(threads)]
    return cmd


def bench_command(
    *,
    model: str | Path,
    binary: str | Path = "llama-bench",
    ngl: int = 99,
    ctx: int = 4096,
    threads: int | None = None,
) -> list[str]:
    cmd = [str(binary), "-m", str(model), "-ngl", str(ngl), "-c", str(ctx)]
    if threads:
        cmd += ["-t", str(threads)]
    return cmd
