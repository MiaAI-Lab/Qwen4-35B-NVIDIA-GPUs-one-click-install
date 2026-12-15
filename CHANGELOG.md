# Changelog

Notable changes to this kit. Newest first.

## Unreleased

### Changed
- **Upgraded Stock `Qwen4-35B-A3B` quants to EXL3 v3** from
  [`Mia-AiLab/qwen4-35b`](https://huggingface.co/collections/Mia-AiLab/qwen4-35b)
  (`Qwen4-35B-A3B-EXL3-v3-{12GB,16GB,3.0bpw,3.5bpw,24GB}`), reducing assistant
  KL divergence vs BF16 by 7.0–17.1% (`0.0138` at 4.0 bpw, `0.0175` at 3.5 bpw,
  `0.0227` at 3.0 bpw, `0.0358` at 2.5 bpw, `0.0611` at 2.0 bpw) at the same
  VRAM and disk footprint. Cyber-Frost remains on EXL3 v2.

## v1.5 (2026-12-11)

### Changed
- **Switched Stock and Cyber-Frost quants to EXL3 v2** from
  [`Mia-AiLab/qwen4-35b`](https://huggingface.co/collections/Mia-AiLab/qwen4-35b)
  (`Qwen4-35B-A3B-EXL3-v2-{12GB,16GB,24GB}` and
  `Cyber-Frost-35B-EXL3-v2-{12GB,16GB,24GB}`), reducing total disk footprint
  to `21.7–29.2 GiB` via the `9.84 GiB` quantized Engram table.
- **Bumped ExLlamaV3 to `v1.7.1`** (required for EXL3 v2 quantized Engram
  tables) in `tools/wheels.py`, `tools/setup_core.py`, `tools/dflash2.py`,
  `tools/win_start.py`, `linux/start.sh`, `.env.example`, and `README.md`.
- Added `tiktoken` and `xgrammar` to `EXTRA_PACKAGES` / `_extra_pkgs` for
  `Qwen4Tokenizer` (`tokenization_qwen4.py`).

### Added
- `tools/serve_openai.py` now reports prompt-cache hits in
  `usage.prompt_tokens_details.cached_tokens` for both streaming and
  non-streaming responses (#6). Thanks to Chafik Moalem (@cmoalem).

### Fixed
- `linux/start.sh` now passes `--vision off` to `tools/serve_openai.py` when
  `VISION=off` (or `0`/`false`/`no`/`none`), matching `tools/win_start.py`
  (PR #9). Thanks to @Nipale-ai.
- Patched `tools/serve_openai.py` for the `Qwen4ChatEncoder`
  (`encoding_qwen4.py` / `tokenization_qwen4.py`) shipped in EXL3 v2:
  - `_ensure_hf_tokenizer()` pre-loads `tokenizer.hf_tokenizer` with
    `trust_remote_code=True` when `tokenization_qwen4.py` is present.
  - `thinking_kwargs()` normalizes `enable_thinking` and `reasoning_effort`
    (`"off"`/`"none"`, or `enable_thinking=False` paired with a reasoning
    effort) so `Qwen4ChatEncoder.normalize_thinking_controls()` never rejects
    valid OpenAI requests.

### Upgrading
Delete the old `.venv` folder and start again; the first run reinstalls
ExLlamaV3 `v1.7.1`, `transformers`, `tiktoken`, and `xgrammar`.

## Unreleased

### Fixed
- Console setup (`SETUP=console`) installs the prebuilt engine wheel before
  compiling, like the browser setup; fixes a failed compile on machines whose only
  CUDA toolkit is newer than torch's CUDA line (#3).
- `linux/start.sh` no longer crashes with an arithmetic error under a non-English
  locale: `free` is read by row position under `LC_ALL=C` (#4).
- `CUDA_HOME` is detected (PATH, `/usr/local/cuda`, `/opt/cuda`, versioned
  installs) instead of assumed to be `/usr/local/cuda` (#5).
- Source builds stop early, with the `CC=gcc-13 CXX=g++-13` hint, when the host
  compiler is GCC 14+ and CUDA is 12.x; `SKIP_COMPILER_CHECK=1` disables it (#6).
- A model folder missing `tokenizer.json` is no longer reported complete, so an
  interrupted download is resumed instead of failing at start (#8).
- `max_tokens` is clamped to what the KV cache can admit, so a client's large
  `max_tokens` on a long prompt no longer fails with "Job requires N pages (only M
  available)"; a prompt that cannot fit is a clear error (#11).
- Requests that omit `max_tokens` now default to 32768 instead of 1024, which cut
  off long summaries with `finish_reason=length` (#14).
- A `#` inside a quoted `.env` value is kept by the Windows reader, the profile
  writer and the harness launcher, matching `linux/start.sh`. Thanks to Sasha
  Mitchell (PR #12).

### Added
- Per-request stats: one ` == stats` line per request, live ` .. ` progress lines
  (`PROGRESS_EVERY`), and `last_request` in `/health`. Thanks to Ivan Ribeiro Rocha
  (PR #7).
- `tests/` (stdlib `unittest` and one bash script) for the `.env` readers, the
  token budget, the downloader's completeness check and the Linux pre-flight
  helpers.

### Changed
- **ExLlamaV3 1.6.0 is now the default engine for every `DRAFT` value**
  (`mtp`, `none`, `dflash2`), replacing 1.4.4. All values share one `.venv`.
  - `tools/wheels.py`: the 1.6.0 release table is the default; the 1.4.4 table is
    kept as legacy for `wheels.py --engine-version 1.4.4`. The find-links route
    always pins `exllamav3==<engine>`.
  - `linux/start.sh`, `tools/win_start.py`, `tools/setup_core.py`: pin v1.6.0 and
    check for exactly that version.
  - `transformers` is always installed. 1.6.0's chat template imports it and the
    engine no longer pulls it in; without it every chat request returned HTTP 500.
  - `DRAFT=dflash2` keeps its 32 GB gate and measured settings, but no longer
    builds a separate `.venv-dflash2`.
  - Windows model switch only re-applies the card gate; the quant check and the
    drafter fetch happen once, in `server_command`.
- README benchmark tables are labelled against the previous default (1.4.4 + MTP);
  the depth table shows 1.6.0 + MTP as the current default. dflash2 needs about
  2.4 GiB more VRAM than the default.

### Upgrading
Delete the old `.venv` folder (and `.venv-dflash2` if present) and start again. The
first run reinstalls the engine and `transformers`. Models in `models/` are kept.
Do not set `EXL3_REPO` to work around the version error: it skips the prebuilt wheel
and forces a source compile.

### Not validated
- The 12 / 16 / 24 GB profiles were tuned on 1.4.4 and have not been re-measured on
  1.6.0.
- The Windows launcher has not been run on 1.6.0.
- `transformers` is installed unpinned.

## 2026-10-09

### Added
- Opt-in `DRAFT=dflash2` (ExLlamaV3 1.6.0 + DFlash2 drafter) for 32 GB cards,
  in its own `.venv-dflash2` (PR #15).

## 2026-09-10

### Fixed
- Harness: `DSH_PORT` in `.env` was fatal to the current `dsh`; renamed and spawned
  from `.dsh` (PR #2).
