<h1 align="center">Qwen4-35B-A3B on 12-32 GB Nvidia GPUs one-click install for Windows / Linux</h1>

<p align="center">
  <img src="assets/intro-qwen4.png" alt="Qwen4-35B-A3B one-click install" width="900" />
</p>

<p align="center">
  <sub>by <a href="https://x.com/MiaAI_lab">Mia's AI Lab</a></sub>
  <br><br>
  <a href="https://github.com/sponsors/MiaAI-Lab" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin:0 8px;vertical-align:middle;"><img src="https://img.shields.io/badge/Sponsor%20me%20on%20GitHub-181717?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="Sponsor me on GitHub" height="28" style="height:28px;width:auto;vertical-align:middle;border:0;" /></a>
  <a href="https://x.com/MiaAI_lab" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin:0 8px;vertical-align:middle;"><img src="https://img.shields.io/badge/Follow%20me%20on%20X-000000?style=for-the-badge&logo=x&logoColor=white" alt="Follow Mia on X" height="28" style="height:28px;width:auto;vertical-align:middle;border:0;" /></a>
</p>

A serving kit for [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) using
**[Mia-AiLab](https://huggingface.co/collections/Mia-AiLab/qwen4-35b)**'s EXL3 quants, on one consumer
NVIDIA card. It picks a quant that fits the card it finds, installs its own Python
environment (ExLlamaV3 v1.7.0), downloads the weights, serves an **OpenAI-compatible** endpoint, and
opens a chat UI. Windows and Linux, same behaviour.

Every quant in the menu comes from the
[Mia-AiLab Qwen4-35B collection](https://huggingface.co/collections/Mia-AiLab/qwen4-35b)
(from `2.0bpw` at 10.46 GiB VRAM up to `24GB` / `4.0bpw` at 18.51 GiB VRAM; the
same collection also includes `Cyber-Frost-35B-EXL3-*` quants, which can be used as
a drop-in `HF_TARGET_REPO` override in `.env`). Which quant you get is
[decided by your VRAM](#what-the-launcher-picks-for-your-gpu) at setup, and you can
change it any time.

> **Jump to your guide:** [Windows](#windows) · [Linux](#linux)

---

## Before you start (both systems)

| | |
| --- | --- |
| GPU | NVIDIA, 12 GB VRAM or more, compute capability 7.5+ (Turing and newer). 16 GB is the size this kit was built around. |
| Driver | 570 or newer (the default PyTorch build is cu128). |
| Python | **3.11 or newer, 64-bit.** The only thing you install by hand. |
| Node | **22.19+** from [nodejs.org](https://nodejs.org/) (current dsh). Older LTS (20) warns `EBADENGINE` and the chat UI may fail. Without Node, `/v1` still serves; the launcher says what is missing. |
| Disk | 53.2–61.9 GB per quant (includes the 40.96 GB Engram PLE n-gram table streamed from disk by ExLlamaV3), plus several GB for the Python environment and PyTorch. |

**Not needed:** CUDA Toolkit, Visual Studio Build Tools, Git. The engine arrives as a
[prebuilt wheel](#prebuilt-wheels-no-compiler-needed); compiling is the fallback for
platforms no wheel covers.

Everything the kit installs stays inside its own folder — `.venv/`, `models/`,
`logs/`, `apps/`, `.dsh/`. Nothing goes into the system Python and nothing needs
administrator rights.

---

## Windows

Everything is in the `windows\` folder. Run the `.bat` files from Explorer
(double-click) or from a `cmd` window opened in the kit folder.

### 1. Install — `windows\START-HERE.bat`

Double-click it once. It opens a page in your browser and does the whole install
there: it shows what it found on the card, offers the model sizes that fit it, then
installs and downloads with a progress bar and a live log. Nothing is asked in the
console.

When the download finishes it **loads that model** and hands the page over to the
chat, so one double-click takes you from nothing to a working chat window.

```
windows\START-HERE.bat              install, then start what was installed
windows\START-HERE.bat --no-start   install only — for fetching a second size
```

Notes:

* The download is **resumable**. Closing the window, losing the connection or
  rebooting costs you nothing — it picks up from the byte it stopped at. A model
  left half-downloaded is shown as such in the menus, and running
  `windows\START-HERE.bat` again finishes it. Nothing offers to *start* a model
  until every weight file is on disk.
* Prefer the old console questions to the web page? Set `SETUP=console` in `.env`.

### 2. Every day after that — `windows\start.bat`

```
windows\start.bat          start a model that is already here
windows\start.bat setup    go to setup instead (same as START-HERE.bat)
```

It never downloads anything. What it does:

1. **Asks which model**, if more than one size is on disk. Enter takes the one that
   ran last, and it starts on its own after 45 seconds so an unattended machine
   still comes up.
2. **Checks free VRAM** right before the load — it wants the `GPU_MEM_GB` budget
   from `.env` plus a little margin. If that much is not free it lists the programs
   holding VRAM (browsers, games, Discord, other AI tools) and waits: Enter
   re-checks, `c` continues anyway, `q` quits, and it continues on its own after
   120 seconds. **Take this seriously on Windows** — with too little free VRAM the
   driver pages the model into system RAM instead of failing, and it then runs many
   times slower.
3. **Loads the model** and opens the [chat UI](#the-deepseek-harness) at
   `http://127.0.0.1:3080/`.

If nothing is installed yet, or nothing finished downloading, it says so and offers
to run setup for you — double-clicking the wrong one is never a dead end.

Two files rather than one because they answer two different questions:
`windows\start.bat` never downloads, and `windows\START-HERE.bat --no-start` never
loads.

### 3. While it runs

* The console window it opened **is** the server. Closing it stops the model.
* Simplex puts an icon in the notification area — right-click for **Open Simplex**,
  **Restart the model**, **Show the Simplex folder**, **View the log** and
  **Quit Simplex**.
  (`TRAY=no` in `.env` turns it off.)
* Every launch writes a full transcript to `logs\`, so a crash that scrolls past is
  still readable afterwards. It also carries one
  [per-request stats](#per-request-stats) line per reply — prefill/decode tok/s and
  friends.
* The first successful launch adds Start-menu and desktop shortcuts
  (`SHORTCUTS=no` in `.env` to skip that).

### 4. Stopping — `windows\stop.bat`

```
windows\stop.bat                 stop both the model and the chat UI
windows\stop.bat --harness-only  leave the model loaded, close the UI
windows\stop.bat --server-only   leave the UI running, unload the model
```

### 5. Windows troubleshooting

| symptom | what to do |
| --- | --- |
| "Simplex needs Python and cannot find it" | Install 64-bit Python 3.11+ from [python.org](https://www.python.org/downloads/) and tick **Add python.exe to PATH**, then run the file again. |
| Anything else | `windows\simplex.bat doctor` — see [below](#simplex-doctor). |
| The model loads but crawls | Free VRAM (the check above told you what is holding it), or lower `CONTEXT_SIZE` / `GPU_MEM_GB` in `.env`. |
| "Images: off" in the Ready box | The vision tower did not fit next to your context. Lower `CONTEXT_SIZE` and restart, or pick a smaller quant. |
| The window closed and you missed the error | It is in `logs\` — newest file. `windows\simplex.bat logs` prints the tail. |
| You want to start completely over | `reset_new_user.bat` in the kit root deletes the weights, the venv, `.env`, the logs and the shortcuts, and keeps every tracked file. It asks you to type `RESET` first. |

---

## Linux

Everything is in the `linux/` folder. Run the scripts from the **kit root**; they
find their own way regardless of where you call them from.

If the files arrived without their execute bit (a zip, a copy off Windows), run them
as `bash linux/setup.sh` instead of `./linux/setup.sh`, or `chmod +x linux/*.sh linux/simplex` once.

### 1. Install — `./linux/setup.sh`

```bash
./linux/setup.sh
```

It creates `.env` from `.env.example` on the first run, asks the profile questions
**in the terminal** (`tools/profiles.py`) — there is no setup page on Linux — builds
`.venv`, installs PyTorch and the engine, downloads the weights, and stops. It does
not load a model.

The download is resumable: interrupt it and run `./linux/setup.sh` again to carry on.

### 2. Every day after that — `./linux/start.sh`

```bash
./linux/start.sh                 pick a downloaded model and serve it
./linux/start.sh --no-harness    serve /v1 only, no chat UI
./linux/start.sh -b              run in the background, output in logs/
./linux/start.sh --status        is a backgrounded one running?
```

It lists the models that finished downloading and asks which one (Enter is the one
used last; it auto-picks after 45 seconds), then serves:

```
http://localhost:8888/v1     the OpenAI-compatible API
http://127.0.0.1:3080/       the chat UI
```

`-b` is the honest equivalent of the Windows tray: it detaches, writes to
`logs/simplex-*.log`, and tells you where that log is and how to stop it. First-run
setup and the model menu still happen — written to the log instead of the screen.
The log also carries one [per-request stats](#per-request-stats) line per reply —
prefill/decode tok/s and friends.

**On a box with no desktop session** `webbrowser` has nothing to open, so the chat
address is printed for you to copy. Take the whole thing, **token and all** — see
[the note on the token](#the-first-address-is-not-the-plain-one).

There is **no free-VRAM preflight on Linux** (that check is Windows-specific,
because Windows silently spills to system RAM instead of failing). If a load fails
with `Insufficient VRAM in split for model and cache`, lower `CONTEXT_SIZE` or
`GPU_MEM_GB` in `.env`, or close what is holding the card.

No tray icon and no desktop shortcuts either — those are Windows.

### 3. Stopping — `./linux/stop.sh`

```bash
./linux/stop.sh                 stop both
./linux/stop.sh --harness-only  leave the model loaded
./linux/stop.sh --server-only   leave the chat UI running
```

### 4. Linux troubleshooting

| symptom | what to do |
| --- | --- |
| `bash: ./linux/start.sh: Permission denied` | `chmod +x linux/*.sh linux/simplex`, or call it as `bash linux/start.sh`. |
| `$'\r': command not found` | The checkout has CRLF endings. `.gitattributes` prevents this; re-clone, or `sed -i 's/\r$//' linux/*.sh linux/simplex`. |
| Anything else | `./linux/simplex doctor` — see [below](#simplex-doctor). |
| `Insufficient VRAM in split for model and cache` | Lower `CONTEXT_SIZE` or `GPU_MEM_GB` in `.env`, or run `./linux/simplex setup` and pick a smaller quant. |
| It compiled the engine for 20 minutes | No prebuilt wheel matched your CUDA line, torch version or Python. See [Prebuilt wheels](#prebuilt-wheels-no-compiler-needed). |
| aarch64 / GB10 | No prebuilt engine wheel exists on any CUDA line, so it compiles. The script keeps cu130 there and sets `TORCH_CUDA_ARCH_LIST=12.0;12.1` for you. |

---

## One command, both systems

The files above are the double-click doors. Every verb, on either system, is
`simplex` — the same program (`tools/cli.py`), so the two cannot drift apart:

| Linux | Windows |
| --- | --- |
| `./linux/simplex <verb>` | `windows\simplex.bat <verb>` |

```
simplex setup                   install the environment and fetch a model
simplex start                   load a model and serve it
simplex start --no-harness      ...serving /v1 only
simplex start -b                ...in the background, log in logs/
simplex start -p 9000           ...on another port, just this once
simplex stop                    stop both
simplex stop --harness-only     ...and detach the UI, model still loaded
simplex restart                 stop, then start
simplex status                  what is running, which model, which ports
simplex status --json           the same, for scripts
simplex logs -f                 follow the launcher log
simplex models                  what is on disk, and what is half-downloaded
simplex harness start           attach the UI to a server already running
simplex harness stop|status|open|settings
simplex doctor                  check this machine before blaming the model
```

`simplex` with no verb prints the help and then the status. Every verb takes
`--help`. It is not on your `PATH` — run it from the kit folder.

### simplex doctor

The first thing to run when something is wrong. It checks the Python version, the
venv and the engine version inside it, the driver and the card, Node, both ports and
who holds them, the `.env` values that have to be valid, whether the weights are all
there, and the free disk.

### With or without the chat UI

`UI=` in `.env` is the standing answer (`browser`, `server` or `no`);
`--harness` / `--no-harness` overrides it for one run, on `simplex start`,
`linux/start.sh` and `windows\start.bat` alike. The UI is also a verb of its own, so
it can be attached to a model that is already loaded, or taken away without
unloading one.

---

## What the launcher picks for your GPU

Setup (`windows\START-HERE.bat` / `./linux/setup.sh`, or `simplex setup`, or
`PROFILE=ask` in `.env`) runs `tools/profiles.py`. It reads the card's VRAM with
`nvidia-smi`, computes what fits under a budget of *VRAM − max(1.3 GB, 8 %)*, and
offers the sizes that fit. Enter takes the recommendation. If a model is already
downloaded, "keep current" is the default, so an unattended start never triggers a
surprise download.

The choice is written into `.env` (`MODEL_DIR`, `HF_TARGET_REPO`, `HF_REVISION`,
`MODEL_ID`, `CONTEXT_SIZE`, `CACHE_QUANT`, `GPU_MEM_GB`, `VISION`) and everything
downstream follows it.

| VRAM | what it offers (**bold** = pre-selected) |
| --- | --- |
| 12 GB | **2.0 bpw @ 33k**, text-only — the floor, and the whole menu |
| 16 GB | **2.67 bpw (`16GB`) @ 213k** text-only · 2.5 bpw @ 295k text-only · 2.0 bpw @ 410k with images |
| 24 GB | **4.0 bpw (`24GB`) @ 344k with images** · 3.5 bpw @ 573k · 3.0 bpw @ 803k · 2.67 bpw @ 1016k · 2.5/2.0 bpw @ 1M |
| 32 GB+ | **4.0 bpw (`24GB`) @ 1M (max) with images**, and all smaller quants at 1M |

KV cache is **int4** on every profile the planner writes — with Qwen4-35B-A3B's 10
full-attention layers (2 KV heads), int4 KV cache costs only ~8 KB/token. (`.env.example`
also defaults to `CACHE_QUANT=4`.)

Each row's download size and the exact context it plans are printed by the planner
itself, and it will do that for any card without you owning one:

```
Windows:  .venv\Scripts\python.exe tools\profiles.py --list --vram 16 --variant stock
Linux:    .venv/bin/python tools/profiles.py --list --vram 16 --variant cyber
```

### Available quants in this installer

Both the console wizard and the web setup page ask you to choose **Stock**
(`Qwen4-35B-A3B`) or **Cyber Abliterated** (`Cyber-Frost-35B`) first, and then
show the quants from [Mia-AiLab/qwen4-35b](https://huggingface.co/collections/Mia-AiLab/qwen4-35b)
that fit your GPU's VRAM. Every quant includes the built-in MTP head (`DRAFT=mtp`),
BF16 vision tower (`model.visual.*`, ~0.87 GiB when `VISION=auto`; skipped when
`VISION=off` for text-only / 12 GB GPUs), and disk-streamed Engram PLE n-gram
embeddings.

#### Stock — `Qwen/Qwen4-35B-A3B`

| Quant | Hugging Face Repo | GPU Weights (text / +vision) | Disk | Assistant KL vs BF16 |
| --- | --- | ---: | ---: | ---: |
| `4.0 bpw` | [Mia-AiLab/Qwen4-35B-A3B-EXL3-24GB](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-24GB) | 17.64 / 18.51 GiB | 61.9 GB | 0.01561 (*near-lossless*) |
| `3.5 bpw` | [Mia-AiLab/Qwen4-35B-A3B-EXL3-3.5bpw](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-3.5bpw) | 15.77 / 16.64 GiB | 59.9 GB | 0.01987 (*excellent*) |
| `3.0 bpw` | [Mia-AiLab/Qwen4-35B-A3B-EXL3-3.0bpw](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-3.0bpw) | 13.84 / 14.71 GiB | 57.8 GB | 0.02743 (*very good*) |
| `2.67 bpw` | [Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB) | 12.12 / 12.99 GiB | 56.0 GB | 0.03877 (*good (16GB)*) |
| `2.5 bpw` | [Mia-AiLab/Qwen4-35B-A3B-EXL3-2.5bpw](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-2.5bpw) | 11.50 / 12.37 GiB | 55.3 GB | 0.04569 (*good*) |
| `2.0 bpw` | [Mia-AiLab/Qwen4-35B-A3B-EXL3-2.0bpw](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-2.0bpw) | 9.59 / 10.46 GiB | 53.2 GB | 0.07526 (*fair*) |

#### Cyber Abliterated — `Blackfrost-AI/Cyber-Frost-35B`

| Quant | Hugging Face Repo | GPU Weights (text / +vision) | Disk | Assistant KL vs BF16 |
| --- | --- | ---: | ---: | ---: |
| `4.0 bpw` | [Mia-AiLab/Cyber-Frost-35B-EXL3-24GB](https://huggingface.co/Mia-AiLab/Cyber-Frost-35B-EXL3-24GB) | 17.64 / 18.51 GiB | 61.5 GB | 0.01196 (*near-lossless*) |
| `3.5 bpw` | [Mia-AiLab/Cyber-Frost-35B-EXL3-3.5bpw](https://huggingface.co/Mia-AiLab/Cyber-Frost-35B-EXL3-3.5bpw) | 15.77 / 16.64 GiB | 59.4 GB | 0.01577 (*excellent*) |
| `3.0 bpw` | [Mia-AiLab/Cyber-Frost-35B-EXL3-3.0bpw](https://huggingface.co/Mia-AiLab/Cyber-Frost-35B-EXL3-3.0bpw) | 13.84 / 14.71 GiB | 57.4 GB | 0.02063 (*very good*) |
| `2.67 bpw` | [Mia-AiLab/Cyber-Frost-35B-EXL3-16GB](https://huggingface.co/Mia-AiLab/Cyber-Frost-35B-EXL3-16GB) | 12.12 / 12.99 GiB | 56.0 GB | 0.02917 (*good (16GB)*) |
| `2.5 bpw` | [Mia-AiLab/Cyber-Frost-35B-EXL3-2.5bpw](https://huggingface.co/Mia-AiLab/Cyber-Frost-35B-EXL3-2.5bpw) | 11.50 / 12.37 GiB | 55.3 GB | 0.03443 (*good*) |
| `2.0 bpw` | [Mia-AiLab/Cyber-Frost-35B-EXL3-2.0bpw](https://huggingface.co/Mia-AiLab/Cyber-Frost-35B-EXL3-2.0bpw) | 9.59 / 10.46 GiB | 53.2 GB | 0.05549 (*fair*) |

---

## Chat with the model

### The DeepSeek Harness

The kit serves the model. What you talk to is
**[DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness)** (`dsh`, MIT),
started as a second process once the model is loaded and answering, at
**`http://127.0.0.1:3080/`**. `windows\start.bat` and `./linux/start.sh` open it for
you; `http://127.0.0.1:8888/` is a small page saying where everything is, which
forwards there as soon as the harness answers.

None of it is vendored here. It is a Node application, so the launcher runs it with
`npx` and npm caches it after the first run — which is why **Node** is on the
requirements list. No Node, no harness: the launcher says so, and `/v1` keeps
serving every other client. `UI=no` in `.env` skips it entirely.

**It configures itself against whatever loaded.** Before starting the harness,
`tools/dsh.py` asks the running server on `/v1/models` what it actually is — the
model id, the context window, whether the vision tower fit, and which reasoning
levels this chat template accepts *and acts on* — and writes that as a provider
route into `.dsh/settings.yaml`, naming it as the default the picker opens on. So
the model, its context meter, its image support and its effort menu are right on the
first launch with nothing typed into a form. After a fallback (no room for the
vision tower, say) the harness is told what happened rather than what `.env` hoped
for. Switching quants rewrites the same file; the harness re-reads it per request,
so it never needs restarting.

Those keys are yours the moment you edit them. The launcher keeps a copy of what it
last wrote beside the file and stops generating as soon as they differ, so a
hand-tuned route survives every restart. Delete the file to get a fresh one.
Everything else in it is read past and written back untouched. Every field it
accepts is in
[dsh's configuration catalog](https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/config-catalog.md).

#### The first address is not the plain one

dsh authenticates the browser with a token it mints fresh on every launch and prints
once, as `dsh web: http://127.0.0.1:3080/?token=...`. Opening **that** sets a cookie
good for thirty days and redirects to a clean `/`; arriving at the bare address
without it answers *"dsh web authentication required; reopen the URL printed by dsh
web"*. So the launcher reads the address off dsh's own output rather than composing
it from the port, and `http://127.0.0.1:8888/` forwards through `/harness`, which
knows the current one. If you need it by hand, it is in the launcher window and in
`logs/`.

That route only answers a browser on this computer, even with `HOST=0.0.0.0`: the
token is a session on an agent that runs commands here.

| | |
| --- | --- |
| Harness | `http://127.0.0.1:3080/` (`SIMPLEX_HARNESS_PORT` in `.env`; do not use `DSH_PORT` there) |
| Version | `DSH_VERSION` in `.env`, pinned; `latest` follows the newest |
| Its home | `.dsh/` in the kit folder — settings, credentials, profiles, plugins |
| Run it alone | From the **kit root** (not `C:\Windows\System32`): `python tools/dsh.py --open`. PowerShell: `Set-Location -LiteralPath <kit>`; cmd: `cd /d <kit>`. `cd /d` is not valid in PowerShell. |
| Just the settings | `tools/dsh.py --settings-only` |

The harness binds loopback only and **refuses to bind `0.0.0.0` at all**: its agent
runs commands on this PC and there is no login. To reach it from a phone, put a
proxy in front of it rather than opening the port — `tailscale serve --bg 3080`.
Note that the shipped `HOST=0.0.0.0` already exposes `/v1` (the API, not the
harness) to whatever network you are on; set `HOST=127.0.0.1` if that network is not
yours.

Its workspace, approval policy, tools, MCP servers and plugins are all its own — see
[its documentation](https://deepseek-harness.github.io/deepseek-harness/). Pick a
workspace folder in it before the first message.

### Any other OpenAI client

`/v1` is a plain OpenAI endpoint, so nothing about the harness is compulsory. Leave
`windows\start.bat` / `./linux/start.sh` running and point a client at it. There is
**no API key**; many apps still require a dummy value such as `local`.

| | |
| --- | --- |
| Base URL | `http://127.0.0.1:8888/v1` (or host `http://127.0.0.1:8888` if the app appends `/v1` itself) |
| API key | `local` (ignored) |
| Model id | whatever `MODEL_ID` in `.env` says — e.g. `qwen4-35b-a3b-exl3-2.5bpw` for the 2.5 bpw quant. `simplex status` prints it, and so does `GET /v1/models`. |

Chatbox, Open WebUI, Continue, Cursor's custom endpoint, Cherry Studio (below), a
`curl`, an SDK, another machine on your network — all of them work against that base
URL, at the same time as the harness does. Open WebUI is stronger if you want a big
tools/RAG UI and are fine running Docker.

**Tool calling.** Send OpenAI `tools` (function name + JSON schema) on
`POST /v1/chat/completions`. The model emits Qwen XML; the server parses it into
`tool_calls`. Your app must run the function and POST a follow-up with
`role: "tool"` (and the previous assistant `tool_calls`). `tool_choice` of `auto`,
`required`, or a named function is supported.

```bash
curl http://127.0.0.1:8888/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b-exl3-2.5bpw",
    "messages": [{"role": "user", "content": "What is the weather in Tel Aviv?"}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Current weather for a city",
        "parameters": {
          "type": "object",
          "properties": {"city": {"type": "string"}},
          "required": ["city"]
        }
      }
    }]
  }'
```

Plain chat (no tools):

```bash
curl http://127.0.0.1:8888/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b-exl3-2.5bpw","messages":[{"role":"user","content":"Hi"}]}'
```

**Images.** The quants keep Qwen4's BF16 vision tower and the server loads it by
default (`VISION=auto`), so you can send OpenAI `image_url` content parts — `data:`
URLs or http(s) links. Pictures are downscaled to `IMAGE_MAX_PIXELS`
(1 MP ≈ 1024 prompt tokens) before encoding. If the tower does not fit next to your
context under the VRAM cap, the Ready box says `Images: off` and the server keeps
running text-only — lower `CONTEXT_SIZE` and restart, or pick a quant whose profile
says images are on. Video is not supported.

Defaults: temperature 1.0, top-p 0.95, top-k 20, thinking on. One request at a time;
extras queue.

### Per-request stats

The server logs its requests to the console and to `logs/` (Windows: the
launcher window and **View the log**; Linux: the console, or
`logs/simplex-*.log` with `-b` — `simplex logs -f` follows it live). While a
request **runs**, transient ` .. ` progress lines show where it is; when it
**finishes**, one ` == stats` line is the record. A request with a long prompt
followed by a streamed reply looks like this in the log:

```
 .. chatcmpl-1a7babbd9ca6: prefill 2048/9652 tok (1303.7 tok/s)
 .. chatcmpl-1a7babbd9ca6: prefill 4096/9652 tok (1283.6 tok/s)
 .. chatcmpl-1a7babbd9ca6: prefill 8192/9652 tok (1217.1 tok/s)
 .. chatcmpl-1a7babbd9ca6: prefill done, 9651 tok in 8.4 s
 .. chatcmpl-8948a77c3bfb stream: decoding, 61 tok (58.3 tok/s)
 .. chatcmpl-8948a77c3bfb stream: decoding, 106 tok (50.7 tok/s)
 == stats chatcmpl-8948a77c3bfb stream: prompt 59 tok, completion 395 tok, prefill 403.3 tok/s, decode 44.1 tok/s, wall 9.11 s (queue 0.00), draft accepted 208/748 (28%)
```

**While it runs** (` .. ` lines): prefill ingress with a running tok/s, a
closing `prefill done` when the first token arrives, then decode tokens so far
with the running tok/s — and a `queued N s` line first if the request waited
behind another one. At most one line per second per phase
(`PROGRESS_EVERY` in `.env`; `0` turns the live lines off). Phases shorter
than the interval print nothing, so short chats stay quiet, and a cancelled
request just stops — no noise, no cleanup line.

**When it finishes** (` == stats` line):

| field | what it is |
| --- | --- |
| `prefill tok/s` | how fast the prompt was ingested. Counts only tokens the engine actually computed — prompt-cache hits are free and shown as `(N cached)` instead. |
| `decode tok/s` | generation speed, first token to last. |
| `wall` | the whole request, queue wait included. Requests are serialized, so under concurrency only `wall` grows — the two rates above stay honest per-stage numbers. |
| `queue` | time the request spent waiting behind another one, in seconds. |
| `draft accepted` | speculative-drafting hit rate (`DRAFT=none` omits this). |

A `-` where a rate is undefined: a cancelled request, a prompt served whole
out of the cache, or a zero-token completion. The same numbers are also the
`last_request` object on `GET /health`, for scripts and dashboards.

### Cherry Studio (optional, off by default)

The kit used to ship [Cherry Studio](https://github.com/CherryHQ/cherry-studio) as
its chat app. It is still wired up for anyone who wants Cherry's assistants,
knowledge bases and MCP servers — set `CHERRY_AUTOSTART=ask` (or `yes`) in `.env`:

* The launcher downloads the pinned **portable** build (v2.0.10, ~285 MB, once) into
  `apps/cherry-studio/`. Nothing is installed system-wide; Cherry keeps its data in
  `apps/cherry-studio/data/`.
* The first time, Cherry opens and closes once by itself to create that data folder.
  The kit then writes its configuration straight into Cherry's store: provider
  **Simplex (local)** → `http://127.0.0.1:8888/v1`, key `local`, the model id from
  `.env` (tool calling + image input on), set as the default chat model and on the
  default assistant, onboarding skipped. Usage analytics is switched off
  (Cherry → Settings → Privacy to change).
* After the **Ready** box: *"Open Cherry Studio and start chatting now? [Y/n]"*.
  Enter/`y` opens it (the portable build unpacks for ~10–20 s), `n` or no answer
  within 90 s leaves it closed. Keep the server window open while chatting.
* Changing `PORT` in `.env` re-points the provider on the next start. Open Cherry
  later without the prompt: `.venv\Scripts\python.exe tools\cherry.py open` on
  Windows, `.venv/bin/python tools/cherry.py open` on Linux (`status` instead of
  `open` shows what the kit thinks).
* `.env` knobs: `CHERRY_AUTOSTART=ask|yes|no` (`no` also skips the download),
  `CHERRY_VERSION` (pinned; the store layout is checked against v2.0.x),
  `CHERRY_EXE=<path>` to use a Cherry Studio you already installed — the kit then
  only sends Cherry's official import link (`cherrystudio://providers/api-keys`),
  you confirm the popup and add the model id under the new provider.
* **Web search and tools are on by default.** The default assistant gets
  `web_search` + `web_fetch` as function tools (Cherry's stock keyless search
  provider, Exa MCP at `mcp.exa.ai`; change it under Settings → Web Search), runs
  MCP in *auto* mode, and the kit installs Cherry's keyless builtin MCP servers
  `@cherry/fetch` and `@cherry/sequentialthinking`. Tune with
  `CHERRY_WEB_SEARCH=1|0` and `CHERRY_MCP_SERVERS=` (also `@cherry/python`,
  `@cherry/browser`; empty = none) in `.env` — re-applied on the next start when you
  change them. New assistants you create in Cherry start with Cherry's own defaults
  (web search off) unless you copy the default one.
* Cherry Studio is [AGPL-3.0](https://github.com/CherryHQ/cherry-studio/blob/main/LICENSE)
  (see its README for the commercial-use terms); the kit downloads the official
  release binary and does not redistribute it.

---

## Prebuilt wheels: no compiler needed

Compiling the ExLlamaV3 CUDA kernels is the slowest and most fragile part of setup:
it wants the CUDA Toolkit and Visual Studio Build Tools, several GB of downloads that
have nothing to do with chatting to a model. Nobody has to do it, because the engine
publishes wheels itself.

Simplex looks for one in this order:

1. **`wheels/`** in the kit folder — what you copy off a USB stick.
2. **The engine's own release** — `turboderp-org/exllamav3` attaches a wheel per
   (CUDA line × torch version × Python). This is the normal path and needs no
   configuration.
3. **`WHEEL_INDEX`** in `.env` — one or more `pip --find-links` targets (a GitHub
   Releases page, a file share, an internal index).
4. **PyPI**, which has `triton-windows`; the kit does not take the engine from it.
5. **Compiling from source**, for the cases none of the above covers — a CUDA line
   or platform the engine has no build for (aarch64/GB10), or no route to
   github.com.

Step 2 resolves to one exact URL rather than pointing pip at the release page, and
that distinction matters. The CUDA line and torch version live in the wheel's *local
version* (`1.7.0+cu128.torch2.10.0`), which pip does not match against anything:
given `--find-links` it filters on the Python and platform tags only, then takes the
highest version string. A torch 2.10 environment would be handed the torch 2.11
build, and the failure arrives later as an undefined-symbol `ImportError` that reads
like a corrupt install. So the launcher installs torch first, asks the venv what it
actually got, and names the one wheel that fits.

This is also why the default PyTorch index is **cu128**: the engine builds for cu128
and cu132 only, so torch from any other line means no wheel exists and everyone
compiles. cu128 covers Blackwell and needs driver 570+. (`TORCH_INDEX_URL` in `.env`
overrides it. aarch64 keeps cu130, since no engine wheel exists there on any line.)

A wheel is only used when its Python, ABI and platform tags match the interpreter it
is going into, so a `cp313` wheel can never land in a `cp312` environment. Check what
would be picked:

```
Windows:  .venv\Scripts\python.exe tools\wheels.py
Linux:    .venv/bin/python tools/wheels.py
```

That prints the venv's tags, the torch version and CUDA line found, and the wheel it
would install. `wheels/README.md` covers the override cases and the recipe for
building one yourself.

**Engine version.** This kit requires **ExLlamaV3 v1.7.0** (the release that adds
Qwen4 MoE support), for every `DRAFT` value. The launchers install the `v1.7.0`
git tag (or the matching release wheel), and both start paths refuse to run against
any other version.
**Upgrading from an older `.venv`:** delete the old `.venv` folder and start again;
the first run rebuilds it with v1.7.0 and `transformers`. Weights in `models/` are kept.
Engine: [ExLlamaV3](https://github.com/turboderp-org/exllamav3).

---

## Installing on a Windows PC as an app

Unzip (or clone) anywhere, double-click `windows\START-HERE.bat`, then
`windows\start.bat` from then on. There is no system-wide install and no
administrator rights are needed; the first successful launch adds the Start-menu and
desktop shortcuts for you (`SHORTCUTS=no` in `.env` to skip that).

Whether the browser offers an **Install** button for the chat page depends on the
front end you use, not on this kit. Installing only ever works on `localhost` or over
HTTPS (a secure context); over a plain `http://` LAN address browsers refuse to
register a service worker, so there the page stays an ordinary one.

---

## Configuration

`.env` in the kit folder, created from `.env.example` on the first run of either
system. It is read as a `key=value` list, not executed, so values with spaces are
fine. The ones you are most likely to touch:

| key | default | what it does |
| --- | --- | --- |
| `MODEL_DIR` | set by setup | which downloaded model to load |
| `CONTEXT_SIZE` | set by setup | tokens; must be a multiple of 256 |
| `CACHE_QUANT` | set by setup | `4` (int4), `8,4`, `none`, or `k,v` |
| `GPU_MEM_GB` | set by setup | the process's VRAM budget |
| `VISION` | `auto` | `off` to skip the vision tower |
| `PORT` | `8888` | the OpenAI API port |
| `HOST` | `0.0.0.0` | set to `127.0.0.1` to keep `/v1` off your network |
| `UI` | `browser` | `browser`, `server`, or `no` |
| `SIMPLEX_HARNESS_PORT` | `3080` | the chat UI's port. Do **not** set `DSH_PORT` in `.env` — current dsh treats that key in a file as fatal and the harness never binds |
| `DRAFT` | `mtp` | `none` turns off speculative decoding. `mtp` uses the MTP head built into every Qwen4-35B-A3B checkpoint |
| `PROGRESS_EVERY` | `1.0` | seconds between the live ` .. ` progress lines per phase; `0` = live lines off (the per-request ` == stats` line always prints) |
| `SETUP` | `browser` | `console` for terminal questions on Windows |
| `TRAY` | `auto` | Windows notification-area icon; `no` to skip |
| `SHORTCUTS` | `auto` | Windows shortcuts; `no` to skip |
| `HF_TOKEN` | — | only needed for gated repos |

`.venv/`, `models/`, `logs/`, `apps/`, `.dsh/` and `.env` stay on your machine and
are not part of the git tree.

---

## Simplex, the UI this kit used to ship

Up to this version the kit served its own chat and agent UI in the server process.
That UI is now **Simplex**, a standalone project: nothing in it was specific to this
model or this server, and it talks to any OpenAI-compatible endpoint — including this
one, at `http://127.0.0.1:8888/v1`. Its conversations, projects and providers moved
with it, so an existing install picks up where it left off. Run its own launcher
beside this one and set `UI=no` here if you want it back in place of the harness, or
run both.

## License

Apache-2.0 (inherited from the base model). Kit scripts: [MIT](LICENSE).
