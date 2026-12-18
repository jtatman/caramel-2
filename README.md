# Caramel-2, a voice model that runs locally on NVIDIA GPUs and Apple Silicon

![Caramel-2](cover.png)

> **Fork notice:** Caramel-2 was created by [Cloudy](https://cloudy.so) ([upstream repo](https://github.com/naklecha/caramel-2)) for Apple Silicon Macs using MLX. This fork adapts the MLX runtime to run natively on **Linux / WSL2 NVIDIA GPUs** via `mlx[cuda]` (tested down to 4 GiB VRAM) while keeping full macOS Apple Silicon compatibility. All model weights, architecture, and original credit belong to [Cloudy](https://cloudy.so) (and OpenBMB for VoxCPM2; see [NOTICE](NOTICE)). See [CHANGES.md](CHANGES.md) for a concise summary of changes from upstream with exact code references.

**Caramel-2 is a 1.1B parameter text-to-speech model that produces remarkably human-sounding audio.** It's free, open source, and runs offline on consumer-grade hardware.

You type a sentence and it says it like a person would. It can laugh, hesitate and stutter the way humans do. There are two English voices, one female and one male, and everything runs offline on an **NVIDIA GPU (Linux / WSL2 via `mlx[cuda]`)** or a **Mac with Apple Silicon (via MLX Metal)**.

It was built entirely on [Cloudy](https://cloudy.so).

- [Listen to original samples](https://cloudy.so/caramel), the post has 16 clips
- [Download the model](https://huggingface.co/naklecha/caramel-2) from Hugging Face
- [Upstream repository](https://github.com/naklecha/caramel-2)
- [Fork changes & upstream notes](CHANGES.md)
- It's free to use, including commercially (Apache 2.0)

## set it up

The easy way is to let your coding agent do it. Copy this prompt into Claude Code, Codex or Cursor. It asks what you want to make first, then sets everything up for either a Linux/WSL2 NVIDIA GPU (`mlx[cuda]`) or an Apple Silicon Mac.

```text
Help me set up Caramel-2 and make something magical with it. Caramel-2 is a free, open source text-to-speech model that sounds like a real person talking. You handle the setup, I'll bring the ideas.

What it can do:
- Two English voices in one model, caramel-2-female and caramel-2-male, so two people can talk to each other.
- Six tones: normal, thinking, happy, excited, serious and shout.
- Pauses. Write <p:200>, <p:500> or <p:900> in the text for a short, medium or long one. They are hints, so the exact length varies.
- Hesitations and stutters. Type them the way people say them, like "um," or "I... I think so".
- Laughs and breaths. They come from the model when the line calls for them. There is no tag for them.
- A different take of the same line with another --seed. By default it makes four takes and keeps the cleanest. --best-of 1 makes one, about twice as fast.
- Streaming from Python, so audio starts playing while the rest is still being made (about 0.2 seconds to first audio on an RTX 3050 4 GB or M3 Pro).
- A web UI where I can type text, pick a voice and a tone, and hear it. Start it with .venv/bin/python web.py (or add --host 0.0.0.0 for LAN access).
- It saves 48 kHz WAV files, and everything runs offline.

1. Look at my computer before you install anything. Caramel-2 runs on Linux/WSL2 with an NVIDIA GPU (4 GB+ VRAM, via mlx[cuda]) or on a Mac with Apple Silicon, and needs about 4 GB of free disk space.

2. Then talk to me, in one short message:
   - Tell me in a few friendly sentences what Caramel-2 can do, and that we can build something magical with it.
   - Give me three or four ideas. If you already know what I'm working on, fit them to that. Some starting points: a bedtime story with my kid's name in it, a phone call between two old friends, a tiny podcast about something I love, a voice for my app or game.
   - Ask me what topic I want to hear first, and whether I have something bigger in mind.
   Wait for my answer. If I have no topic, pick a fun one yourself.

3. Set it up. Check for git, uv and ffmpeg, and install any that are missing. Then run:
   git clone https://github.com/jtatman/caramel-2.git
   cd caramel-2
   uv venv --python 3.12 .venv
   uv pip install --python .venv/bin/python -r requirements.txt
   # Note for Linux NVIDIA GPUs: requirements.txt installs mlx[cuda13]==0.32.5 by default.
   # If the system CUDA toolkit (/usr/local/cuda) or driver is CUDA 12 rather than CUDA 13,
   # install mlx[cuda12]==0.32.5 instead (matching the local CUDA headers so NVRTC mx.compile succeeds).
   .venv/bin/hf download naklecha/caramel-2 config.json tokenizer.json model.safetensors vocoder.safetensors voices.safetensors --local-dir weights
   The model is about 2.4 GB. Read README.md while it downloads.

4. Make the first recording about my topic. Write a short script the way people really talk, with a hesitation, a pause or a change of tone where it fits, and use both voices if it suits the topic. Make each line its own file, one to three sentences long, since long text causes more mistakes. Write numbers out as words. For example:
   .venv/bin/python caramel.py --tone happy -o 01.wav "Wait, hold on... you actually got the apartment?"
   .venv/bin/python caramel.py --voice caramel-2-male -o 02.wav "I did. <p:500> I, um... I still can't believe it."
   Files are saved in generations/. Join the lines with ffmpeg and play the result for me (ffplay/aplay on Linux, afplay on a Mac). If a line sounds off, try another seed.

5. Ask me what I think and what we should make next, then help me build it. For anything with many lines, use CaramelEngine from Python so the model loads only once. Tell me where everything is installed and how to make it say anything I want.

If something fails, fix it and try again, or tell me exactly what is blocking you. Don't ask me to paste passwords, keys or tokens into this chat.
```

### or do it by hand

You need about 4 GB of free disk space, `uv`, and `ffmpeg`, plus either:

- **Linux / WSL2 with an NVIDIA GPU** (Ampere `sm_80`+ recommended, 4 GB+ VRAM, CUDA 12 or CUDA 13 driver/toolkit), or
- **macOS with Apple Silicon**.

```bash
git clone https://github.com/jtatman/caramel-2.git
cd caramel-2
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# download the model, about 2.4 GB
.venv/bin/hf download naklecha/caramel-2 config.json tokenizer.json model.safetensors vocoder.safetensors voices.safetensors --local-dir weights
```

#### CUDA 12 vs CUDA 13 note (Linux / WSL2)

`requirements.txt` automatically installs:
- `mlx[cuda13]==0.32.5` on Linux (`sys_platform == "linux"`), and
- `mlx==0.32.5` (`mlx-metal`) on macOS (`sys_platform == "darwin"`).

Match the `mlx[cuda*]` extra to the CUDA version installed on your system (check `nvidia-smi` and `/usr/local/cuda/version.json`) so `mx.compile`'s NVRTC headers match. If your machine uses **CUDA 12** instead of CUDA 13:

```bash
uv pip install --python .venv/bin/python "mlx[cuda12]==0.32.5"
```

## make it talk

```bash
.venv/bin/python caramel.py "Hey, um... I'm Caramel. This is actually my voice."
```

That prints the active GPU device and saves a WAV file in `generations/`. Here's the male voice, and a tone:

```bash
.venv/bin/python caramel.py --voice caramel-2-male "Wait, hold on... you actually got the apartment?"
.venv/bin/python caramel.py --tone happy "I can't believe you remembered."
```

## what you can change

| | what to write |
| --- | --- |
| voice | `--voice caramel-2-female` (default) or `--voice caramel-2-male` |
| tone | `--tone normal`, `thinking`, `happy`, `excited`, `serious` or `shout` |
| hesitations | just type them, like `um,` or `I... I think so` |
| pauses | `<p:200>`, `<p:500>` or `<p:900>` in the text, for a short, medium or long pause |
| a different take | `--seed 42`, or any other number |
| speed | `--best-of 1` makes one take instead of four |
| file name | `-o hello.wav` |

The pauses are hints, not timers. Upstream measured 145 takes and only 23 landed within 0.1 seconds of the number asked for, so if the length matters, try a few seeds.

By default Caramel-2 makes four takes of every line and keeps the cleanest one.

## how fast it is

### NVIDIA GPU (`mlx[cuda13]==0.32.5`)

Measured on an **NVIDIA GeForce RTX 3050 Laptop GPU (4 GiB VRAM, 40 W, Ampere `sm_86`)** under WSL2, after first-run NVRTC kernel compilation:

| workload | audio | wall time | peak VRAM |
| --- | ---: | ---: | ---: |
| Warm model load | — | `1.4–1.6 s` | `2,282 MiB` |
| Short line (`--best-of 4`) | `4.48 s` | `9.42 s` | `< 2,900 MiB` |
| Medium line (`--best-of 4`) | `5.92 s` | `10.84 s` | `< 2,900 MiB` |
| Long ~30-word line (`--best-of 4`) | `12.00 s` | `22.39 s` | `2,817 MiB` |
| Python streaming (`engine.stream`) | `3.84 s` | **`0.21 s` TTFA**, `2.40 s` total (`1.6×` RT) | `2,717 MiB` |

The very first run after installing `mlx[cuda]` compiles NVRTC kernels once (~55 s extra on the first call); subsequent runs and processes reuse the cache and run at full speed. Bounded chunked vocoder decoding keeps peak VRAM under ~2.85 GiB even on long utterances so 4 GiB GPUs never spill into system RAM.

### Apple Silicon Mac (upstream benchmarks)

Measured by the original authors on a MacBook Pro with an M3 Pro chip (average of six runs after model load; up to 5.3 GB unified memory):

| text | audio | time to make it (default, four takes) | with `--best-of 1` |
| --- | ---: | ---: | ---: |
| 5 words | about 2 s | 4.5 s | 2.8 s |
| 14 words | about 3.5 s | 7.7 s | 3.5 s |
| 32 words | about 9 s | 17.7 s | 9.6 s |

Streaming on Apple Silicon also produces the first sound in about 0.2 seconds at nearly 2× real-time.

## how good it is

Original evaluation reported by Cloudy: each voice read 90 passages (~20,000 words total), transcribed by a speech recognizer and compared to the original text (all first attempts, nothing retried or cherry-picked):

| | female | male | both |
| --- | ---: | ---: | ---: |
| words it got wrong | 3.06% | 4.13% | **3.60%** |
| naturalness (UTMOS, 1 to 5) | 3.70 | 3.78 | **3.74** |
| words per minute | 206 | 205 | 206 |

UTMOS is a model that predicts how natural a recording sounds to people. Higher is better.

Here's the same test split by what it was reading:

| | words tested | words it got wrong | naturalness |
| --- | ---: | ---: | ---: |
| scripted calls | 1,420 | 1.5% | 4.08 |
| essays | 5,756 | 1.6% | 3.32 |
| everyday calls | 2,552 | 1.6% | 3.80 |
| short exchanges | 990 | 2.1% | 3.81 |
| new conversations | 3,726 | 2.2% | 3.86 |
| long replies | 4,944 | 8.5% | 3.33 |
| numbers and letters | 304 | 10.2% | 3.89 |

### what it's bad at

- **Long replies.** They cause 59% of all the mistakes. Short exchanges do much better, so split long text into shorter pieces.
- **Numbers and letters.** It gets about 1 in 10 wrong, so listen back to phone numbers and codes.
- **Other languages.** It only speaks English.

## use it from python

```python
from caramel import CaramelEngine

engine = CaramelEngine()
path, seconds, took = engine.generate(
    "Honestly, you can make me say anything.",
    voice="caramel-2-female",
    style="happy",
)
```

To play audio while it's still being made, use `engine.stream(text, voice)`. It gives you chunks of 48 kHz mono audio.

## use it in your browser

```bash
# Localhost only (default)
.venv/bin/python web.py

# Listen on all interfaces (LAN / remote access)
.venv/bin/python web.py --host 0.0.0.0 --port 7860
```

Open `http://127.0.0.1:7860` (or `http://<your-ip>:7860` when using `--host 0.0.0.0`), type some text, pick a voice and a tone, and press Generate. Same-origin CSRF protection remains active on both localhost and non-loopback binds.

## changes from upstream

See [CHANGES.md](CHANGES.md) for a concise, reference-indexed list of every change made to support `mlx[cuda]`, 4 GiB discrete VRAM GPUs, and `--host` binding in `web.py`.

## license & credits

Apache 2.0. Caramel-2 was created by [Cloudy](https://cloudy.so) ([naklecha/caramel-2](https://github.com/naklecha/caramel-2)), distilled from VoxCPM2 by OpenBMB. You can use it, change it, fine-tune it and sell things made with it. If you share the model or something built from it, keep the [LICENSE](LICENSE) and [NOTICE](NOTICE) files and credit [Cloudy](https://cloudy.so).
