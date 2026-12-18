# Changes from Upstream (`naklecha/caramel-2`)

This document summarizes the minimal changes made to run [Caramel-2](https://github.com/naklecha/caramel-2) (by [Cloudy](https://cloudy.so)) natively on **Linux / WSL2 NVIDIA GPUs using MLX's CUDA backend (`mlx[cuda]`)**—including 4 GiB VRAM GPUs—while keeping macOS Apple Silicon (Metal) support intact.

No model architecture or weight format changes were required. All upstream safetensors (`model.safetensors`, `vocoder.safetensors`, `voices.safetensors`) work unchanged with `mlx==0.32.5`.

---

## Summary of Findings

1. **`mlx[cuda]` runs all Caramel-2 ops natively (no PyTorch rewrite needed):**
   `bf16` matmuls, GQA `mx.fast.scaled_dot_product_attention` (both `mask="causal"` and float masks), depthwise dilated `mx.conv1d` (`groups=C`, `dilation=9`), `mx.conv_transpose1d`, and `mx.compile` all work out of the box on CUDA.
2. **CUDA 12 vs CUDA 13 toolkit matching:**
   `mlx==0.32.5` provides separate extras: `mlx[cuda]` / `mlx[cuda12]` (`mlx-cuda-12`) and `mlx[cuda13]` (`mlx-cuda-13`). On a host whose `/usr/local/cuda` is CUDA 13.x, `mlx-cuda-12`'s NVRTC 12.9 fails to compile `mx.compile` kernels against CUDA 13 headers (`__NV_SILENCE_DEPRECATION_BEGIN` in `cuda_fp8.hpp`). Matching `mlx[cuda13]==0.32.5` resolves this cleanly.
3. **4 GiB VRAM fit & speedups (measured on RTX 3050 Laptop GPU, 4096 MiB, `sm_86`):**
   - **Weight loading peak:** `3,223.8 MiB` → **`2,282.3 MiB`** (`-941.5 MiB`, zero overhead above resting weights).
   - **Vocoder decoding peak (11–12 s utterance):** `4,289.1 MiB` (exceeded 4 GiB VRAM, spilled to shared RAM, took `2.95 s`) → **`2,817.3 MiB`** (`-1.47 GiB`, ran **3× faster** at `1.00 s`, mean abs diff `1.37e-5` / `-97 dB` vs full decode).
   - **Streaming TTFA:** `0.21 s` at `1.6×` real-time (`2,717 MiB` peak).

---

## File-by-File Changes

### 1. `caramel.py`

- **Backend-aware VRAM & cache limits — `_configure_device()` (`caramel.py:591-621`), called from `CaramelEngine.__init__()` (`caramel.py:624-654`):**
  - Replaced the hardcoded macOS unified-memory `mx.set_memory_limit(6 * 1024**3)` with backend detection:
    - **CUDA (`mx.cuda.is_available()`):** selects `mx.gpu`, queries `mx.device_info()["total_memory"]`, sets memory limit to `max(2 GiB, 88% of physical VRAM)` and cache limit to `128 MiB` on `<= 6 GiB` GPUs (or `256 MiB` on larger GPUs).
    - **Metal (`mx.metal.is_available()`):** preserves the original `6 GiB` memory limit and `256 MiB` cache limit.
    - **CPU fallback:** prints an actionable warning to `stderr` pointing to `mlx[cuda13]` / `mlx[cuda]`.
  - Exposes `engine.device_label` (printed on CLI startup in `main()`, `caramel.py:890-917`).

- **Lower-peak checkpoint loading — `CaramelAcousticModel.load_checkpoint()` (`caramel.py:305-343`) & `CaramelVocoder.__init__()` (`caramel.py:361-380`):**
  - Pops consumed tensors from `renamed` while fusing `qkv_proj` and `gate_up_proj`, releases `raw`/`renamed`/`fused` immediately after `load_weights`, and calls `mx.clear_cache()` after evaluating parameters.
  - Same cleanup (`del raw_voices`, `del sd`, `mx.clear_cache()`) for voices and vocoder initialization.
  - Eliminates the ~940 MiB load-time VRAM spike on discrete GPUs.

- **Bounded-VRAM chunked vocoder decoding — `CaramelVocoder.decode()` (`caramel.py:382-428`):**
  - Added `chunk_frames: int = 16` (4 patches = 0.64 s). When `state is None` and `latents.shape[1] > chunk_frames`, delegates to the existing exact causal overlap-add stateful path in chunks of `chunk_frames` and concatenates the output.
  - Keeps vocoder VRAM constant regardless of utterance length (~2.8 GiB total instead of scaling past 4 GiB), while preserving exact output length and `-97 dB` numerical parity with unchunked decoding.
  - Pass `chunk_frames=0` to disable chunking if desired.

### 2. `web.py`

- **Configurable bind host — `main()` (`web.py:507-546`) & `_IPv6ThreadingHTTPServer` (`web.py:503-504`):**
  - Added `--host` CLI option (default `127.0.0.1`; supports `0.0.0.0`, specific LAN/Tailscale IPs, and IPv6).
  - Logs `engine.device_label` and bound URL on startup.

- **Same-origin CSRF protection for non-loopback binds — `Handler._from_local_page()` (`web.py:479-500`):**
  - Preserves strict loopback `Host` (`127.0.0.1:<port>`, `localhost:<port>`, `[::1]:<port>`) checks when bound to loopback.
  - Enforces `Sec-Fetch-Site` (`None`, `"same-origin"`, `"none"`), matching `Origin` (`None`, `http://<Host>`, `https://<Host>`), and `application/json` content type when bound to `0.0.0.0` / `::` or a specific non-loopback IP.

### 3. `requirements.txt`

- **Cross-platform MLX markers (`requirements.txt:1-9`):**
  - `mlx==0.32.5; sys_platform == "darwin"` (resolves `mlx-metal==0.32.5` automatically on macOS)
  - `mlx[cuda13]==0.32.5; sys_platform == "linux"` (with a comment noting `mlx[cuda12]==0.32.5` for CUDA 12 Linux systems)

### 4. `README.md`

- Updated setup instructions, benchmarks, and web UI docs to cover Linux/WSL2 NVIDIA GPUs (`mlx[cuda]`) alongside Apple Silicon Macs, while preserving all upstream evaluations, license terms, and credit to Cloudy (`naklecha/caramel-2`).
