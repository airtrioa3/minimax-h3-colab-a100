# Running MiniMax H3 on a Colab A100 — no API content filter

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/airtrioa3/minimax-h3-colab-a100/blob/main/H3_Colab_A100.ipynb)

The biggest win of running MiniMax H3 on a Colab A100 isn't speed. It's that there's no API content filter between you and the model.

My own character references kept getting flagged as "public figures" by hosted video APIs. Text-only prompts passed, but the face was wrong — and a video with the wrong face is pointless. Running the weights yourself, the reference image just goes into the workflow. Prompts don't need evasive wording, and steps, sigmas, seed, LoRA stacking and frame count are all yours to set.

This is the setup I measured on 2026-12-31: ComfyUI native H3 nodes on a Colab A100-SXM4-40GB, one quantized weight set (~31GiB), three modes — text-to-video, image-to-video, and reference-to-video.

**Notebook:** `H3_Colab_A100.ipynb` in this repo. Open it in Colab, run Phase A once on a CPU runtime, then Phase B on an A100 runtime.

## Results first

Text-to-video baseline, 544×960, 362 frames (15s at 24fps), 6 steps, seed 42:

- First run including model load: **285.7s**, peak VRAM **29,448MiB**
- Same parameters with the model cached: **~196s**, 27.3s/it

Parameter matrix (same seed, same prompt):

| Run | Change | Total time | Peak VRAM |
|---|---|---:|---:|
| Baseline | 6 steps | 285.7s incl. load | 29,448MiB |
| 5 steps | one step less | 166.0s | 29,448MiB |
| 8 steps | two steps more | 256.9s | 29,448MiB |
| Character Swap 1.0 | LoRA 0.7 → 1.0 | 196.5s | 33,704MiB |
| Fast size | 480×848, 362f | 165.8s | 39,656MiB |
| 10 seconds | 544×960, 243f | 120.9s after retry | 35,752MiB |

Notes: 5 steps is ~15% faster but I didn't judge quality, so stay at 6. The smaller 480×848 frame samples faster yet peak VRAM jumps close to the 40GB ceiling. The 243-frame run OOMed once because VRAM piles up across repeated runs — free memory between batch runs, or restart the runtime.

## The weight set (~31GiB, six files)

| File | Source repo | Size |
|---|---|---:|
| `minimax_h3_hybrid_fl2va_ref2va_b25-49_w4a8_mixed.safetensors` | `binglingzhimeng/minimax_h3_hybrid_fl2va_ref2va_b25-49_w4a8_mixed` | ~12.5GB |
| `qwen3vl_32b_minimax_h3_int4_convrot.safetensors` | `Merserk/MiniMax-H3-INT4-ConvRot` | ~14.9GB |
| `vae/minimax_h3_video_vae_int8_convrot.safetensors` | `Comfy-Org/MiniMax-H3` | ~2.8GB |
| `vae/minimax_h3_audio_vae_fp32.safetensors` | `Comfy-Org/MiniMax-H3` | ~0.6GB |
| `loras/pika_h3_flex_ref2va_v1_bf16.safetensors` | `Comfy-Org/MiniMax-H3` | ~2.0GB |
| `h3_character_swap_v1.5.safetensors` | `akatz-ai/MiniMax-H3-Character-Swap-LoRA` | ~0.16GB |

Why this fits in 40GB: the main model is a W4A8 hybrid quantization, and the Qwen3-VL text encoder is INT4. The INT8 encoder is ~27GB and cannot co-reside with the main model in 40GB — INT4 encoder is not optional.

## Save your compute units: download on CPU, generate on A100

Downloading 31GiB of weights needs no GPU. The notebook is split in two phases:

1. **Phase A — CPU runtime.** Mount Drive, download the six files into a Drive cache folder (`minimax-h3-cache/`). CPU burn rate is a fraction of A100's, so this part costs almost nothing. Check every file size before switching.
2. **Phase B — A100 runtime.** Assert the GPU really is an A100 (Colab can silently fall back to T4), copy the weights from Drive to the session disk (~5.5 min measured), symlink them into ComfyUI, generate.

Two traps: switching runtimes wipes `/content`, so downloads must land in Drive, never only on the session disk. And never load weights straight from the Drive mount — copy to the session disk first, or IO will stall you.

## Setup notes that actually matter

- **ComfyUI native H3 nodes only.** Mie-Tela's `libtela.so` has no sm_80 kernels, so it won't run on A100 at all, however well it works on consumer cards. Measured on ComfyUI 0.50.0, PyTorch 2.14.1+cu130, Python 3.13.
- **Launch with `--highvram`, never `--lowvram`.** Lowvram drops the text encoder to CPU and encoding stalls.
- **One patch:** unload the text encoder after conditioning, before sampling (`unload_model_and_clones(clip.patcher)` in `comfy_extras/nodes_minimax_h3.py`), to hand its VRAM to the sampler. Check your ComfyUI version first — don't patch twice. Mixed-precision quantization is already detected natively (`Detected mixed precision quantization` in the log).
- Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

Baseline workflow: UNETLoader (W4A8) → CLIPLoader (INT4, type `minimax`, device not CPU) → VAELoader ×2 → LoraLoaderModelOnly ×2 (Pika 1.0 / Character Swap 0.7) → MiniMaxH3ImageToVideo (544×960, length 362) → BasicGuider → SamplerCustomAdvanced (euler, ManualSigmas `1.0, 0.973, 0.923, 0.8, 0.571, 0.333, 0.0`) → VAEDecode + VAEDecodeAudio → CreateVideo / SaveVideo at 24fps.

## Three modes, one weight set

The main model is an FL2VA/Ref2VA hybrid, so the same files cover all three:

- **Text-to-video** — MiniMaxH3ImageToVideo with no image connected. This is the measured baseline above.
- **Image-to-video** — same node with a first frame, or reference images locking character and outfit. Example: Jo's fox-qipao cosplay, 15s one take from a face close-up + full-body reference, no guide video. Original cosplay photo by [@JoannaisBlessed](https://x.com/JoannaisBlessed/status/2137015105170862388); result: https://x.com/airtrioa/status/2138908100459667643
- **Reference-to-video** — MiniMaxH3ReferenceToVideo: a reference video drives motion and camera, reference images lock identity, Pika + Character Swap LoRAs on top. Example: Tangtang takes over a kitchen table-wiping clip, 9.4s, outfit copied from the reference. Reference clip by [@fanju_ai](https://x.com/fanju_ai/status/2137400850909966481).

## Honest limits

- A100 allocation on Colab is not guaranteed. Assert before you generate.
- Every session re-copies ~31GiB of weights before the first frame. Batch your runs; don't open a session for one clip.
- You need Drive room for the ~31GiB cache plus outputs.
- No API filter doesn't mean no rules: Colab/Google terms and wherever you publish still apply.

Still worth it. Your own character stops being something a hosted API gets to veto.
