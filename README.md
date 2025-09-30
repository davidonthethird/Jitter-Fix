# JitterFix: Black-Bar Detection & Inpainting Toolkit

JitterFix spots the horizontal black bands that plague film scans and VHS captures, patches them with LaMa or OpenCV, and optionally blends neighbouring frames so repaired footage holds up in motion. It also ships with frame enhancement utilities powered by Real-ESRGAN/GFPGAN or a CPU-only OpenCV pipeline, plus an export helper that rebuilds a final video while keeping the original audio.

If you work with archival or niche formats, this CLI gives you a reproducible way to clean frames, inspect masks, and iterate on thresholds without touching a heavy GUI application.

## Table of Contents
- [Highlights](#highlights)
- [Project Layout](#project-layout)
- [Requirements](#requirements)
- [Setup](#setup)
- [Quick Start](#quick-start)
- [Sample Results](#sample-results)
- [Example Workflows](#example-workflows)
- [Video Export](#video-export)
- [CLI Cheat Sheet](#cli-cheat-sheet)
- [Tips & Troubleshooting](#tips--troubleshooting)
- [Roadmap Ideas](#roadmap-ideas)

## Highlights
- **Adaptive detection** – Scores each frame row-by-row, keeps only wide horizontal candidates, and rejects tall vertical mattes automatically.
- **Model or pure-CPU inpainting** – Choose LaMa (TorchScript, GPU-friendly) or OpenCV Telea for quick patches without downloads.
- **Temporal context fill** – Reuses neighbouring frames when possible, aligning them with ECC so LaMa only runs when truly required.
- **Global dark cleanup** – Optional second pass that targets residual compression blotches while preserving non-problem areas.
- **End-to-end pipeline** – Extract, inpaint, optionally enhance, then export back to MP4 with the original soundtrack.
- **Cache-aware downloads** – Models live under `%USERPROFILE%\.cache\jitterfix\models` and are reused across runs.

## Project Layout
```
inpaint_blackbars.py   # Main CLI for detection + inpainting + export
fast_enhance_frames.py # Lightweight OpenCV enhancer (denoise/CLAHE/sharpen)
enhance_frames.py      # Real-ESRGAN x2 + optional GFPGAN face restore
frames_raw/            # Example working directory containing extracted frames
frames_inpainted/      # Output from inpainting pipeline
frames_enhanced/       # Output from Real-ESRGAN/GFPGAN run
frames_enhanced_fast/  # Output from the fast CPU enhancer
rawvideo.mp4           # Reference video used for export/audio muxing
restored.mp4           # Example final render with repaired frames + audio
AI_README.md           # Session log for parameter tweaks and observations
requirements.txt       # Locked dependencies (CUDA-enabled PyTorch by default)
```

## Requirements
- **Python:** 3.10 or 3.11 recommended.
- **GPU:** Optional, but LaMa/Real-ESRGAN/GFPGAN benefit greatly from CUDA (requirements pin cu124 wheels). CPU-only works with `--method opencv` or `--device cpu`.
- **ffmpeg:** Needed for the export step if you want to mux audio back in.
- **Disk:** Ensure enough space for extracted frames (lossless pipelines can be large) and cached models (~500 MB total for LaMa + ESRGAN).

> Using Python 3.12? Torch wheels are still catching up—use 3.10/3.11 unless you customize `requirements.txt`.

## Setup
```powershell
# Clone the repository
cd path\to\projects
git clone https://github.com/<your-handle>/JitterFix.git
cd JitterFix

# Create an isolated environment
python -m venv .venv
.\.venv\Scripts\activate

# Install pinned dependencies (CUDA 12.4 wheels by default)
pip install -r requirements.txt
```

The first LaMa or Real-ESRGAN run downloads checkpoints to `%USERPROFILE%\.cache\jitterfix\models`. Delete files there if you want a clean re-download.

## Quick Start
1. Extract the raw video into individual frames (PNG/JPEG). Any method works; for ffmpeg:
   ```powershell
   ffmpeg -i rawvideo.mp4 -qscale:v 1 .\frames_raw\frame_%05d.png
   ```
2. Inpaint horizontal bars with LaMa (GPU if available):
   ```powershell
   .\.venv\Scripts\python.exe inpaint_blackbars.py ^
       --input .\frames_raw ^
       --output .\frames_inpainted ^
       --threshold 35 ^
       --temporal-window 2 ^
       --temporal-align ^
       --margin 48 ^
       --write-mask ^
       --overwrite
   ```
3. Inspect `_mask.png` files to confirm detection quality. Tweak thresholds or margins as needed.
4. Reassemble the cleaned frames into a video and reuse the original audio:
   ```powershell
   .\.venv\Scripts\python.exe inpaint_blackbars.py ^
       --input .\frames_raw ^
       --output .\frames_inpainted ^
       --no-process ^
       --export-video .\restored.mp4 ^
       --reference-video .\rawvideo.mp4 ^
       --ffmpeg-bin "C:\\path\\to\\ffmpeg.exe"
   ```

## Sample Results

| Raw | Restored | Side-by-side |
| --- | --- | --- |
| ![Raw sample](docs/raw_sample.gif) | ![Restored sample](docs/restored_sample.gif) | ![Raw vs. restored](docs/comparison.gif) |

> Need cropped top/bottom frame treatments? Check out [Vintage-Vision-AI](https://github.com/davidonthethird/Vintage-Vision-AI) for framing presets and complementary utilities.

## Example Workflows
### 1. Horizontal Bar Repair (OpenCV-only)
Fastest option when you need a CPU-only pass.
```powershell
.\.venv\Scripts\python.exe inpaint_blackbars.py ^
    --input .\frames_raw ^
    --output .\frames_inpainted ^
    --method opencv ^
    --threshold 40 ^
    --max-bar-ratio 0.9 ^
    --temporal-window 2 ^
    --temporal-align ^
    --margin 48 ^
    --write-mask ^
    --overwrite
```

### 2. Horizontal Repair + Global Dark Fill
Runs the bar detector, then lets LaMa repair any remaining dark compression patches.
```powershell
.\.venv\Scripts\python.exe inpaint_blackbars.py ^
    --input .\frames_raw ^
    --output .\frames_inpainted ^
    --horizontal-mode ^
    --global-dark-fill ^
    --threshold 40 ^
    --global-dark-threshold 35 ^
    --temporal-window 2 ^
    --temporal-align ^
    --margin 48 ^
    --write-mask ^
    --overwrite
```
`--horizontal-mode` is a convenience flag that forces LaMa and writes masks automatically.

### 3. Face & Detail Enhancement
Run after inpainting to upscale detail (x2) and restore faces.
```powershell
.\.venv\Scripts\python.exe enhance_frames.py ^
    --input .\frames_inpainted ^
    --output .\frames_enhanced ^
    --keep-size ^
    --gfpgan-fidelity 0.7
```
Use `--no-face` to skip GFPGAN or `--no-half` to disable fp16 if you run into GPU precision issues.

### 4. Lightweight Enhancement (CPU)
```powershell
.\.venv\Scripts\python.exe fast_enhance_frames.py ^
    --input .\frames_inpainted ^
    --output .\frames_enhanced_fast ^
    --scale 1.1 ^
    --denoise 3.5 ^
    --clahe-clip 2.0 ^
    --sharpen 0.4
```

## Video Export
The export routine:
1. Scans the processed frame folder (ignores `_mask` files).
2. Aligns output FPS and frame count with `--reference-video` when present.
3. Writes a temporary silent MP4.
4. Muxes the original audio track via ffmpeg (`--ffmpeg-bin` can point to a standalone build).

You can swap codecs with `--codec` (default `mp4v`). If no reference FPS is detected, the script falls back to 30 fps.

## CLI Cheat Sheet
| Flag | Purpose |
| --- | --- |
| `--threshold` | Luma cutoff (0-255) used to flag dark rows during detection. |
| `--min-component` | Reject components smaller than this fraction of the frame. |
| `--edge-bias` | How close to the edge/centre a component must be to qualify. |
| `--max-bar-ratio` | Limits bar height (fraction of frame) to avoid nuking entire scenes. |
| `--focus-ratio / --focus-scale` | Restrict detection to a centre crop (e.g. `3:2` with scale `0.9`). |
| `--method` | `lama` (TorchScript model) or `opencv` (Telea). |
| `--device` | Force a Torch device (`cuda`, `cuda:0`, `cpu`, `mps`). |
| `--temporal-window` | Neighbour count for temporal fill; 0 disables. |
| `--temporal-align` | Enables ECC alignment before blending neighbours. |
| `--temporal-threshold` | Threshold for the residual dark check after temporal fill. |
| `--global-dark-fill` | Triggers post-pass LaMa fill using a 3:2 centre crop heuristic. |
| `--write-mask` | Saves the detection/temporal/global masks for visual QA. |
| `--export-video` | Writes MP4 from frames and muxes audio with `--reference-video`. |

Run `python inpaint_blackbars.py --help` for the full argument list.

## Tips & Troubleshooting
- **Masks look too wide?** Lower `--threshold` or tighten `--edge-bias`. Enable `--focus-ratio 3:2 --focus-scale 0.9` when the active picture sits inside scanned borders.
- **Bars missed on faded footage?** Raise `--threshold` to 45–60 and reduce `--min-component` so narrow streaks survive.
- **Temporal fill flickers?** Increase `--temporal-window`, keep `--temporal-align` on, or switch motion to `--temporal-motion affine`.
- **LaMa artifacts:** Increase `--margin` so the inpainter has more context, or use `--method opencv` for a quick Telea-only pass.
- **GPU out of memory:** Add `--device cpu` or break the job into chunks. For Real-ESRGAN, tune `--tile`/`--tile-pad`.
- **ffmpeg not found:** Pass `--ffmpeg-bin` pointing directly to the executable or its containing directory.

Record parameter discoveries in `AI_README.md` to keep future sessions in sync.

## Roadmap Ideas
- Optional automatic frame extraction/import via ffmpeg wrappers.
- ONNX/TensorRT export for faster LaMa inference on Windows laptops.
- Preview notebook or lightweight web UI to browse masks before exporting.

---
Questions or improvements? Open an issue or drop a PR once the repository is live.

