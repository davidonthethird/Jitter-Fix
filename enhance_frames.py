#!/usr/bin/env python
"""Frame enhancer using Real-ESRGAN (x2) and optional GFPGAN face restoration."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import List

import cv2
import numpy as np
import torch
import sys
import types
import torchvision
from torchvision.transforms import functional as tv_functional
if 'torchvision.transforms.functional_tensor' not in sys.modules:
    functional_tensor = types.ModuleType('torchvision.transforms.functional_tensor')
    functional_tensor.rgb_to_grayscale = tv_functional.rgb_to_grayscale
    sys.modules['torchvision.transforms.functional_tensor'] = functional_tensor

from basicsr.archs.rrdbnet_arch import RRDBNet
from gfpgan import GFPGANer
from realesrgan import RealESRGANer
from tqdm import tqdm

MODEL_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth"
MODEL_MD5 = ""
GFPGAN_URL = "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth"
GFPGAN_MD5 = ""
CACHE_DIR = Path.home() / ".cache" / "jitterfix" / "models"
SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


class DownloadError(RuntimeError):
    """Raised when a model download fails."""


def ensure_file(url: str, md5: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    filename = Path(url.split("/")[-1].split("?")[0])
    destination = CACHE_DIR / filename
    if destination.exists() and md5 and verify_md5(destination, md5):
        return destination
    if destination.exists():
        destination.unlink()
    download_file(url, destination, md5 if md5 else None)
    return destination


def verify_md5(file_path: Path, expected: str) -> bool:
    hash_md5 = hashlib.md5()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest() == expected


def download_file(url: str, destination: Path, expected_md5: str | None = None) -> None:
    import requests

    destination.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=(10, 60)) as response:
        response.raise_for_status()
        hash_md5 = hashlib.md5()
        total = int(response.headers.get("content-length", 0)) or None
        with destination.open("wb") as handle, tqdm(
            total=total,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=f"Downloading {destination.name}",
        ) as progress:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                handle.write(chunk)
                if expected_md5:
                    hash_md5.update(chunk)
                progress.update(len(chunk))
    if expected_md5 and hash_md5.hexdigest() != expected_md5:
        destination.unlink(missing_ok=True)
        raise DownloadError(f"MD5 mismatch for {destination}")


def find_images(root: Path) -> List[Path]:
    if root.is_file():
        return [root]
    return sorted([p for p in root.rglob("*") if p.suffix.lower() in SUPPORTED_IMAGE_EXTS], key=lambda p: p.name)


def build_upscaler(model_path: Path, tile: int, tile_pad: int, half: bool, device: torch.device, scale: int) -> RealESRGANer:
    model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=scale)
    return RealESRGANer(
        scale=scale,
        model_path=str(model_path),
        model=model,
        tile=tile,
        tile_pad=tile_pad,
        pre_pad=0,
        half=half,
        device=device,
    )


def build_gfpgan(model_path: Path, bg_upsampler: RealESRGANer, device: torch.device, use_fp16: bool) -> GFPGANer:
    return GFPGANer(
        model_path=str(model_path),
        upscale=1,
        arch="clean",
        bg_upsampler=bg_upsampler,
        device=device.type if isinstance(device, torch.device) else str(device),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Enhance frames with Real-ESRGAN and GFPGAN.")
    parser.add_argument("--input", required=True, type=Path, help="Directory or file with input frames.")
    parser.add_argument("--output", required=True, type=Path, help="Directory to write enhanced frames.")
    parser.add_argument("--keep-size", action="store_true", help="Resize enhanced frames back to original dimensions.")
    parser.add_argument("--skip-mask", action="store_true", help="Skip files containing '_mask' in the name.")
    parser.add_argument("--scale", type=int, default=2, choices=[2], help="Upscale factor (Real-ESRGAN x2).")
    parser.add_argument("--tile", type=int, default=400, help="Tile size for Real-ESRGAN (0 disables tiling).")
    parser.add_argument("--tile-pad", type=int, default=10, help="Tile padding for Real-ESRGAN.")
    parser.add_argument("--gfpgan-fidelity", type=float, default=0.7, help="GFPGAN fidelity weight (0-1, lower is sharper).")
    parser.add_argument("--no-face", action="store_true", help="Disable GFPGAN face restoration stage.")
    parser.add_argument("--no-half", action="store_true", help="Disable fp16 inference even when CUDA is available.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_root: Path = args.input
    output_root: Path = args.output

    if not input_root.exists():
        raise SystemExit(f"Input path does not exist: {input_root}")

    images = find_images(input_root)
    if args.skip_mask:
        images = [p for p in images if "_mask" not in p.stem.lower()]
    if not images:
        raise SystemExit("No frames found to enhance.")

    output_root.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    half = device.type == "cuda" and not args.no_half

    sr_model_path = ensure_file(MODEL_URL, MODEL_MD5)
    upsampler = build_upscaler(sr_model_path, args.tile, args.tile_pad, half, device, args.scale)

    gfpganer = None
    if not args.no_face:
        gfpgan_path = ensure_file(GFPGAN_URL, GFPGAN_MD5)
        gfpganer = build_gfpgan(gfpgan_path, upsampler, device, use_fp16=half)

    for frame_path in tqdm(images, desc="Enhancing frames"):
        frame = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
        if frame is None:
            continue

        try:
            enhanced, _ = upsampler.enhance(frame, outscale=args.scale)
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] Real-ESRGAN failed on {frame_path.name}: {exc}")
            enhanced = frame.copy()

        if gfpganer is not None:
            try:
                _, _, restored = gfpganer.enhance(
                    enhanced,
                    has_aligned=False,
                    only_center_face=False,
                    paste_back=True,
                    weight=float(np.clip(args.gfpgan_fidelity, 0.0, 1.0)),
                )
                enhanced = restored
            except Exception as exc:  # noqa: BLE001
                print(f"[WARN] GFPGAN skipped for {frame_path.name}: {exc}")

        if args.keep-size:
            enhanced = cv2.resize(enhanced, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_AREA)

        relative = frame_path.name if input_root.is_file() else frame_path.relative_to(input_root)
        out_path = output_root / relative
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), enhanced)


if __name__ == "__main__":
    main()
