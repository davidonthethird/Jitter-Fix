#!/usr/bin/env python
"""Lightweight frame enhancer using OpenCV-only operations."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import cv2
import numpy as np
from tqdm import tqdm

SUPPORTED_IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


def find_images(root: Path, *, skip_mask: bool) -> List[Path]:
    if root.is_file():
        paths = [root]
    else:
        paths = sorted(
            [p for p in root.rglob('*') if p.suffix.lower() in SUPPORTED_IMAGE_EXTS],
            key=lambda p: p.name,
        )
    if skip_mask:
        paths = [p for p in paths if '_mask' not in p.stem.lower()]
    return paths


def apply_enhancement(
    frame: np.ndarray,
    *,
    scale: float,
    denoise_strength: float,
    clahe_clip: float,
    sharpen_amount: float,
) -> np.ndarray:
    original_h, original_w = frame.shape[:2]

    if scale != 1.0:
        frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    if denoise_strength > 0:
        h = float(denoise_strength)
        frame = cv2.fastNlMeansDenoisingColored(frame, None, h, h, 7, 21)

    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=max(0.1, clahe_clip), tileGridSize=(8, 8))
    l = clahe.apply(l)
    lab = cv2.merge((l, a, b))
    frame = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    if sharpen_amount > 0:
        blur = cv2.GaussianBlur(frame, (0, 0), sigmaX=1.5)
        frame = cv2.addWeighted(frame, 1 + sharpen_amount, blur, -sharpen_amount, 0)

    if scale != 1.0:
        frame = cv2.resize(frame, (original_w, original_h), interpolation=cv2.INTER_AREA)

    return frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Fast lightweight frame enhancer (OpenCV only).')
    parser.add_argument('--input', required=True, type=Path, help='Directory or file with input frames.')
    parser.add_argument('--output', required=True, type=Path, help='Directory to write enhanced frames.')
    parser.add_argument('--scale', type=float, default=1.2, help='Temporary upscale factor before sharpening (1.0 keeps original).')
    parser.add_argument('--denoise', type=float, default=3.5, help='fastNlMeans denoise strength (0 disables).')
    parser.add_argument('--clahe-clip', type=float, default=2.0, help='CLAHE clip limit.')
    parser.add_argument('--sharpen', type=float, default=0.4, help='Unsharp mask amount (0 disables).')
    parser.add_argument('--skip-mask', action='store_true', help='Skip files containing `_mask` in their name.')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        raise SystemExit(f'Input path does not exist: {args.input}')

    frames = find_images(args.input, skip_mask=args.skip_mask)
    if not frames:
        raise SystemExit('No frames found to enhance.')

    args.output.mkdir(parents=True, exist_ok=True)

    for frame_path in tqdm(frames, desc='Enhancing frames (fast)'):
        frame = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
        if frame is None:
            continue
        enhanced = apply_enhancement(
            frame,
            scale=max(0.5, args.scale),
            denoise_strength=max(0.0, args.denoise),
            clahe_clip=max(0.1, args.clahe_clip),
            sharpen_amount=max(0.0, args.sharpen),
        )
        relative = frame_path.name if args.input.is_file() else frame_path.relative_to(args.input)
        out_path = args.output / relative
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), enhanced)


if __name__ == '__main__':
    main()
