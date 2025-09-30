#!/usr/bin/env python
"""Lightweight CLI to detect and inpaint black bars in frame sequences."""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import shutil
import os
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import cv2
import numpy as np
import requests
import torch
import torch.nn.functional as F
from tqdm import tqdm

MODEL_URL = "https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt"
MODEL_MD5 = "e3aa4aaa15225a33ec84f9f4bc47e500"
CACHE_DIR = Path.home() / ".cache" / "jitterfix" / "models"
SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


class DownloadError(RuntimeError):
    """Raised when we fail to fetch the TorchScript checkpoint."""


class VideoExportError(RuntimeError):
    """Raised when exporting or muxing the output video fails."""


def ensure_model(
    model_path: Path | None = None,
    *,
    url: str = MODEL_URL,
    expected_md5: str = MODEL_MD5,
) -> Path:
    if model_path is None:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        model_path = CACHE_DIR / Path(url).name

    if model_path.exists() and expected_md5:
        if verify_md5(model_path, expected_md5):
            return model_path
        model_path.unlink(missing_ok=True)

    download_file(url, model_path, expected_md5)
    return model_path


def verify_md5(file_path: Path, expected: str) -> bool:
    hash_md5 = hashlib.md5()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest() == expected


def download_file(
    url: str,
    destination: Path,
    expected_md5: str | None = None,
    chunk_size: int = 1024 * 1024,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with requests.get(url, stream=True, timeout=(10, 60)) as response:
            response.raise_for_status()
            total = int(response.headers.get("content-length", 0)) or None
            hash_md5 = hashlib.md5()
            with destination.open("wb") as handle, tqdm(
                total=total,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=f"Downloading {destination.name}"
            ) as progress:
                for chunk in response.iter_content(chunk_size=chunk_size):
                    if not chunk:
                        continue
                    handle.write(chunk)
                    if expected_md5:
                        hash_md5.update(chunk)
                    progress.update(len(chunk))
        if expected_md5 and hash_md5.hexdigest() != expected_md5:
            destination.unlink(missing_ok=True)
            raise DownloadError(
                f"MD5 mismatch for {destination}. Expected {expected_md5}, got {hash_md5.hexdigest()}"
            )
    except Exception as exc:  # noqa: BLE001 - bubble up with context
        destination.unlink(missing_ok=True)
        raise DownloadError(f"Could not download model from {url}: {exc}") from exc


def parse_focus_ratio(value: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    try:
        if ":" in stripped:
            numerator, denominator = stripped.split(":", 1)
            return float(numerator) / float(denominator)
        return float(stripped)
    except ValueError as exc:
        raise ValueError(f"Invalid focus ratio '{value}'. Expected format like '3:2'.") from exc


def compute_focus_window(
    height: int,
    width: int,
    ratio: float,
    scale: float,
) -> Tuple[int, int, int, int]:
    ratio = max(ratio, 1e-6)
    base_height = min(height, int(round(width / ratio)))
    base_width = int(round(base_height * ratio))
    if base_width > width:
        base_width = width
        base_height = max(1, int(round(base_width / ratio)))

    scale = max(min(scale, 1.0), 1e-6)
    focus_height = max(1, int(round(base_height * scale)))
    focus_width = max(1, int(round(focus_height * ratio)))

    if focus_width > width:
        focus_width = width
        focus_height = max(1, int(round(focus_width / ratio)))
    if focus_height > height:
        focus_height = height
        focus_width = max(1, int(round(focus_height * ratio)))

    x0 = max((width - focus_width) // 2, 0)
    y0 = max((height - focus_height) // 2, 0)
    focus_width = min(focus_width, width - x0)
    focus_height = min(focus_height, height - y0)
    return x0, y0, focus_width, focus_height


def build_focus_mask(shape: Tuple[int, int], ratio: float, scale: float) -> np.ndarray:
    height, width = shape[:2]
    x0, y0, focus_w, focus_h = compute_focus_window(height, width, ratio, scale)
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[y0:y0 + focus_h, x0:x0 + focus_w] = 255
    return mask






def detect_black_bars(
    image_bgr: np.ndarray,
    *,
    threshold: int,
    min_component_ratio: float,
    edge_bias: float,
    dilate: int,
    erode: int,
    focus_ratio: Optional[float],
    focus_scale: float,
    max_bar_ratio: float,
) -> np.ndarray:
    """Derive a mask for horizontal black bars in the frame."""
    if image_bgr.size == 0:
        return np.zeros(image_bgr.shape[:2], dtype=np.uint8)

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    clipped_threshold = int(np.clip(threshold, 0, 255))
    low_pixels = gray <= clipped_threshold

    focus_mask_u8 = None
    if focus_ratio is not None:
        focus_mask_u8 = build_focus_mask(gray.shape, focus_ratio, focus_scale)
        focus_bool = focus_mask_u8 > 0
        low_pixels = np.logical_and(low_pixels, focus_bool)

    row_coverage = low_pixels.mean(axis=1)
    max_ratio = float(row_coverage.max(initial=0.0))
    if max_ratio < 0.82:
        return np.zeros_like(gray, dtype=np.uint8)

    ratio_threshold = max(0.82, min(0.97, max_ratio - 0.05))
    candidate_rows = row_coverage >= ratio_threshold
    if not np.any(candidate_rows):
        return np.zeros_like(gray, dtype=np.uint8)

    row_mask_img = (candidate_rows.astype(np.uint8) * 255)[:, None]
    row_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5))
    row_mask_img = cv2.morphologyEx(row_mask_img, cv2.MORPH_CLOSE, row_kernel)
    candidate_rows = row_mask_img[:, 0] > 0

    height, width = gray.shape
    min_height_rows = max(4, int(round(min_component_ratio * height)))
    max_bar_ratio = float(np.clip(max_bar_ratio, 0.02, 0.95))
    max_height_rows = max(12, int(round(height * max_bar_ratio)))

    mask = np.zeros_like(gray, dtype=np.uint8)

    start = None
    for idx, flag in enumerate(candidate_rows):
        if flag and start is None:
            start = idx
        elif not flag and start is not None:
            end = idx
            segment_height = end - start
            if min_height_rows <= segment_height <= max_height_rows and segment_height < (0.95 * height):
                segment_ratio = row_coverage[start:end].mean()
                if segment_ratio >= ratio_threshold - 0.05:
                    mask[start:end, :] = 255
            start = None
    if start is not None:
        end = height
        segment_height = end - start
        if min_height_rows <= segment_height <= max_height_rows and segment_height < (0.95 * height):
            segment_ratio = row_coverage[start:end].mean()
            if segment_ratio >= ratio_threshold - 0.05:
                mask[start:end, :] = 255

    if mask.max() == 0:
        return mask

    if focus_mask_u8 is not None:
        mask = cv2.bitwise_and(mask, focus_mask_u8)

    def _kernel(size: int) -> np.ndarray:
        size = int(max(1, size))
        if size % 2 == 0:
            size += 1
        return cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))

    if dilate > 0:
        mask = cv2.dilate(mask, _kernel(dilate), iterations=1)
    if erode > 0:
        mask = cv2.erode(mask, _kernel(erode), iterations=1)

    min_pixels = 0 if min_component_ratio <= 0 else int(max(1, round(min_component_ratio * height * width)))
    keep = np.zeros_like(mask)
    width_margin = max(0.0, min(edge_bias, 0.5)) * width
    min_width = width * (1.0 - max(0.0, min(edge_bias, 0.5)))

    for x, y, w, h, comp_mask in iter_components(mask, with_mask=True):
        if comp_mask is None:
            continue
        area = int(np.count_nonzero(comp_mask))
        if area < min_pixels:
            continue
        if h > max_height_rows:
            continue

        left_ok = x <= width_margin
        right_ok = (x + w) >= (width - width_margin)
        covers_width = (w >= min_width) or (left_ok and right_ok)
        if not covers_width:
            continue

        aspect = w / max(h, 1)
        height_ratio = h / float(height) if height else 0.0
        min_aspect = 3.0 if height_ratio <= min(0.35, max_bar_ratio * 0.5) else 1.2
        if aspect < min_aspect:
            continue

        mean_luma = float(gray[comp_mask].mean()) if area > 0 else 255.0
        if mean_luma > clipped_threshold + 12:
            continue

        keep[comp_mask] = 255

    return keep



def align_to_reference(
    source_img: np.ndarray,
    source_mask: np.ndarray,
    reference_img: np.ndarray,
    motion: str,
) -> Tuple[np.ndarray, np.ndarray]:
    warp_mode = cv2.MOTION_TRANSLATION if motion == "translation" else cv2.MOTION_AFFINE
    warp_matrix = np.eye(2, 3, dtype=np.float32)
    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        80,
        1e-5,
    )
    try:
        cv2.findTransformECC(
            cv2.cvtColor(reference_img, cv2.COLOR_BGR2GRAY),
            cv2.cvtColor(source_img, cv2.COLOR_BGR2GRAY),
            warp_matrix,
            warp_mode,
            criteria,
            None,
            5,
        )
    except cv2.error:
        return source_img, source_mask

    aligned_img = cv2.warpAffine(
        source_img,
        warp_matrix,
        (reference_img.shape[1], reference_img.shape[0]),
        flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REFLECT,
    )
    aligned_mask = cv2.warpAffine(
        source_mask,
        warp_matrix,
        (reference_img.shape[1], reference_img.shape[0]),
        flags=cv2.INTER_NEAREST + cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )
    return aligned_img, aligned_mask


def temporal_prefill(
    index: int,
    image_paths: List[Path],
    *,
    window: int,
    align: bool,
    motion: str,
    detection_kwargs: dict,
    reference_img: np.ndarray,
    reference_mask: np.ndarray,
    target_mask: Optional[np.ndarray],
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Blend neighbouring frames into masked bars."""
    if window <= 0 or target_mask is None:
        return None, None

    target_mask = (target_mask > 0) & (reference_mask > 0)
    if not np.any(target_mask):
        return None, None

    ys, xs = np.nonzero(target_mask)
    y0, y1 = ys.min(), ys.max() + 1
    x0, x1 = xs.min(), xs.max() + 1
    region_mask = target_mask[y0:y1, x0:x1]

    sum_pixels = np.zeros((y1 - y0, x1 - x0, 3), dtype=np.float32)
    counts = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)

    for offset in range(1, window + 1):
        for sign in (-1, 1):
            neighbour_index = index + sign * offset
            if neighbour_index < 0 or neighbour_index >= len(image_paths):
                continue

            neighbour_img = cv2.imread(str(image_paths[neighbour_index]), cv2.IMREAD_COLOR)
            if neighbour_img is None or neighbour_img.shape != reference_img.shape:
                continue

            neighbour_mask = detect_black_bars(
                neighbour_img,
                **detection_kwargs,
            )

            if align:
                neighbour_img, neighbour_mask = align_to_reference(
                    neighbour_img,
                    neighbour_mask,
                    reference_img,
                    motion,
                )

            region_img = neighbour_img[y0:y1, x0:x1]
            region_available = neighbour_mask[y0:y1, x0:x1] == 0
            valid = region_available & region_mask
            if not np.any(valid):
                continue

            region_float = region_img.astype(np.float32)
            sum_pixels[valid] += region_float[valid]
            counts[valid] += 1.0

    valid_pixels = counts > 0
    if not np.any(valid_pixels):
        return None, None

    averaged = np.zeros_like(sum_pixels, dtype=np.uint8)
    averaged[valid_pixels] = np.clip(
        sum_pixels[valid_pixels] / counts[valid_pixels, None],
        0,
        255,
    ).astype(np.uint8)

    fill = np.zeros_like(reference_img)
    mask = np.zeros_like(reference_mask, dtype=bool)
    fill[y0:y1, x0:x1] = averaged
    mask[y0:y1, x0:x1] = valid_pixels
    return fill, mask




class BaseInpainter:
    def inpaint(self, image_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class OpenCVInpainter(BaseInpainter):
    def __init__(self, radius: int = 3, method: int = cv2.INPAINT_TELEA) -> None:
        self.radius = radius
        self.method = method

    def inpaint(self, image_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return cv2.inpaint(image_bgr, mask, self.radius, self.method)


class LamaInpainter(BaseInpainter):
    pad_mod = 8

    def __init__(
        self,
        *,
        device: str | None = None,
        model_url: str = MODEL_URL,
        model_md5: str = MODEL_MD5,
        model_path: str | Path | None = None,
    ) -> None:
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = torch.device(device)
        resolved_path = ensure_model(
            Path(model_path) if model_path else None,
            url=model_url,
            expected_md5=model_md5,
        )
        self.model = torch.jit.load(str(resolved_path), map_location="cpu").to(self.device)
        self.model.eval()

    def _prepare_tensor(
        self, image_rgb: np.ndarray, mask: np.ndarray
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int]]:
        image = image_rgb.astype(np.float32) / 255.0
        image_tensor = torch.from_numpy(image.transpose(2, 0, 1)).unsqueeze(0)
        mask_tensor = torch.from_numpy((mask > 0).astype(np.float32)).unsqueeze(0).unsqueeze(0)
        original_hw = image_tensor.shape[-2:]
        pad_h = (self.pad_mod - original_hw[0] % self.pad_mod) % self.pad_mod
        pad_w = (self.pad_mod - original_hw[1] % self.pad_mod) % self.pad_mod
        if pad_h or pad_w:
            padding = (0, pad_w, 0, pad_h)
            image_tensor = F.pad(image_tensor, padding, mode="reflect")
            mask_tensor = F.pad(mask_tensor, padding, mode="constant", value=0)
        return image_tensor.to(self.device), mask_tensor.to(self.device), original_hw

    def inpaint(self, image_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image_tensor, mask_tensor, (orig_h, orig_w) = self._prepare_tensor(rgb, mask)
        with torch.inference_mode():
            result = self.model(image_tensor, mask_tensor)
        result = result[:, :, :orig_h, :orig_w]
        result_np = result[0].permute(1, 2, 0).cpu().numpy()
        result_np = np.clip(result_np * 255.0, 0, 255).astype(np.uint8)
        return cv2.cvtColor(result_np, cv2.COLOR_RGB2BGR)


def remove_side_bars(mask: np.ndarray) -> np.ndarray:
    height, width = mask.shape
    side_band = int(width * 0.12)
    min_height = int(height * 0.6)
    width_limit = int(width * 0.4)
    for x, y, w, h, comp_mask in iter_components(mask, with_mask=True):
        if comp_mask is None:
            continue
        near_left = x <= side_band
        near_right = (x + w) >= (width - side_band)
        covers_height = h >= min_height
        vertically_dominant = w <= width_limit
        if covers_height and vertically_dominant and (near_left or near_right):
            mask[comp_mask] = 0
    return mask


def build_global_dark_mask(
    image_bgr: np.ndarray,
    exclude_mask: Optional[np.ndarray],
    threshold: int,
    dilate: int,
    min_ratio: float,
) -> np.ndarray:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    mask = (gray <= np.clip(threshold, 0, 255)).astype(np.uint8) * 255

    if exclude_mask is not None:
        mask[exclude_mask > 0] = 0

    height, width = mask.shape
    focus_ratio = 3.0 / 2.0
    x0, y0, focus_w, focus_h = compute_focus_window(height, width, focus_ratio, 1.0)
    focus_crop = np.zeros_like(mask)
    focus_crop[y0:y0 + focus_h, x0:x0 + focus_w] = 255
    mask = cv2.bitwise_and(mask, focus_crop)

    kernel = None
    if dilate > 0:
        kernel_size = max(1, dilate)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.dilate(mask, kernel, iterations=1)

    min_ratio = max(0.0, float(min_ratio))
    area_threshold = int(round(height * width * min_ratio)) if min_ratio > 0 else 0
    if area_threshold > 0:
        for _, _, _, _, comp_mask in iter_components(mask, with_mask=True):
            if comp_mask is None:
                continue
            if np.count_nonzero(comp_mask) < area_threshold:
                mask[comp_mask] = 0

    mask = remove_side_bars(mask)
    return mask


def build_temporal_target(mask: np.ndarray, *, max_bar_ratio: float) -> np.ndarray:
    height, width = mask.shape
    target = np.zeros_like(mask)
    width_ratio = 0.45
    max_bar_height = int(height * np.clip(max_bar_ratio, 0.02, 0.95))
    for x, y, w, h, comp_mask in iter_components(mask, with_mask=True):
        if comp_mask is None:
            continue
        covers_width = w >= width * width_ratio
        relatively_thin = h <= max_bar_height
        if covers_width and relatively_thin:
            target[comp_mask] = 255
    return target


def iter_components(mask: np.ndarray, with_mask: bool = False) -> Iterable[Tuple[int, int, int, int, Optional[np.ndarray]]]:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
    for label in range(1, num_labels):
        area = stats[label, cv2.CC_STAT_AREA]
        if area <= 0:
            continue
        x = stats[label, cv2.CC_STAT_LEFT]
        y = stats[label, cv2.CC_STAT_TOP]
        w = stats[label, cv2.CC_STAT_WIDTH]
        h = stats[label, cv2.CC_STAT_HEIGHT]
        if with_mask:
            yield x, y, w, h, (labels == label)
        else:
            yield x, y, w, h, None


def apply_inpainting(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    inpainter: BaseInpainter,
    *,
    margin: int,
) -> np.ndarray:
    result = image_bgr.copy()
    if mask.max() == 0:
        return result

    height, width = mask.shape[:2]
    for x, y, w, h, _ in iter_components(mask):
        x0 = max(x - margin, 0)
        y0 = max(y - margin, 0)
        x1 = min(x + w + margin, width)
        y1 = min(y + h + margin, height)
        patch_img = result[y0:y1, x0:x1]
        patch_mask = mask[y0:y1, x0:x1]
        if patch_mask.max() == 0:
            continue
        inpainted_patch = inpainter.inpaint(patch_img, patch_mask)
        patch_mask_bool = (patch_mask > 0)[:, :, None]
        result[y0:y1, x0:x1] = np.where(patch_mask_bool, inpainted_patch, patch_img)
    return result


def probe_video_metadata(video_path: Path) -> Tuple[float, int, int, int]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise VideoExportError(f"Could not open reference video: {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    capture.release()
    return fps, frame_count, width, height


"""Ensure a frame matches the expected dimensions."""
def ensure_dimensions(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    if frame.shape[1] == width and frame.shape[0] == height:
        return frame
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


"""Resolve ffmpeg executable path using an optional hint."""
def resolve_ffmpeg_path(ffmpeg_hint: Path | None) -> str:
    if ffmpeg_hint is not None:
        candidate = ffmpeg_hint
        if candidate.is_dir():
            exe = candidate / "ffmpeg.exe"
            if exe.exists():
                return str(exe)
            if (candidate / "bin" / "ffmpeg.exe").exists():
                return str((candidate / "bin" / "ffmpeg.exe"))
            exe = candidate / "ffmpeg"
            if exe.exists():
                return str(exe)
        elif candidate.exists():
            return str(candidate)
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path:
        return ffmpeg_path
    raise VideoExportError("ffmpeg is required to mux audio; install it and ensure it is on PATH.")


"""Mux the reference audio onto the newly encoded video."""
def mux_audio(video_no_audio: Path, reference_video: Path, output_path: Path, ffmpeg_hint: Path | None) -> None:
    ffmpeg_path = resolve_ffmpeg_path(ffmpeg_hint)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg_path,
        "-y",
        "-i",
        str(video_no_audio),
        "-i",
        str(reference_video),
        "-c:v",
        "copy",
        "-c:a",
        "copy",
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-shortest",
        str(output_path),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise VideoExportError(f"ffmpeg failed to mux audio: {result.stderr.strip()}")


def export_frames_with_audio(
    frames_root: Path,
    reference_video: Path,
    output_video: Path,
    *,
    codec: str = "mp4v",
    ffmpeg_hint: Path | None = None,
) -> None:
    frame_paths = [p for p in find_images(frames_root) if '_mask' not in p.stem.lower()]
    if not frame_paths:
        raise VideoExportError(f"No frames found under {frames_root}")

    fps, ref_frame_count, width, height = probe_video_metadata(reference_video)
    if width <= 0 or height <= 0:
        sample = cv2.imread(str(frame_paths[0]), cv2.IMREAD_COLOR)
        if sample is None:
            raise VideoExportError(f"Could not read sample frame: {frame_paths[0]}")
        height, width = sample.shape[:2]
    if fps <= 0:
        fps = 30.0

    target_frames = ref_frame_count if ref_frame_count > 0 else len(frame_paths)

    if len(frame_paths) >= target_frames:
        writer_fps = fps
        total_frames = target_frames
    else:
        reference_duration = target_frames / fps if target_frames > 0 else len(frame_paths) / fps
        writer_fps = len(frame_paths) / reference_duration if reference_duration > 0 else fps
        total_frames = len(frame_paths)

    output_video.parent.mkdir(parents=True, exist_ok=True)
    temp_video = output_video.with_name(output_video.stem + "_no_audio" + output_video.suffix)
    fourcc = cv2.VideoWriter_fourcc(*codec)
    writer = cv2.VideoWriter(str(temp_video), fourcc, writer_fps, (width, height))
    if not writer.isOpened():
        raise VideoExportError(f"Could not open VideoWriter for {temp_video}")

    try:
        for index in tqdm(range(total_frames), desc="Encoding video"):
            if len(frame_paths) >= target_frames:
                frame_path = frame_paths[index]
            else:
                mapped = int(round(index * (len(frame_paths) - 1) / max(total_frames - 1, 1)))
                frame_path = frame_paths[mapped]
            frame = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            if frame is None:
                raise VideoExportError(f"Failed to read frame: {frame_path}")
            frame = ensure_dimensions(frame, width, height)
            writer.write(frame)
    finally:
        writer.release()

    try:
        mux_audio(temp_video, reference_video, output_video, ffmpeg_hint)
    finally:
        temp_video.unlink(missing_ok=True)


def find_images(input_root: Path) -> List[Path]:
    if input_root.is_file():
        return [input_root]
    return sorted(
        [p for p in input_root.rglob("*") if p.suffix.lower() in SUPPORTED_IMAGE_EXTS],
        key=lambda p: p.name,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inpaint black bars in frame sequences.")
    parser.add_argument("--input", required=True, type=Path, help="Directory or file with input frames.")
    parser.add_argument("--output", required=True, type=Path, help="Directory to write processed frames.")
    parser.add_argument(
        "--method",
        choices=["lama", "opencv"],
        default="lama",
        help="Inpainting backend to use.",
    )
    parser.add_argument("--device", default=None, help="torch device, e.g. cuda, cuda:0, cpu.")
    parser.add_argument("--threshold", type=int, default=28, help="Luma threshold for detecting black bars (0-255).")
    parser.add_argument(
        "--min-component",
        type=float,
        default=0.015,
        help="Minimum component ratio (0-1) to keep as bar candidate.",
    )
    parser.add_argument(
        "--edge-bias",
        type=float,
        default=0.12,
        help="Proximity to frame edge/center required to qualify as a bar (0-0.5).",
    )
    parser.add_argument("--dilate", type=int, default=11, help="Kernel size for dilating the initial mask.")
    parser.add_argument("--erode", type=int, default=3, help="Kernel size for eroding after dilation.")
    parser.add_argument("--margin", type=int, default=32, help="Extra pixels of context around detected bars when inpainting.")
    parser.add_argument(
        "--focus-ratio",
        type=str,
        default=None,
        help="Restrict processing to a centered rectangle with this width:height ratio (e.g. `3:2`).",
    )
    parser.add_argument(
        "--focus-scale",
        type=float,
        default=1.0,
        help="Scale factor (0-1] applied to the focus window derived from --focus-ratio.",
    )
    parser.add_argument(
        "--max-bar-ratio",
        type=float,
        default=0.85,
        help="Maximum bar height as a fraction of frame height (0-1].",
    )
    parser.add_argument(
        "--export-video",
        type=Path,
        default=None,
        help="Optional path for assembling the processed frames into a video.",
    )
    parser.add_argument(
        "--reference-video",
        type=Path,
        default=None,
        help="Reference video supplying timing and audio when exporting.",
    )
    parser.add_argument(
        "--ffmpeg-bin",
        type=Path,
        default=None,
        help="Optional path to the ffmpeg executable or its parent directory.",
    )
    parser.add_argument(
        "--no-process",
        action="store_true",
        help="Skip frame processing and only run export/audio muxing.",
    )
    parser.add_argument(
        "--temporal-window",
        type=int,
        default=0,
        help="Neighbouring frames used for temporal fill (0 disables).",
    )
    parser.add_argument(
        "--temporal-align",
        action="store_true",
        help="Align neighbour frames with ECC before temporal blending.",
    )
    parser.add_argument(
        "--temporal-motion",
        choices=["translation", "affine"],
        default="translation",
        help="Motion model for temporal alignment when enabled.",
    )
    parser.add_argument(
        "--temporal-threshold",
        type=int,
        default=30,
        help="Max grey value (0-255) to treat a region as unfilled after inpainting.",
    )
    parser.add_argument(
        "--model-url",
        type=str,
        default=MODEL_URL,
        help="Override URL for the TorchScript inpaint model.",
    )
    parser.add_argument(
        "--model-md5",
        type=str,
        default=MODEL_MD5,
        help="Expected MD5 for the TorchScript model.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Use a local checkpoint instead of downloading.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite output files if they exist.")
    parser.add_argument("--write-mask", action="store_true", help="Write derived masks next to outputs for debugging.")
    parser.add_argument("--horizontal-mode", action="store_true", help="Preset for horizontal bar repair: forces LaMa and writes masks.")
    parser.add_argument("--global-dark-fill", action="store_true", help="After horizontal repair, inpaint dark compression artifacts using LaMa.")
    parser.add_argument("--global-dark-threshold", type=int, default=35, help="Threshold (0-255) defining dark pixels for global fill.")
    parser.add_argument("--global-dark-dilate", type=int, default=5, help="Kernel size for smoothing the global dark mask.")
    parser.add_argument("--global-dark-min-ratio", type=float, default=0.002, help="Minimum area ratio for global dark components to keep.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_root: Path = args.input
    output_root: Path = args.output

    process_frames = not args.no_process
    if args.horizontal_mode:
        args.method = "lama"
        args.write_mask = True


    if process_frames:
        if not input_root.exists():
            raise SystemExit(f"Input path does not exist: {input_root}")
        image_paths = find_images(input_root)
        if not image_paths:
            raise SystemExit(f"No supported frames found under {input_root}")
    else:
        image_paths = []

    if input_root.is_file():
        output_root.parent.mkdir(parents=True, exist_ok=True)
    else:
        output_root.mkdir(parents=True, exist_ok=True)

    try:
        focus_ratio = parse_focus_ratio(args.focus_ratio)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    focus_scale = args.focus_scale
    if focus_ratio is None:
        focus_scale = 1.0
    else:
        if not (0.0 < focus_scale <= 1.0):
            raise SystemExit("focus-scale must be within (0, 1] when focus-ratio is set.")

    if process_frames:
        global_inpainter: Optional[LamaInpainter] = None
        if args.method == "lama":
            inpainter: BaseInpainter = LamaInpainter(
                device=args.device,
                model_url=args.model_url,
                model_md5=args.model_md5,
                model_path=args.model_path,
            )
            if args.global_dark_fill:
                global_inpainter = inpainter
        else:
            inpainter = OpenCVInpainter()
            if args.global_dark_fill:
                global_inpainter = LamaInpainter(
                    device=args.device,
                    model_url=args.model_url,
                    model_md5=args.model_md5,
                    model_path=args.model_path,
                )

        detection_kwargs = dict(
            threshold=args.threshold,
            min_component_ratio=args.min_component,
            edge_bias=args.edge_bias,
            dilate=args.dilate,
            erode=args.erode,
            focus_ratio=focus_ratio,
            focus_scale=focus_scale,
            max_bar_ratio=args.max_bar_ratio,
        )

        for index, frame_path in enumerate(tqdm(image_paths, desc="Processing frames")):
            relative = frame_path.name if input_root.is_file() else frame_path.relative_to(input_root)
            out_path = output_root / relative
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if out_path.exists() and not args.overwrite:
                continue

            image = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            if image is None:
                continue

            mask = detect_black_bars(image, **detection_kwargs)
            mask = remove_side_bars(mask)

            if mask.max() == 0:
                cv2.imwrite(str(out_path), image)
                if args.write_mask:
                    cv2.imwrite(str(out_path.with_name(out_path.stem + "_mask.png")), mask)
                continue

            mask_for_debug = mask.copy()
            result = image.copy()
            temporal_filled = None

            temporal_target = build_temporal_target(mask, max_bar_ratio=args.max_bar_ratio)
            if args.temporal_window > 0 and temporal_target.max() > 0:
                temporal_fill, temporal_valid = temporal_prefill(
                    index,
                    image_paths,
                    window=args.temporal_window,
                    align=args.temporal_align,
                    motion=args.temporal_motion,
                    detection_kwargs=detection_kwargs,
                    reference_img=image,
                    reference_mask=mask,
                    target_mask=temporal_target,
                )

                if temporal_fill is not None and temporal_valid is not None:
                    temporal_filled = temporal_valid & (temporal_target > 0)
                    if np.any(temporal_filled):
                        result[temporal_filled] = temporal_fill[temporal_filled]
                        mask[temporal_filled] = 0

            if mask.max() > 0:
                result = apply_inpainting(result, mask, inpainter, margin=args.margin)

            global_dark_mask = None
            if args.temporal_window > 0 and mask_for_debug.max() > 0:
                gray_after = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
                residual_mask_bool = (mask_for_debug > 0) & (gray_after <= np.clip(args.temporal_threshold, 0, 255))
                if temporal_filled is not None:
                    residual_mask_bool = np.logical_and(residual_mask_bool, np.logical_not(temporal_filled))
                if np.any(residual_mask_bool):
                    residual_target = build_temporal_target(
                        residual_mask_bool.astype(np.uint8) * 255, max_bar_ratio=args.max_bar_ratio
                    )
                    if residual_target.max() > 0:
                        temporal_fill, temporal_valid = temporal_prefill(
                            index,
                            image_paths,
                            window=args.temporal_window,
                            align=args.temporal_align,
                            motion=args.temporal_motion,
                            detection_kwargs=detection_kwargs,
                            reference_img=image,
                            reference_mask=mask_for_debug,
                            target_mask=residual_target,
                        )
                        if temporal_fill is not None and temporal_valid is not None:
                            extra = temporal_valid & (residual_target > 0)
                            if temporal_filled is not None:
                                extra = np.logical_and(extra, np.logical_not(temporal_filled))
                            if np.any(extra):
                                result[extra] = temporal_fill[extra]
                                temporal_filled = extra if temporal_filled is None else (temporal_filled | extra)

            if args.global_dark_fill:
                if global_inpainter is None:
                    raise SystemExit("--global-dark-fill requires LaMa; could not initialize inpainter.")
                global_dark_mask = build_global_dark_mask(
                    result,
                    mask_for_debug,
                    args.global_dark_threshold,
                    args.global_dark_dilate,
                    args.global_dark_min_ratio,
                )
                if global_dark_mask.max() > 0:
                    result = global_inpainter.inpaint(result, global_dark_mask)

            cv2.imwrite(str(out_path), result)
            if args.write_mask:
                debug_mask = mask_for_debug.copy()
                if temporal_filled is not None:
                    debug_mask[np.logical_and(temporal_filled, debug_mask > 0)] = 128
                if global_dark_mask is not None:
                    dark_bool = global_dark_mask > 0
                    debug_mask[np.logical_and(dark_bool, debug_mask == 0)] = 64
                cv2.imwrite(str(out_path.with_name(out_path.stem + "_mask.png")), debug_mask)

    if args.export_video:
        if args.reference_video is None:
            raise SystemExit("--reference-video is required when --export-video is used.")
        if not output_root.exists():
            raise SystemExit(f"Output frames directory does not exist: {output_root}")
        export_frames_with_audio(output_root, args.reference_video, args.export_video, ffmpeg_hint=args.ffmpeg_bin)



if __name__ == "__main__":
    main()
