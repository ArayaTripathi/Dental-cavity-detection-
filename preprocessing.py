from dataclasses import dataclass, asdict
from typing import Tuple, Dict, Any
import cv2
import numpy as np
from PIL import Image
import io


@dataclass
class PreprocessConfig:
    grayscale_standardize: bool = True
    apply_clahe: bool = True
    clahe_clip: float = 2.0
    clahe_grid: int = 8
    denoise: str = "bilateral"  # "none", "bilateral", "gaussian", "median"
    normalize_contrast: bool = False


def decode_image_bytes(raw_bytes: bytes) -> np.ndarray:
    """Decode uploaded image bytes into an 8-bit 3-channel BGR numpy array."""
    np_arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_UNCHANGED)

    if img is None:
        # Fallback to Pillow for formats OpenCV might not decode directly
        try:
            pil_img = Image.open(io.BytesIO(raw_bytes))
            pil_img = pil_img.convert("RGB")
            img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        except Exception as exc:
            raise ValueError(f"Unsupported or corrupted image file: {exc}") from exc

    # Normalize bit depth to uint8 if 16-bit
    if img.dtype == np.uint16:
        img = (img / 256).astype(np.uint8)
    elif img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)

    # Ensure 3-channel BGR
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    elif img.shape[2] == 1:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    return img


def preprocess_xray(
    image_bgr: np.ndarray, config: PreprocessConfig
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Preprocess a dental panoramic X-ray image before YOLO inference.

    Steps (configurable):
      1. Optional 1st-99th percentile contrast stretch.
      2. Optional grayscale luminance standardization (reduces color cast).
      3. Optional CLAHE (Contrast Limited Adaptive Histogram Equalization)
         to enhance enamel/dentin/caries boundaries.
      4. Optional edge-preserving or smoothing denoising.
    """
    h, w = image_bgr.shape[:2]
    work = image_bgr.copy()
    applied_steps = []

    if config.normalize_contrast:
        p_low, p_high = np.percentile(work, (1.0, 99.0))
        if p_high > p_low:
            work = np.clip((work.astype(np.float32) - p_low) * (255.0 / (p_high - p_low)), 0, 255).astype(np.uint8)
            applied_steps.append("percentile_contrast_stretch")

    if config.grayscale_standardize:
        gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
        applied_steps.append("grayscale_standardize")
    else:
        gray = None

    if config.apply_clahe:
        clip = float(np.clip(config.clahe_clip, 0.5, 8.0))
        grid = int(np.clip(config.clahe_grid, 2, 32))
        clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid))
        if gray is not None:
            gray = clahe.apply(gray)
        else:
            lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            l_ch = clahe.apply(l_ch)
            work = cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
        applied_steps.append(f"clahe(clip={clip:.1f},grid={grid}x{grid})")

    if gray is not None:
        work = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    denoise_mode = (config.denoise or "none").lower().strip()
    if denoise_mode == "bilateral":
        work = cv2.bilateralFilter(work, d=5, sigmaColor=35, sigmaSpace=35)
        applied_steps.append("bilateral_denoise")
    elif denoise_mode == "gaussian":
        work = cv2.GaussianBlur(work, (3, 3), 0)
        applied_steps.append("gaussian_denoise")
    elif denoise_mode == "median":
        work = cv2.medianBlur(work, 3)
        applied_steps.append("median_denoise")

    metadata = {
        "original_width": int(w),
        "original_height": int(h),
        "processed_width": int(work.shape[1]),
        "processed_height": int(work.shape[0]),
        "applied_steps": applied_steps,
        "config": asdict(config),
    }
    return work, metadata


def encode_png_base64_url(image_bgr: np.ndarray) -> str:
    """Encode a BGR numpy image as a base64 PNG data URL."""
    import base64

    success, buffer = cv2.imencode(".png", image_bgr)
    if not success:
        raise RuntimeError("Failed to encode image as PNG.")
    b64 = base64.b64encode(buffer.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"
