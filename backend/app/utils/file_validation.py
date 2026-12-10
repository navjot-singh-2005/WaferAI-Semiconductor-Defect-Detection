from pathlib import Path
from typing import Dict, Optional, Tuple
import io
import logging
import math

import numpy as np
from fastapi import HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from app.core.config import (
    ALLOWED_CONTENT_TYPES,
    ALLOWED_EXTENSIONS,
    ALLOWED_PIL_FORMATS,
    MAX_FILE_SIZE_BYTES,
)
from app.services.preprocessing import decode_bytes_to_rgb, detect_input_domain

logger = logging.getLogger("waferai.validation")

MIN_IMAGE_DIMENSION = 16
MAX_IMAGE_DIMENSION = 32768
UNSUPPORTED_IMAGE_TITLE = "Unsupported Image"
UNSUPPORTED_IMAGE_MESSAGE = (
    "This image is not recognized as a supported semiconductor wafer or microscopy image. "
    "Please upload a valid wafer map or semiconductor microscopy image."
)


def validate_semiconductor_domain_bytes(raw_bytes: bytes, filename: str = "upload") -> Dict[str, object]:
    """
    Performs strict pre-inference image domain verification.
    Rejects unrelated photographs (fruits, animals, cars, selfies, landscapes, random noise)
    with HTTP 422 BEFORE any PyTorch model or Grad-CAM execution.
    """
    original_rgb, _, _ = decode_bytes_to_rgb(raw_bytes)

    domain_info = detect_input_domain(original_rgb)
    if not bool(domain_info.get("supported", False)):
        logger.warning(
            "Rejected unsupported image '%s' before inference (input_domain=%s).",
            filename,
            domain_info.get("input_domain"),
        )
        raise HTTPException(
            status_code=422,
            detail={
                "error": UNSUPPORTED_IMAGE_TITLE,
                "code": "unsupported_image_domain",
                "message": UNSUPPORTED_IMAGE_MESSAGE,
                "input_domain": "unsupported",
            },
        )
    return domain_info


def validate_optional_threshold(value: Optional[float], name: str = "threshold") -> Optional[float]:
    """Rejects NaN, Inf, or non-positive thresholds with a clear 400 error."""
    if value is None:
        return None
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid {name} '{value}': threshold must be a finite positive number.",
        )
    return fval


async def validate_and_read_image(file: UploadFile) -> Tuple[bytes, str]:
    """
    Validates uploaded image extension, MIME type, file size, and PIL readability.
    Returns (raw_bytes, sanitized_filename).
    """
    if not file or not file.filename:
        raise HTTPException(status_code=400, detail="No image file provided.")

    filename = Path(file.filename).name
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file extension '{ext}'. Allowed formats: PNG, JPG, JPEG, WEBP, BMP, TIFF.",
        )

    if file.content_type and file.content_type.lower() not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail=(
                f"Unsupported content type '{file.content_type}'. "
                "Allowed image formats: PNG, JPG, JPEG, WEBP, BMP, TIFF."
            ),
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File size exceeds maximum limit of {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB.",
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img_format = (img.format or "").upper()
            if img_format and img_format not in ALLOWED_PIL_FORMATS:
                raise HTTPException(
                    status_code=415,
                    detail=f"Unsupported decoded image format '{img_format}'. Allowed: PNG, JPEG, WEBP, BMP, TIFF.",
                )
            img.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()
            width, height = img.size
            if min(width, height) < MIN_IMAGE_DIMENSION or max(width, height) > MAX_IMAGE_DIMENSION:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Unsupported image dimensions ({width}x{height}). "
                        f"Expected dimensions between {MIN_IMAGE_DIMENSION}px and {MAX_IMAGE_DIMENSION}px."
                    ),
                )
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Corrupted or invalid image file: {exc}",
        ) from exc

    return raw_bytes, filename
