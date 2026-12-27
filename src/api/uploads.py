"""Upload size, media-type, and image-header validation."""

import os
from io import BytesIO

import cv2
import numpy as np
from fastapi import HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

# Preserve Pillow's safety-checking opener before Ultralytics installs its HEIF
# convenience wrapper, which otherwise retries unsafe headers as optional HEIF.
_PIL_IMAGE_OPEN = Image.open

MAX_UPLOAD_SIZE = max(
    64 * 1024,
    min(int(os.environ.get("SECURECOATING_MAX_UPLOAD_BYTES", 10 * 1024 * 1024)), 50 * 1024 * 1024),
)
MAX_REQUEST_SIZE = MAX_UPLOAD_SIZE + 1024 * 1024  # bounded multipart envelope overhead
MAX_IMAGE_PIXELS = max(
    1,
    min(int(os.environ.get("SECURECOATING_MAX_IMAGE_PIXELS", 8_000_000)), 50_000_000),
)
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "BMP", "TIFF"}
ALLOWED_IMAGE_MIME_TYPES = {
    "image/jpeg", "image/png", "image/bmp", "image/tiff", "application/octet-stream"
}


def _decode_upload(file_bytes: bytes) -> np.ndarray:
    """Validate image headers/dimensions before allocating the decoded array."""
    try:
        with _PIL_IMAGE_OPEN(BytesIO(file_bytes)) as header:
            if header.format not in ALLOWED_IMAGE_FORMATS:
                raise HTTPException(status_code=415, detail="Unsupported image format")
            width, height = header.size
            if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    status_code=413,
                    detail="Decoded image dimensions exceed the safety limit",
                )
            header.verify()
    except HTTPException:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Invalid or unsafe image payload") from exc

    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Could not decode uploaded image")
    if image.shape[0] * image.shape[1] > MAX_IMAGE_PIXELS:
        raise HTTPException(status_code=413, detail="Decoded image dimensions exceed the safety limit")
    return image


async def _read_upload_limited(upload: UploadFile) -> bytes:
    """Read an upload incrementally so the payload limit is enforced before allocation."""
    if upload.content_type and upload.content_type.lower() not in ALLOWED_IMAGE_MIME_TYPES:
        raise HTTPException(status_code=415, detail="Unsupported image media type")
    payload = bytearray()
    total = 0
    chunk_size = 1024 * 1024
    while True:
        chunk = await upload.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_UPLOAD_SIZE:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded image exceeds maximum payload limit of {MAX_UPLOAD_SIZE // (1024 * 1024)}MB."
            )
        payload.extend(chunk)
    return bytes(payload)
