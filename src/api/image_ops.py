"""Pure image helpers for inspection overlays, previews, and confidence matching."""

from typing import Any, Dict, Optional

import cv2
import numpy as np

_AI_OVERLAY_COLORS = (
    (0, 220, 255),
    (40, 90, 255),
    (0, 210, 160),
    (90, 70, 255),
    (0, 160, 255),
)


def _bounded_preview(image: np.ndarray, max_edge: int = 1280) -> np.ndarray:
    """Return a bounded BGR preview without changing the acquired source array."""
    height, width = image.shape[:2]
    scale = min(1.0, max_edge / max(height, width))
    if scale >= 1.0:
        return image.copy()
    return cv2.resize(
        image,
        (max(1, int(width * scale)), max(1, int(height * scale))),
        interpolation=cv2.INTER_AREA,
    )


def render_model_input_preview(image: np.ndarray, image_size: int) -> np.ndarray:
    """Render the letterboxed optical tensor geometry used by the YOLO paths."""
    height, width = image.shape[:2]
    scale = min(image_size / height, image_size / width)
    resized_width = max(1, int(width * scale))
    resized_height = max(1, int(height * scale))
    resized = cv2.resize(
        image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR
    )
    canvas = np.full((image_size, image_size, 3), 114, dtype=np.uint8)
    top = (image_size - resized_height) // 2
    left = (image_size - resized_width) // 2
    canvas[top:top + resized_height, left:left + resized_width] = resized
    return canvas


def _encode_artifact_jpeg(image: np.ndarray) -> Optional[bytes]:
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok or encoded.nbytes > 3 * 1024 * 1024:
        return None
    return encoded.tobytes()


def _published_label_heatmap(raw_preview: np.ndarray, binary: np.ndarray) -> np.ndarray:
    """Distance-transform heatmap of a published mask. Not model confidence."""
    distance = cv2.distanceTransform(binary.astype(np.uint8), cv2.DIST_L2, 5)
    peak = float(distance.max())
    if peak > 0:
        normalized = np.clip(distance / peak * 255.0, 0, 255).astype(np.uint8)
    else:
        normalized = np.zeros(binary.shape, dtype=np.uint8)
    colormap = getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET)
    heat = cv2.applyColorMap(normalized, colormap)
    heat[~binary] = 0
    blended = cv2.addWeighted(raw_preview, 0.42, heat, 0.58, 0)
    contours, _ = cv2.findContours(
        binary.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(blended, contours, -1, (255, 255, 255), 1)
    return blended


def _draw_ai_overlay(
    raw_preview: np.ndarray,
    defects: list[Dict[str, Any]],
    seg_mask: Optional[np.ndarray],
    source_width: int,
) -> np.ndarray:
    """Fill predicted regions, then draw boxes. This is model output, not GT."""
    canvas = raw_preview.copy()
    scale = canvas.shape[1] / max(1, int(source_width))
    if seg_mask is not None and getattr(seg_mask, "size", 0):
        mask_preview = cv2.resize(
            seg_mask.astype(np.uint8),
            (canvas.shape[1], canvas.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
        class_ids = [int(class_id) for class_id in np.unique(mask_preview) if int(class_id) > 0]
        for class_id in class_ids:
            region = mask_preview == class_id
            if not np.any(region):
                continue
            color = _AI_OVERLAY_COLORS[(class_id - 1) % len(_AI_OVERLAY_COLORS)]
            tint = np.zeros_like(canvas)
            tint[region] = color
            canvas[region] = cv2.addWeighted(canvas[region], 0.58, tint[region], 0.42, 0)
            contours, _ = cv2.findContours(
                region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(canvas, contours, -1, color, 2)
    for defect in defects:
        bbox = defect.get("bbox") or []
        if len(bbox) != 4:
            continue
        x, y, box_width, box_height = (int(round(float(v) * scale)) for v in bbox)
        x2 = min(canvas.shape[1] - 1, max(x + 1, x + box_width))
        y2 = min(canvas.shape[0] - 1, max(y + 1, y + box_height))
        x = max(0, min(x, canvas.shape[1] - 1))
        y = max(0, min(y, canvas.shape[0] - 1))
        cv2.rectangle(canvas, (x, y), (x2, y2), (0, 220, 255), 2)
        confidence = defect.get("confidence")
        label = str(defect.get("class_name", "unknown"))
        if isinstance(confidence, (int, float)):
            label += f" {confidence:.3f}"
        cv2.putText(
            canvas,
            label,
            (x, max(18, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (0, 220, 255),
            1,
            cv2.LINE_AA,
        )
    return canvas


def _attach_confidences(defects: list, detections: list) -> list:
    """Attach confidence only when class and bbox overlap identify the same instance."""
    if not detections:
        for d in defects:
            d.setdefault("confidence", None)
        return defects

    matched_dets = set()
    for d in defects:
        defect_box = d.get("bbox", [])
        if len(defect_box) != 4:
            d["confidence"] = None
            continue
        dx1, dy1, dw, dh = map(float, defect_box)
        dx2, dy2 = dx1 + max(0.0, dw), dy1 + max(0.0, dh)
        d_class = d.get("class_name", "")

        best_conf = None
        best_iou = 0.0
        best_idx = -1

        for i, det in enumerate(detections):
            if i in matched_dets:
                continue
            if det.get("class_name", "") != d_class:
                continue

            box = det.get("box", [0, 0, 0, 0])
            if len(box) == 4:
                bx1, by1, bx2, by2 = map(float, box)
                ix1, iy1 = max(dx1, bx1), max(dy1, by1)
                ix2, iy2 = min(dx2, bx2), min(dy2, by2)
                intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                union = max(0.0, dw * dh) + max(0.0, (bx2 - bx1) * (by2 - by1)) - intersection
                iou = intersection / union if union > 0 else 0.0
                if iou >= 0.10 and iou > best_iou:
                    best_iou = iou
                    best_conf = float(det.get("confidence", 0.0))
                    best_idx = i

        if best_idx >= 0:
            matched_dets.add(best_idx)
            d["confidence"] = round(best_conf, 4) if best_conf is not None else None
        else:
            d["confidence"] = None

    return defects
