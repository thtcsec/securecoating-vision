"""Bounded dataset basename and published classification-label helpers."""

import csv
import os
from pathlib import Path
from typing import Dict, List

from fastapi import HTTPException

CLASSIFICATION_FLAG_COLUMNS = (
    "Surface_Crack",
    "Delamination",
    "Pinhole",
    "unclassified",
)


def _safe_dataset_basename(sample_name: str) -> str:
    safe_name = os.path.basename(sample_name)
    if safe_name != sample_name or len(sample_name) > 255:
        raise HTTPException(status_code=422, detail="sample_name must be a bounded basename")
    return safe_name


def _scan_image_names(directory: Path, limit: int = 50_000) -> list[str]:
    names: list[str] = []
    if not directory.is_dir():
        return names
    with os.scandir(directory) as entries:
        for entry in entries:
            if entry.is_file() and entry.name.lower().endswith(
                (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
            ):
                names.append(entry.name)
                if len(names) >= limit:
                    break
    return names


def _parse_classification_csv(path: Path) -> Dict[str, List[str]]:
    mapping: Dict[str, List[str]] = {}
    if not path.is_file():
        return mapping
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                filename = os.path.basename(str(row.get("file_name") or ""))
                if not filename or filename != str(row.get("file_name") or ""):
                    continue
                flags = [
                    column
                    for column in CLASSIFICATION_FLAG_COLUMNS
                    if str(row.get(column, "")).strip() in {"1", "true", "True"}
                ]
                mapping[filename] = flags
    except (OSError, csv.Error, UnicodeError):
        return {}
    return mapping
