"""Request-independent response models for the public inspection API."""

from typing import Dict, Optional

from pydantic import BaseModel, Field


class InspectionResponse(BaseModel):
    part_id: str
    batch_id: str
    run_id: str
    status: str
    passed: bool
    reject_reasons: list = Field(default_factory=list)
    latency_ms: float
    defects_found: list = Field(default_factory=list)
    fallback_active: bool
    system_state: str
    gate_action: str
    engine: str
    model_version: str = "2.0.0"
    detections: list = Field(default_factory=list)
    sample_name: Optional[str] = None
    published_classes: list = Field(default_factory=list)


class HealthResponse(BaseModel):
    model_config = {"protected_namespaces": ()}

    status: str
    device: str
    model_version: str
    onnx_available: bool
    yolo_available: bool = False
    primary_engine: str = "unknown"
    hardware_profile: str = "unknown"
    requested_hardware_profile: str = "unknown"
    inference_precision: str = "unknown"
    inference_imgsz: int = 0
    inference_fallback_reason: Optional[str] = None
    system_state: str
    sensors: Dict[str, str]
