"""Pydantic schemas for TRUEPIXEL API requests and responses."""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class RegionBox(BaseModel):
    x: float = Field(0.25, ge=0.0, le=0.98)
    y: float = Field(0.25, ge=0.0, le=0.98)
    w: float = Field(0.25, ge=0.02, le=1.0)
    h: float = Field(0.25, ge=0.02, le=1.0)


class CrossExamRequest(BaseModel):
    investigation_id: str
    detector: str = "forgery_detector"


class CounterfactualRequest(BaseModel):
    investigation_id: str
    region: RegionBox
    mask_method: str = Field("compare_all", description="blur | mean_fill | noise_fill | gray_patch | compare_all")
    detector: str = "forgery_detector"


class SandboxRequest(BaseModel):
    investigation_id: str | None = None
    sample_id: str | None = None
    operation: str = Field(..., description="copy_move | paste_object | remove_region | compress")
    region: RegionBox = Field(default_factory=lambda: RegionBox(x=0.12, y=0.18, w=0.22, h=0.22))
    target_x: float = Field(0.58, ge=0.0, le=0.95)
    target_y: float = Field(0.48, ge=0.0, le=0.95)
    quality: int = Field(35, ge=10, le=95)
    auto_analyze: bool = True


class SampleAnalyzeRequest(BaseModel):
    sample_id: str


class DatasetInspectRequest(BaseModel):
    casia_archive: str | None = None
    genimage_segment: str | None = None
