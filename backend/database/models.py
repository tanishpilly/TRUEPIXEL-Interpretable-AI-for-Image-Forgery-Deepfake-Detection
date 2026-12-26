"""SQLAlchemy ORM models for TRUEPIXEL investigations."""

from __future__ import annotations

from datetime import datetime, timezone
from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import relationship

from backend.database.db import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Investigation(Base):
    __tablename__ = "investigations"

    id = Column(String(36), primary_key=True, index=True)
    filename = Column(String(255), nullable=False)
    sha256 = Column(String(64), nullable=False, index=True)
    perceptual_hash = Column(String(32), nullable=True)
    mime_type = Column(String(64), nullable=False)
    image_format = Column(String(32), nullable=False)
    width = Column(Integer, nullable=False)
    height = Column(Integer, nullable=False)
    file_size_bytes = Column(Integer, nullable=False)
    source_type = Column(String(32), default="user_upload", nullable=False)  # user_upload | dataset_sample | sandbox_generated
    sandbox_action = Column(String(64), nullable=True)
    image_rel_path = Column(String(255), nullable=False)
    thumbnail_rel_path = Column(String(255), nullable=True)
    status = Column(String(32), default="completed", nullable=False)
    final_verdict = Column(String(64), default="Inconclusive", nullable=False)
    verdict_summary = Column(Text, nullable=True)
    metadata_json = Column(Text, nullable=True)
    provenance_json = Column(Text, nullable=True)
    fusion_json = Column(Text, nullable=True)
    uncertainty_json = Column(Text, nullable=True)
    graph_json = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False, index=True)

    detectors = relationship("DetectorResult", back_populates="investigation", cascade="all, delete-orphan")
    forensics = relationship("ForensicResult", back_populates="investigation", cascade="all, delete-orphan")
    cross_exams = relationship("CrossExamRun", back_populates="investigation", cascade="all, delete-orphan")
    counterfactuals = relationship("CounterfactualRun", back_populates="investigation", cascade="all, delete-orphan")
    reports = relationship("ReportRecord", back_populates="investigation", cascade="all, delete-orphan")


class DetectorResult(Base):
    __tablename__ = "detector_results"

    id = Column(Integer, primary_key=True, autoincrement=True)
    investigation_id = Column(String(36), ForeignKey("investigations.id"), nullable=False, index=True)
    detector_name = Column(String(64), nullable=False)  # forgery_detector | ai_generated_detector
    model_version = Column(String(128), nullable=False)
    status = Column(String(32), nullable=False)  # completed | unavailable | error
    predicted_label = Column(String(64), nullable=True)
    score = Column(Float, nullable=True)  # Probability of positive (tampered / ai_generated) class
    probabilities_json = Column(Text, nullable=True)
    heatmap_rel_path = Column(String(255), nullable=True)
    heatmap_type = Column(String(64), nullable=True)  # model_attention_map | none
    explanation = Column(Text, nullable=True)
    limitations_json = Column(Text, nullable=True)
    inference_ms = Column(Float, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    investigation = relationship("Investigation", back_populates="detectors")


class ForensicResult(Base):
    __tablename__ = "forensic_results"

    id = Column(Integer, primary_key=True, autoincrement=True)
    investigation_id = Column(String(36), ForeignKey("investigations.id"), nullable=False, index=True)
    test_name = Column(String(64), nullable=False)  # noise | compression_ela | metadata | edge | copy_move | integrity
    status = Column(String(32), nullable=False)
    signal_score = Column(Float, nullable=True)  # 0..1 normalized anomaly indicator (experimental, NOT calibrated prob)
    indicator_level = Column(String(32), nullable=False)  # low | moderate | elevated | info | unavailable
    summary = Column(Text, nullable=False)
    metrics_json = Column(Text, nullable=True)
    overlay_rel_path = Column(String(255), nullable=True)
    map_type = Column(String(64), nullable=True)  # experimental_anomaly_map | edge_map | copy_move_match_map | none
    suspicious_regions_json = Column(Text, nullable=True)
    limitations_json = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    investigation = relationship("Investigation", back_populates="forensics")


class CrossExamRun(Base):
    __tablename__ = "cross_exam_runs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    investigation_id = Column(String(36), ForeignKey("investigations.id"), nullable=False, index=True)
    detector_name = Column(String(64), nullable=False)
    model_version = Column(String(128), nullable=False)
    baseline_label = Column(String(64), nullable=False)
    baseline_prob = Column(Float, nullable=False)
    stability_score = Column(Float, nullable=False)
    consistency_rate = Column(Float, nullable=False)
    mean_abs_delta = Column(Float, nullable=False)
    max_abs_delta = Column(Float, nullable=False)
    localization_stability = Column(Float, nullable=True)
    prediction_flips = Column(Integer, nullable=False)
    summary = Column(Text, nullable=False)
    transforms_json = Column(Text, nullable=False)
    limitations_json = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    investigation = relationship("Investigation", back_populates="cross_exams")


class CounterfactualRun(Base):
    __tablename__ = "counterfactual_runs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    investigation_id = Column(String(36), ForeignKey("investigations.id"), nullable=False, index=True)
    detector_name = Column(String(64), nullable=False)
    mask_method = Column(String(64), nullable=False)
    region_json = Column(Text, nullable=False)
    original_label = Column(String(64), nullable=False)
    original_prob = Column(Float, nullable=False)
    masked_label = Column(String(64), nullable=False)
    masked_prob = Column(Float, nullable=False)
    delta_prob = Column(Float, nullable=False)
    overlay_rel_path = Column(String(255), nullable=True)
    comparison_json = Column(Text, nullable=True)
    explanation = Column(Text, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    investigation = relationship("Investigation", back_populates="counterfactuals")


class ReportRecord(Base):
    __tablename__ = "reports"

    id = Column(Integer, primary_key=True, autoincrement=True)
    investigation_id = Column(String(36), ForeignKey("investigations.id"), nullable=False, index=True)
    format = Column(String(16), nullable=False)
    file_rel_path = Column(String(255), nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    investigation = relationship("Investigation", back_populates="reports")


class MultimodalInvestigation(Base):
    """Additive TRUEPIXEL V2 table for generator attribution, video, and audio cases."""
    __tablename__ = "multimodal_investigations"

    id = Column(String(36), primary_key=True, index=True)
    modality = Column(String(32), nullable=False, index=True)  # generator_attribution | video | audio
    filename = Column(String(255), nullable=False)
    sha256 = Column(String(64), nullable=False, index=True)
    file_size_bytes = Column(Integer, nullable=False)
    media_rel_path = Column(String(255), nullable=True)
    status = Column(String(32), default="processing", nullable=False)  # processing | completed | failed | partial_model_unavailable
    final_verdict = Column(String(128), default="INCONCLUSIVE", nullable=False)
    primary_score = Column(Float, nullable=True)
    model_version = Column(String(180), nullable=True)
    summary = Column(Text, nullable=True)
    result_json = Column(Text, nullable=True)
    report_rel_path = Column(String(255), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False, index=True)
