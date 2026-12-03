from datetime import datetime
from typing import Optional

from sqlalchemy import (
    JSON,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database import Base


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    full_name: Mapped[str] = mapped_column(String(120), nullable=False, unique=True, index=True)
    mobile_number: Mapped[str] = mapped_column(String(20), nullable=False, unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(String(40), nullable=False, default="farmer")
    water_budget_m3: Mapped[float] = mapped_column(Float, nullable=False, default=2500.0)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, server_default=func.now(), onupdate=func.now()
    )

    fields: Mapped[list["Field"]] = relationship("Field", back_populates="owner")
    predictions: Mapped[list["StressPrediction"]] = relationship("StressPrediction", back_populates="user")


class Field(Base):
    __tablename__ = "fields"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True
    )
    field_code: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    field_name: Mapped[str] = mapped_column(String(150), nullable=False)
    area: Mapped[float] = mapped_column(Float, nullable=False)
    area_unit: Mapped[str] = mapped_column(String(20), nullable=False, default="hectares")
    soil_type: Mapped[str] = mapped_column(String(60), nullable=False)
    allocated_water_m3: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    irrigation_status: Mapped[str] = mapped_column(String(40), nullable=False, default="Pending")
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, server_default=func.now(), onupdate=func.now()
    )

    owner: Mapped[Optional["User"]] = relationship("User", back_populates="fields")
    crop_records: Mapped[list["CropData"]] = relationship(
        "CropData", back_populates="field", cascade="all, delete-orphan"
    )
    environment_records: Mapped[list["EnvironmentData"]] = relationship(
        "EnvironmentData", back_populates="field", cascade="all, delete-orphan"
    )
    predictions: Mapped[list["StressPrediction"]] = relationship(
        "StressPrediction", back_populates="field", cascade="all, delete-orphan"
    )
    priority: Mapped[Optional["IrrigationPriority"]] = relationship(
        "IrrigationPriority", back_populates="field", uselist=False, cascade="all, delete-orphan"
    )


class CropData(Base):
    __tablename__ = "crop_data"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    field_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("fields.id", ondelete="CASCADE"), nullable=False, index=True
    )
    crop_type: Mapped[str] = mapped_column(String(60), nullable=False, index=True)
    growth_stage: Mapped[str] = mapped_column(String(60), nullable=False)
    ndvi: Mapped[float] = mapped_column(Float, nullable=False)
    historical_stress_days_30d: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    recorded_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, server_default=func.now(), onupdate=func.now()
    )

    field: Mapped["Field"] = relationship("Field", back_populates="crop_records")


class EnvironmentData(Base):
    __tablename__ = "environment_data"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    field_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("fields.id", ondelete="CASCADE"), nullable=False, index=True
    )
    soil_moisture_pct: Mapped[float] = mapped_column(Float, nullable=False)
    air_temperature_c: Mapped[float] = mapped_column(Float, nullable=False)
    relative_humidity_pct: Mapped[float] = mapped_column(Float, nullable=False)
    rainfall_7d_mm: Mapped[float] = mapped_column(Float, nullable=False)
    solar_radiation_mj_m2: Mapped[float] = mapped_column(Float, nullable=False)
    wind_speed_ms: Mapped[float] = mapped_column(Float, nullable=False)
    et0_ref_evapotranspiration_mm: Mapped[float] = mapped_column(Float, nullable=False)
    etc_crop_evapotranspiration_mm: Mapped[float] = mapped_column(Float, nullable=False)
    eta_actual_evapotranspiration_mm: Mapped[float] = mapped_column(Float, nullable=False)
    evaporative_stress_index: Mapped[float] = mapped_column(Float, nullable=False)
    vapor_pressure_deficit_kpa: Mapped[float] = mapped_column(Float, nullable=False)
    recorded_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, server_default=func.now(), index=True)

    field: Mapped["Field"] = relationship("Field", back_populates="environment_records")


class StressPrediction(Base):
    __tablename__ = "stress_predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    field_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("fields.id", ondelete="CASCADE"), nullable=True, index=True
    )
    user_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True
    )
    input_features_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    predicted_stress_level: Mapped[str] = mapped_column(String(30), nullable=False)
    risk_category: Mapped[str] = mapped_column(String(20), nullable=False, index=True)
    stress_index: Mapped[float] = mapped_column(Float, nullable=False)
    confidence_probability: Mapped[float] = mapped_column(Float, nullable=False)
    class_probabilities_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    recommendation: Mapped[str] = mapped_column(String(255), nullable=False)
    predicted_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, server_default=func.now(), index=True)

    field: Mapped[Optional["Field"]] = relationship("Field", back_populates="predictions")
    user: Mapped[Optional["User"]] = relationship("User", back_populates="predictions")


class IrrigationPriority(Base):
    __tablename__ = "irrigation_priority"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    field_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("fields.id", ondelete="CASCADE"), nullable=False, unique=True
    )
    prediction_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("stress_predictions.id", ondelete="SET NULL"), nullable=True
    )
    risk_level: Mapped[str] = mapped_column(String(20), nullable=False, index=True)
    priority_score: Mapped[float] = mapped_column(Float, nullable=False, index=True)
    priority_tier: Mapped[str] = mapped_column(String(30), nullable=False)
    estimated_water_need_m3: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    recommended_action: Mapped[str] = mapped_column(Text, nullable=False)
    calculated_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, server_default=func.now(), onupdate=func.now()
    )

    field: Mapped["Field"] = relationship("Field", back_populates="priority")

    __table_args__ = (
        Index("idx_priority_score_desc", "priority_score"),
    )
