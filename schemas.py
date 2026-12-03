from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field as PydanticField


class Features(BaseModel):
    crop_type: str = PydanticField(..., examples=["Rice"])
    growth_stage: str = PydanticField(..., examples=["Mid-season"])
    soil_type: str = PydanticField(..., examples=["Clay Loam"])
    soil_moisture_pct: float = PydanticField(..., ge=0, le=100)
    air_temperature_c: float
    relative_humidity_pct: float = PydanticField(..., ge=0, le=100)
    rainfall_7d_mm: float = PydanticField(..., ge=0)
    solar_radiation_mj_m2: float = PydanticField(..., ge=0)
    wind_speed_ms: float = PydanticField(..., ge=0)
    et0_ref_evapotranspiration_mm: float = PydanticField(..., ge=0)
    etc_crop_evapotranspiration_mm: float = PydanticField(..., ge=0)
    eta_actual_evapotranspiration_mm: float = PydanticField(..., ge=0)
    evaporative_stress_index: float
    ndvi: float = PydanticField(..., ge=-1, le=1)
    vapor_pressure_deficit_kpa: float = PydanticField(..., ge=0)
    historical_stress_days_30d: int = PydanticField(..., ge=0, le=30)


class PredictRequest(BaseModel):
    features: Features
    field_id: Optional[int] = None


class UserRegisterRequest(BaseModel):
    full_name: str = PydanticField(..., min_length=2, max_length=120)
    mobile_number: str = PydanticField(..., min_length=10, max_length=20)
    password: str = PydanticField(..., min_length=6, max_length=128)


class UserLoginRequest(BaseModel):
    username: str = PydanticField(..., min_length=2, max_length=120)
    password: str = PydanticField(..., min_length=1, max_length=128)


class UserResponse(BaseModel):
    id: int
    full_name: str
    mobile_number: str
    role: str
    water_budget_m3: float
    created_at: datetime


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserResponse


class FieldCreateRequest(BaseModel):
    field_code: str = PydanticField(..., min_length=1, max_length=64)
    field_name: str = PydanticField(..., min_length=1, max_length=150)
    area: float = PydanticField(..., gt=0)
    area_unit: Literal["hectares", "acres"] = "hectares"
    features: Features
    predict_now: bool = True


class FieldUpdateRequest(BaseModel):
    field_code: str = PydanticField(..., min_length=1, max_length=64)
    field_name: str = PydanticField(..., min_length=1, max_length=150)
    area: float = PydanticField(..., gt=0)
    area_unit: Literal["hectares", "acres"] = "hectares"
    features: Features
    predict_now: bool = True


class WaterAllocationRequest(BaseModel):
    allocated_water_m3: float = PydanticField(..., ge=0)
    irrigation_status: Literal["Pending", "Scheduled", "Irrigated"] = "Scheduled"


class WaterBudgetRequest(BaseModel):
    total_water_m3: float = PydanticField(..., ge=0)


class PredictionSummary(BaseModel):
    id: int
    predicted_stress_level: str
    risk_category: str
    predicted_stress_index_0_to_100: float
    confidence_probability: float
    class_probabilities: dict[str, float]
    irrigation_priority_recommendation: str
    predicted_at: datetime


class PrioritySummary(BaseModel):
    risk_level: str
    priority_score: float
    priority_tier: str
    estimated_water_need_m3: float
    recommended_action: str
    calculated_at: datetime


class FieldResponse(BaseModel):
    id: int
    user_id: Optional[int] = None
    field_code: str
    field_name: str
    area: float
    area_unit: str
    allocated_water_m3: float
    irrigation_status: str
    created_at: datetime
    updated_at: datetime
    features: Features
    prediction: Optional[PredictionSummary] = None
    priority: Optional[PrioritySummary] = None


class PredictionHistoryItem(BaseModel):
    id: int
    field_id: Optional[int] = None
    field_code: Optional[str] = None
    field_name: Optional[str] = None
    predicted_stress_level: str
    risk_category: str
    predicted_stress_index_0_to_100: float
    confidence_probability: float
    class_probabilities: dict[str, float]
    recommendation: str
    input_features: dict
    predicted_at: datetime


class IrrigationPriorityItem(BaseModel):
    field_id: int
    field_code: str
    field_name: str
    crop_type: str
    soil_moisture_pct: float
    risk_level: str
    stress_index: Optional[float] = None
    priority_score: float
    priority_tier: str
    estimated_water_need_m3: float
    allocated_water_m3: float
    irrigation_status: str
    recommended_action: str
    calculated_at: datetime
