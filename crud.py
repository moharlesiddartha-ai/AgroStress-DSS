from typing import Optional
from sqlalchemy import func
from sqlalchemy.orm import Session

from auth import hash_password, verify_password
from models import (
    CropData,
    EnvironmentData,
    Field,
    IrrigationPriority,
    StressPrediction,
    User,
)
from schemas import (
    Features,
    FieldCreateRequest,
    FieldResponse,
    FieldUpdateRequest,
    IrrigationPriorityItem,
    PredictionHistoryItem,
    PredictionSummary,
    PrioritySummary,
    UserRegisterRequest,
)


def map_stress_level_to_risk(stress_level: str) -> str:
    """Normalize ML classifier labels (Low, Moderate, Severe) to Low, Medium, High."""
    lvl = (stress_level or "").strip().lower()
    if lvl in {"severe", "high"}:
        return "High"
    if lvl in {"moderate", "medium"}:
        return "Medium"
    return "Low"


def area_in_hectares(area: float, area_unit: str) -> float:
    return area * 0.404686 if area_unit == "acres" else area


def estimate_field_water_need_m3(
    area: float,
    area_unit: str,
    soil_moisture_pct: float,
    growth_stage: str,
    etc_mm: float,
    risk_category: str,
) -> float:
    """Estimate irrigation volume in m^3 from area, soil moisture deficit, crop demand, and risk."""
    hectares = area_in_hectares(area, area_unit)
    target_moisture = 28.0 if growth_stage == "Mid-season" else 24.0
    moisture_deficit = max(0.0, target_moisture - soil_moisture_pct)

    if risk_category == "Low" and moisture_deficit <= 2.0:
        return 0.0

    demand_multiplier = 1.15 if risk_category == "High" else 1.0 if risk_category == "Medium" else 0.8
    base_volume = hectares * (moisture_deficit * 14.0 + max(0.0, etc_mm) * 10.0) * demand_multiplier
    return float(round(max(0.0, base_volume)))


def compute_priority_metrics(
    field: Field,
    crop: CropData,
    env: EnvironmentData,
    prediction: StressPrediction,
    remaining_water_m3: float,
    total_high_risk_need_m3: float,
) -> dict:
    """Calculate explicit multi-factor irrigation priority score, tier, and recommended action."""
    risk_level = prediction.risk_category
    stress_index = float(prediction.stress_index)
    moisture = float(env.soil_moisture_pct)

    # 1. ML Prediction Component (max 50)
    level_base = 30.0 if risk_level == "High" else 18.0 if risk_level == "Medium" else 5.0
    ml_component = level_base + (min(100.0, max(0.0, stress_index)) / 100.0) * 20.0

    # 2. Soil Moisture Deficit Component (max 30)
    moisture_deficit_ratio = min(1.0, max(0.0, (35.0 - moisture) / 30.0))
    moisture_component = moisture_deficit_ratio * 30.0

    # 3. Crop Growth Stage Sensitivity (max 10)
    stage_weights = {"Mid-season": 10.0, "Development": 8.0, "Initial": 5.0, "Late-season": 3.0}
    stage_component = stage_weights.get(crop.growth_stage, 5.0)

    # 4. Water Availability Condition (max 10)
    constrained = total_high_risk_need_m3 > remaining_water_m3
    if constrained:
        water_component = 10.0 if (risk_level == "High" and moisture < 15.0) else 7.0 if risk_level == "High" else 2.0
    else:
        water_component = 10.0 if risk_level == "High" else 7.0 if risk_level == "Medium" else 3.0

    score = round(ml_component + moisture_component + stage_component + water_component, 1)
    est_need = estimate_field_water_need_m3(
        field.area,
        field.area_unit,
        moisture,
        crop.growth_stage,
        env.etc_crop_evapotranspiration_mm,
        risk_level,
    )

    tier = "Low"
    action = f"Monitor moisture ({moisture:.1f}%). No immediate irrigation needed."

    if risk_level == "High" or score >= 70.0:
        tier = "Urgent"
        if remaining_water_m3 <= 0 and field.allocated_water_m3 <= 0:
            action = (
                f"Immediate priority, but 0 m³ unallocated water remains. "
                f"Reallocate ~{int(est_need)} m³ from lower-risk plots."
            )
        elif constrained:
            action = (
                f"Immediate targeted/deficit irrigation (~{int(round(est_need * 0.75))}–{int(est_need)} m³) "
                f"due to constrained water supply."
            )
        else:
            action = (
                f"Immediate irrigation recommended (~{int(est_need)} m³) — "
                f"high ML stress & {moisture:.1f}% soil moisture."
            )
    elif risk_level == "Medium" or score >= 45.0:
        tier = "Medium"
        if constrained:
            action = (
                f"Hold / schedule light irrigation (~{int(round(est_need * 0.6))} m³) "
                f"after high-risk fields are covered."
            )
        else:
            action = f"Schedule irrigation within 24–48h (~{int(est_need)} m³) and monitor soil moisture."

    return {
        "risk_level": risk_level,
        "priority_score": score,
        "priority_tier": tier,
        "estimated_water_need_m3": est_need,
        "recommended_action": action,
    }


# --- User CRUD ---

def get_user_by_username(db: Session, username: str) -> Optional[User]:
    return db.query(User).filter(func.lower(User.full_name) == username.strip().lower()).first()


def get_user_by_mobile(db: Session, mobile_number: str) -> Optional[User]:
    return db.query(User).filter(User.mobile_number == mobile_number.strip()).first()


def create_user(db: Session, payload: UserRegisterRequest) -> User:
    user = User(
        full_name=payload.full_name.strip(),
        mobile_number=payload.mobile_number.strip(),
        password_hash=hash_password(payload.password),
        role="farmer",
        water_budget_m3=2500.0,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def authenticate_user(db: Session, username: str, password: str) -> Optional[User]:
    user = get_user_by_username(db, username)
    if not user or not verify_password(password, user.password_hash):
        return None
    return user


# --- Field & Related Records Helpers ---

def _scope_fields_query(db: Session, user_id: Optional[int]):
    query = db.query(Field)
    if user_id is not None:
        return query.filter(Field.user_id == user_id)
    return query.filter(Field.user_id.is_(None))


def _latest_crop(db: Session, field_id: int) -> Optional[CropData]:
    return (
        db.query(CropData)
        .filter(CropData.field_id == field_id)
        .order_by(CropData.id.desc())
        .first()
    )


def _latest_env(db: Session, field_id: int) -> Optional[EnvironmentData]:
    return (
        db.query(EnvironmentData)
        .filter(EnvironmentData.field_id == field_id)
        .order_by(EnvironmentData.id.desc())
        .first()
    )


def _latest_prediction(db: Session, field_id: int) -> Optional[StressPrediction]:
    return (
        db.query(StressPrediction)
        .filter(StressPrediction.field_id == field_id)
        .order_by(StressPrediction.id.desc())
        .first()
    )


def build_field_response(db: Session, field: Field) -> FieldResponse:
    crop = _latest_crop(db, field.id)
    env = _latest_env(db, field.id)
    pred = _latest_prediction(db, field.id)
    prio = db.query(IrrigationPriority).filter(IrrigationPriority.field_id == field.id).first()

    features = Features(
        crop_type=crop.crop_type if crop else "Rice",
        growth_stage=crop.growth_stage if crop else "Mid-season",
        soil_type=field.soil_type,
        soil_moisture_pct=env.soil_moisture_pct if env else 20.0,
        air_temperature_c=env.air_temperature_c if env else 28.0,
        relative_humidity_pct=env.relative_humidity_pct if env else 55.0,
        rainfall_7d_mm=env.rainfall_7d_mm if env else 0.0,
        solar_radiation_mj_m2=env.solar_radiation_mj_m2 if env else 18.0,
        wind_speed_ms=env.wind_speed_ms if env else 2.0,
        et0_ref_evapotranspiration_mm=env.et0_ref_evapotranspiration_mm if env else 4.0,
        etc_crop_evapotranspiration_mm=env.etc_crop_evapotranspiration_mm if env else 4.5,
        eta_actual_evapotranspiration_mm=env.eta_actual_evapotranspiration_mm if env else 2.5,
        evaporative_stress_index=env.evaporative_stress_index if env else 0.4,
        ndvi=crop.ndvi if crop else 0.5,
        vapor_pressure_deficit_kpa=env.vapor_pressure_deficit_kpa if env else 1.5,
        historical_stress_days_30d=crop.historical_stress_days_30d if crop else 0,
    )

    pred_summary = (
        PredictionSummary(
            id=pred.id,
            predicted_stress_level=pred.predicted_stress_level,
            risk_category=pred.risk_category,
            predicted_stress_index_0_to_100=pred.stress_index,
            confidence_probability=pred.confidence_probability,
            class_probabilities=pred.class_probabilities_json,
            irrigation_priority_recommendation=pred.recommendation,
            predicted_at=pred.predicted_at,
        )
        if pred
        else None
    )

    prio_summary = (
        PrioritySummary(
            risk_level=prio.risk_level,
            priority_score=prio.priority_score,
            priority_tier=prio.priority_tier,
            estimated_water_need_m3=prio.estimated_water_need_m3,
            recommended_action=prio.recommended_action,
            calculated_at=prio.calculated_at,
        )
        if prio
        else None
    )

    return FieldResponse(
        id=field.id,
        user_id=field.user_id,
        field_code=field.field_code,
        field_name=field.field_name,
        area=field.area,
        area_unit=field.area_unit,
        allocated_water_m3=field.allocated_water_m3,
        irrigation_status=field.irrigation_status,
        created_at=field.created_at,
        updated_at=field.updated_at,
        features=features,
        prediction=pred_summary,
        priority=prio_summary,
    )


def list_fields(db: Session, user_id: Optional[int]) -> list[FieldResponse]:
    fields = _scope_fields_query(db, user_id).order_by(Field.id.asc()).all()
    return [build_field_response(db, f) for f in fields]


def get_field(db: Session, field_id: int, user_id: Optional[int]) -> Optional[Field]:
    field = db.query(Field).filter(Field.id == field_id).first()
    if not field:
        return None
    if field.user_id is not None and field.user_id != user_id:
        return None
    if user_id is not None and field.user_id is None:
        return None
    return field


def create_field_with_data(
    db: Session, payload: FieldCreateRequest, user_id: Optional[int]
) -> Field:
    feat = payload.features
    field = Field(
        user_id=user_id,
        field_code=payload.field_code.strip(),
        field_name=payload.field_name.strip(),
        area=payload.area,
        area_unit=payload.area_unit,
        soil_type=feat.soil_type,
        allocated_water_m3=0.0,
        irrigation_status="Pending",
    )
    db.add(field)
    db.flush()

    crop = CropData(
        field_id=field.id,
        crop_type=feat.crop_type,
        growth_stage=feat.growth_stage,
        ndvi=feat.ndvi,
        historical_stress_days_30d=feat.historical_stress_days_30d,
    )
    env = EnvironmentData(
        field_id=field.id,
        soil_moisture_pct=feat.soil_moisture_pct,
        air_temperature_c=feat.air_temperature_c,
        relative_humidity_pct=feat.relative_humidity_pct,
        rainfall_7d_mm=feat.rainfall_7d_mm,
        solar_radiation_mj_m2=feat.solar_radiation_mj_m2,
        wind_speed_ms=feat.wind_speed_ms,
        et0_ref_evapotranspiration_mm=feat.et0_ref_evapotranspiration_mm,
        etc_crop_evapotranspiration_mm=feat.etc_crop_evapotranspiration_mm,
        eta_actual_evapotranspiration_mm=feat.eta_actual_evapotranspiration_mm,
        evaporative_stress_index=feat.evaporative_stress_index,
        vapor_pressure_deficit_kpa=feat.vapor_pressure_deficit_kpa,
    )
    db.add(crop)
    db.add(env)
    db.commit()
    db.refresh(field)
    return field


def update_field_with_data(
    db: Session, field: Field, payload: FieldUpdateRequest
) -> Field:
    feat = payload.features
    field.field_code = payload.field_code.strip()
    field.field_name = payload.field_name.strip()
    field.area = payload.area
    field.area_unit = payload.area_unit
    field.soil_type = feat.soil_type

    crop = _latest_crop(db, field.id)
    if crop is None:
        crop = CropData(field_id=field.id, crop_type=feat.crop_type, growth_stage=feat.growth_stage, ndvi=feat.ndvi, historical_stress_days_30d=feat.historical_stress_days_30d)
        db.add(crop)
    else:
        crop.crop_type = feat.crop_type
        crop.growth_stage = feat.growth_stage
        crop.ndvi = feat.ndvi
        crop.historical_stress_days_30d = feat.historical_stress_days_30d

    env = EnvironmentData(
        field_id=field.id,
        soil_moisture_pct=feat.soil_moisture_pct,
        air_temperature_c=feat.air_temperature_c,
        relative_humidity_pct=feat.relative_humidity_pct,
        rainfall_7d_mm=feat.rainfall_7d_mm,
        solar_radiation_mj_m2=feat.solar_radiation_mj_m2,
        wind_speed_ms=feat.wind_speed_ms,
        et0_ref_evapotranspiration_mm=feat.et0_ref_evapotranspiration_mm,
        etc_crop_evapotranspiration_mm=feat.etc_crop_evapotranspiration_mm,
        eta_actual_evapotranspiration_mm=feat.eta_actual_evapotranspiration_mm,
        evaporative_stress_index=feat.evaporative_stress_index,
        vapor_pressure_deficit_kpa=feat.vapor_pressure_deficit_kpa,
    )
    db.add(env)
    db.commit()
    db.refresh(field)
    return field


def delete_field(db: Session, field: Field) -> None:
    db.delete(field)
    db.commit()


def get_water_budget_total(db: Session, user: Optional[User], fallback_budget: float = 2500.0) -> float:
    if user is not None:
        return float(user.water_budget_m3)
    return float(fallback_budget)


def recalculate_priorities_for_scope(
    db: Session, user: Optional[User], total_budget_m3: float
) -> None:
    user_id = user.id if user else None
    fields = _scope_fields_query(db, user_id).all()
    allocated = sum(max(0.0, float(f.allocated_water_m3)) for f in fields)
    remaining = max(0.0, float(total_budget_m3) - allocated)

    # First calculate total high-risk water demand across scoped predicted fields
    cached: list[tuple[Field, CropData, EnvironmentData, StressPrediction]] = []
    high_risk_need = 0.0
    for f in fields:
        crop = _latest_crop(db, f.id)
        env = _latest_env(db, f.id)
        pred = _latest_prediction(db, f.id)
        if crop and env and pred:
            cached.append((f, crop, env, pred))
            if pred.risk_category == "High":
                high_risk_need += estimate_field_water_need_m3(
                    f.area,
                    f.area_unit,
                    env.soil_moisture_pct,
                    crop.growth_stage,
                    env.etc_crop_evapotranspiration_mm,
                    pred.risk_category,
                )

    for f, crop, env, pred in cached:
        metrics = compute_priority_metrics(f, crop, env, pred, remaining, high_risk_need)
        prio = db.query(IrrigationPriority).filter(IrrigationPriority.field_id == f.id).first()
        if prio is None:
            prio = IrrigationPriority(
                field_id=f.id,
                prediction_id=pred.id,
                **metrics,
            )
            db.add(prio)
        else:
            prio.prediction_id = pred.id
            prio.risk_level = metrics["risk_level"]
            prio.priority_score = metrics["priority_score"]
            prio.priority_tier = metrics["priority_tier"]
            prio.estimated_water_need_m3 = metrics["estimated_water_need_m3"]
            prio.recommended_action = metrics["recommended_action"]

    db.commit()


def save_prediction_record(
    db: Session,
    input_features: dict,
    ml_result: dict,
    field: Optional[Field],
    user: Optional[User],
    total_budget_m3: float,
) -> StressPrediction:
    stress_level = ml_result["predicted_stress_level"]
    risk_category = map_stress_level_to_risk(stress_level)
    probs = ml_result.get("class_probabilities", {})
    confidence = float(probs.get(stress_level, max(probs.values()) if probs else 0.0))

    pred = StressPrediction(
        field_id=field.id if field else None,
        user_id=user.id if user else None,
        input_features_json=input_features,
        predicted_stress_level=stress_level,
        risk_category=risk_category,
        stress_index=float(ml_result["predicted_stress_index_0_to_100"]),
        confidence_probability=round(confidence, 4),
        class_probabilities_json=probs,
        recommendation=ml_result["irrigation_priority_recommendation"],
    )
    db.add(pred)
    db.commit()
    db.refresh(pred)

    if field is not None:
        recalculate_priorities_for_scope(db, user, total_budget_m3)

    return pred


def list_prediction_history(
    db: Session, user_id: Optional[int], field_id: Optional[int] = None, limit: int = 100
) -> list[PredictionHistoryItem]:
    query = db.query(StressPrediction)
    if user_id is not None:
        query = query.filter(StressPrediction.user_id == user_id)
    else:
        query = query.filter(StressPrediction.user_id.is_(None))
    if field_id is not None:
        query = query.filter(StressPrediction.field_id == field_id)

    preds = query.order_by(StressPrediction.predicted_at.desc(), StressPrediction.id.desc()).limit(limit).all()
    field_map: dict[int, Field] = {}
    field_ids = {p.field_id for p in preds if p.field_id is not None}
    if field_ids:
        for f in db.query(Field).filter(Field.id.in_(field_ids)).all():
            field_map[f.id] = f

    items: list[PredictionHistoryItem] = []
    for p in preds:
        f = field_map.get(p.field_id) if p.field_id else None
        items.append(
            PredictionHistoryItem(
                id=p.id,
                field_id=p.field_id,
                field_code=f.field_code if f else None,
                field_name=f.field_name if f else "Standalone Prediction",
                predicted_stress_level=p.predicted_stress_level,
                risk_category=p.risk_category,
                predicted_stress_index_0_to_100=p.stress_index,
                confidence_probability=p.confidence_probability,
                class_probabilities=p.class_probabilities_json,
                recommendation=p.recommendation,
                input_features=p.input_features_json,
                predicted_at=p.predicted_at,
            )
        )
    return items


def list_irrigation_priorities(db: Session, user_id: Optional[int]) -> list[IrrigationPriorityItem]:
    fields = _scope_fields_query(db, user_id).all()
    field_ids = [f.id for f in fields]
    if not field_ids:
        return []

    priorities = (
        db.query(IrrigationPriority)
        .filter(IrrigationPriority.field_id.in_(field_ids))
        .order_by(IrrigationPriority.priority_score.desc())
        .all()
    )
    field_map = {f.id: f for f in fields}
    results: list[IrrigationPriorityItem] = []
    for prio in priorities:
        f = field_map.get(prio.field_id)
        if not f:
            continue
        crop = _latest_crop(db, f.id)
        env = _latest_env(db, f.id)
        pred = _latest_prediction(db, f.id)
        results.append(
            IrrigationPriorityItem(
                field_id=f.id,
                field_code=f.field_code,
                field_name=f.field_name,
                crop_type=crop.crop_type if crop else "Unknown",
                soil_moisture_pct=env.soil_moisture_pct if env else 0.0,
                risk_level=prio.risk_level,
                stress_index=pred.stress_index if pred else None,
                priority_score=prio.priority_score,
                priority_tier=prio.priority_tier,
                estimated_water_need_m3=prio.estimated_water_need_m3,
                allocated_water_m3=f.allocated_water_m3,
                irrigation_status=f.irrigation_status,
                recommended_action=prio.recommended_action,
                calculated_at=prio.calculated_at,
            )
        )
    return results
