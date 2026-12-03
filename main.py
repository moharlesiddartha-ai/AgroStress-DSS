
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session

import crud
import database
from auth import create_access_token, get_current_user, get_optional_user
from models import StressPrediction, User
from schemas import (
    FieldCreateRequest,
    FieldResponse,
    FieldUpdateRequest,
    IrrigationPriorityItem,
    PredictRequest,
    PredictionHistoryItem,
    TokenResponse,
    UserLoginRequest,
    UserRegisterRequest,
    UserResponse,
    WaterAllocationRequest,
    WaterBudgetRequest,
)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "crop_stress_model.pkl"
FRONTEND_DIR = BASE_DIR / "frontend"


def _get_cors_origins() -> list[str]:
    raw = os.getenv("CORS_ORIGINS", "*").strip()
    if not raw or raw == "*":
        return ["*"]
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def _require_db(db: Optional[Session] = Depends(database.get_optional_db)) -> Session:
    if db is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database is not configured. Set DATABASE_URL or DB_USER/DB_PASSWORD in .env.",
        )
    return db


def _run_ml_prediction(app: FastAPI, payload: dict) -> dict:
    """Execute the existing trained classifier and regressor without altering model logic."""
    row = pd.DataFrame([payload], columns=app.state.features)
    classifier = app.state.classifier
    regressor = app.state.regressor
    stress_level = str(classifier.predict(row)[0])
    stress_index = float(np.clip(regressor.predict(row)[0], 0, 100))
    probs = classifier.predict_proba(row)[0]
    labels = classifier.classes_
    probability_map = {str(label): round(float(prob), 4) for label, prob in zip(labels, probs)}

    if stress_level == "Severe" or stress_index >= 65:
        priority = "High - prioritize irrigation assessment"
    elif stress_level == "Moderate" or stress_index >= 35:
        priority = "Medium - monitor and schedule irrigation"
    else:
        priority = "Low - continue monitoring"

    return {
        "predicted_stress_level": stress_level,
        "predicted_stress_index_0_to_100": round(stress_index, 2),
        "class_probabilities": probability_map,
        "irrigation_priority_recommendation": priority,
        "note": "Prediction is model-based. Confirm with field observations before irrigation.",
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model file not found: {MODEL_PATH}. Run the notebook save-model cell first.")
    bundle = joblib.load(MODEL_PATH)
    app.state.classifier = bundle["classifier"]
    app.state.regressor = bundle["regressor"]
    app.state.features = bundle["features"]
    app.state.levels = bundle.get("levels", ["Low", "Moderate", "Severe"])
    app.state.classifier_name = bundle.get(
        "classifier_name", type(app.state.classifier.named_steps["model"]).__name__
    )
    app.state.regressor_name = bundle.get(
        "regressor_name", type(app.state.regressor.named_steps["model"]).__name__
    )
    app.state.guest_water_budget_m3 = 2500.0

    ok, detail = database.init_db()
    app.state.db_init_status = detail if ok else f"DB init deferred: {detail}"
    yield


app = FastAPI(
    title="Crop Stress Risk Prediction & Irrigation Priority API",
    version="2.0.0",
    lifespan=lifespan,
    description="Machine-learning classification of crop stress risk, regression of stress index, and MySQL persistence.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_get_cors_origins(),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- General & Health Endpoints ---

@app.get("/api")
def api_info():
    db_ok, db_detail = database.check_db_connection()
    return {
        "message": "Crop Stress Risk Prediction & Irrigation Priority API",
        "website": "/",
        "docs": "/docs",
        "health": "/health",
        "db_health": "/db/health",
        "model_info": "/model-info",
        "endpoint": "/predict",
        "database_connected": db_ok,
        "database_detail": db_detail,
    }


@app.get("/health")
def health():
    db_ok, db_detail = database.check_db_connection()
    return {
        "status": "healthy",
        "model_loaded": hasattr(app.state, "classifier"),
        "database_connected": db_ok,
        "database_detail": db_detail,
    }


@app.get("/db/health")
def db_health():
    db_ok, db_detail = database.check_db_connection()
    if not db_ok:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Database connection failed: {db_detail}",
        )
    return {"status": "connected", "detail": db_detail}


@app.get("/model-info")
def model_info():
    """Return loaded model metadata and aggregated feature importances without altering predictions."""
    classifier = app.state.classifier
    model_step = classifier.named_steps.get("model")
    preprocess_step = classifier.named_steps.get("preprocess")
    aggregated_importances = {}

    if hasattr(model_step, "feature_importances_") and preprocess_step is not None:
        raw_names = preprocess_step.get_feature_names_out()
        raw_values = model_step.feature_importances_
        for feat in app.state.features:
            aggregated_importances[feat] = 0.0
        for name, val in zip(raw_names, raw_values):
            clean_name = name.split("__", 1)[1] if "__" in name else name
            matched = next(
                (f for f in app.state.features if clean_name == f or clean_name.startswith(f + "_")), None
            )
            if matched is not None:
                aggregated_importances[matched] += float(val)
        aggregated_importances = {
            k: round(v, 4)
            for k, v in sorted(aggregated_importances.items(), key=lambda item: item[1], reverse=True)
        }

    return {
        "classifier_name": getattr(app.state, "classifier_name", None),
        "regressor_name": getattr(app.state, "regressor_name", None),
        "levels": app.state.levels,
        "features": app.state.features,
        "feature_importances": aggregated_importances,
    }


# --- Authentication Endpoints ---

@app.post("/auth/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
def register(payload: UserRegisterRequest, db: Session = Depends(_require_db)):
    if crud.get_user_by_username(db, payload.full_name):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This username is already taken. Please add a number or village name (e.g. Ramesh_12).",
        )
    if crud.get_user_by_mobile(db, payload.mobile_number):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this mobile number already exists.",
        )
    user = crud.create_user(db, payload)
    token = create_access_token(user.id, user.full_name)
    return TokenResponse(
        access_token=token,
        user=UserResponse(
            id=user.id,
            full_name=user.full_name,
            mobile_number=user.mobile_number,
            role=user.role,
            water_budget_m3=user.water_budget_m3,
            created_at=user.created_at,
        ),
    )


@app.post("/auth/login", response_model=TokenResponse)
def login(payload: UserLoginRequest, db: Session = Depends(_require_db)):
    user = crud.authenticate_user(db, payload.username, payload.password)
    if not user:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid username or password.")
    token = create_access_token(user.id, user.full_name)
    return TokenResponse(
        access_token=token,
        user=UserResponse(
            id=user.id,
            full_name=user.full_name,
            mobile_number=user.mobile_number,
            role=user.role,
            water_budget_m3=user.water_budget_m3,
            created_at=user.created_at,
        ),
    )


@app.get("/auth/me", response_model=UserResponse)
def get_me(current_user: User = Depends(get_current_user)):
    return UserResponse(
        id=current_user.id,
        full_name=current_user.full_name,
        mobile_number=current_user.mobile_number,
        role=current_user.role,
        water_budget_m3=current_user.water_budget_m3,
        created_at=current_user.created_at,
    )

# --- ML Prediction Endpoint (Preserved & DB-Integrated) ---

@app.post("/predict")
def predict(
    request: PredictRequest,
    db: Optional[Session] = Depends(database.get_optional_db),
    current_user: Optional[User] = Depends(get_optional_user),
):
    try:
        payload = request.features.model_dump()
        ml_result = _run_ml_prediction(app, payload)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {exc}")

    risk_category = crud.map_stress_level_to_risk(ml_result["predicted_stress_level"])
    probs = ml_result.get("class_probabilities", {})
    confidence = round(float(probs.get(ml_result["predicted_stress_level"], max(probs.values()) if probs else 0.0)), 4)

    response = {
        **ml_result,
        "risk_category": risk_category,
        "confidence_probability": confidence,
        "saved_to_database": False,
    }

    if db is not None:
        try:
            user_id = current_user.id if current_user else None
            target_field = None
            if request.field_id is not None:
                target_field = crud.get_field(db, request.field_id, user_id)
                if target_field is None:
                    raise HTTPException(status_code=404, detail="Target field not found.")
            budget = crud.get_water_budget_total(db, current_user, app.state.guest_water_budget_m3)
            saved = crud.save_prediction_record(db, payload, ml_result, target_field, current_user, budget)
            response["prediction_id"] = saved.id
            response["predicted_at"] = saved.predicted_at.isoformat()
            response["saved_to_database"] = True
        except HTTPException:
            raise
        except Exception as exc:
            response["database_warning"] = f"Prediction succeeded, but database persistence failed: {exc}"

    return response


# --- Field CRUD & Field Prediction Endpoints ---

@app.get("/fields", response_model=list[FieldResponse])
def get_fields(
    db: Session = Depends(_require_db),
    current_user: Optional[User] = Depends(get_optional_user),
):
    user_id = current_user.id if current_user else None
    return crud.list_fields(db, user_id)


@app.post("/fields", response_model=FieldResponse, status_code=status.HTTP_201_CREATED)
def create_field(
    payload: FieldCreateRequest,
    db: Session = Depends(_require_db),
    current_user: Optional[User] = Depends(get_optional_user),
):
    user_id = current_user.id if current_user else None
    field = crud.create_field_with_data(db, payload, user_id)
    if payload.predict_now:
        ml_result = _run_ml_prediction(app, payload.features.model_dump())
        budget = crud.get_water_budget_total(db, current_user, app.state.guest_water_budget_m3)
        crud.save_prediction_record(db, payload.features.model_dump(), ml_result, field, current_user, budget)
    return crud.build_field_response(db, field)


@app.get("/fields/{field_id}", response_model=FieldResponse)
def get_field_by_id(
    field_id: int,
    db: Session = Depends(_require_db),
    current_user: Optional[User] = Depends(get_optional_user),
):
    user_id = current_user.id if current_user else None
    field = crud.get_field(db, field_id, user_id)
    if not field:
        raise HTTPException(status_code=404, detail="Field not found.")
    return crud.build_field_response(db, field)


@app.put("/fields/{field_id}", response_model=FieldResponse)
def update_field(
    field_id: int,
    payload: FieldUpdateRequest,
    db: Session = Depends(_require_db),
    current_user: Optional[User] = Depends(get_optional_user),
):
    user_id = current_user.id if current_user else None
    field = crud.get_field(db, field_id, user_id)
    if not field:
        raise HTTPException(status_code=404, detail="Field not found.")
    field = crud.update_field_with_data(db, field, payload)
    if payload.predict_now:
        ml_result = _run_ml_prediction(app, payload.features.model_dump())
        budget = crud.get_water_budget_total(db, current_user, app.state.guest_water_budget_m3)
        crud.save_prediction_record(db, payload.features.model_dump(), ml_result, field, current_user, budget)
    return crud.build_field_response(db, field)


@app.delete("/fields/{field_id}")
def delete_field(
    field_id: int,
    db: Session = Depends(_require_db),
    current_user: Optional[User] = Depends(get_optional_user),
):
    user_id = current_user.id if current_user else None
    field = crud.get_field(db, field_id, user_id)
    if not field:
        raise HTTPException(status_code=404, detail="Field not found.")
    crud.delete_field(db, field)
    budget = crud.get_water_budget_total(db, current_user, app.state.guest_water_budget_m3)
    crud.recalculate_priorities_for_scope(db, current_user, budget)
    return {"status": "deleted", "field_id": field_id}


@app.post("/fields/{field_id}/predict", response_model=FieldResponse)
def predict_for_field(
    field_id: int,
    db: Session = Depends(_require_db),
    current_user: Optional[User] = Depends(get_optional_user),
):
    user_id = current_user.id if current_user else None
    field = crud.get_field(db, field_id, user_id)
    if not field:
        raise HTTPException(status_code=404, detail="Field not found.")
    field_dto = crud.build_field_response(db, field)
    features_dict = field_dto.features.model_dump()
    ml_result = _run_ml_prediction(app, features_dict)
    budget = crud.get_water_budget_total(db, current_user, app.state.guest_water_budget_m3)
    crud.save_prediction_record(db, features_dict, ml_result, field, current_user, budget)
    return crud.build_field_response(db, field)


@app.post("/fields/predict-all", response_model=list[FieldResponse])
def predict_all_fields(
    db: Session = Depends(_require_db),
    current_user: Optional[User] = Depends(get_optional_user),
):
    user_id = current_user.id if current_user else None
    fields = crud._scope_fields_query(db, user_id).all()
    budget = crud.get_water_budget_total(db, current_user, app.state.guest_water_budget_m3)
    for field in fields:
        field_dto = crud.build_field_response(db, field)
        features_dict = field_dto.features.model_dump()
        ml_result = _run_ml_prediction(app, features_dict)
        crud.save_prediction_record(db, features_dict, ml_result, field, current_user, budget)
    return crud.list_fields(db, user_id)


# --- Water Allocation & Budget Endpoints ---

@app.put("/fields/{field_id}/allocation", response_model=FieldResponse)
def update_allocation(
    field_id: int,
    payload: WaterAllocationRequest,
    db: Session = Depends(_require_db),
    current_user: Optional[User] = Depends(get_optional_user),
):
    user_id = current_user.id if current_user else None
    field = crud.get_field(db, field_id, user_id)
    if not field:
        raise HTTPException(status_code=404, detail="Field not found.")
    field.allocated_water_m3 = payload.allocated_water_m3
    field.irrigation_status = payload.irrigation_status
    db.commit()
    db.refresh(field)
    budget = crud.get_water_budget_total(db, current_user, app.state.guest_water_budget_m3)
    crud.recalculate_priorities_for_scope(db, current_user, budget)
    return crud.build_field_response(db, field)


@app.get("/water-budget")
def get_water_budget(
    db: Session = Depends(_require_db),
    current_user: Optional[User] = Depends(get_optional_user),
):
    total = crud.get_water_budget_total(db, current_user, app.state.guest_water_budget_m3)
    user_id = current_user.id if current_user else None
    fields = crud._scope_fields_query(db, user_id).all()
    allocated = sum(max(0.0, float(f.allocated_water_m3)) for f in fields)
    return {
        "total_water_m3": total,
        "allocated_water_m3": allocated,
        "remaining_water_m3": max(0.0, total - allocated),
        "persisted_to_user": current_user is not None,
    }


@app.put("/water-budget")
def update_water_budget(
    payload: WaterBudgetRequest,
    db: Session = Depends(_require_db),
    current_user: Optional[User] = Depends(get_optional_user),
):
    if current_user is not None:
        current_user.water_budget_m3 = payload.total_water_m3
        db.commit()
    else:
        app.state.guest_water_budget_m3 = payload.total_water_m3

    crud.recalculate_priorities_for_scope(db, current_user, payload.total_water_m3)
    return get_water_budget(db, current_user)


@app.post("/water-budget/auto-allocate", response_model=list[FieldResponse])
def auto_allocate_high_risk(
    db: Session = Depends(_require_db),
    current_user: Optional[User] = Depends(get_optional_user),
):
    user_id = current_user.id if current_user else None
    total = crud.get_water_budget_total(db, current_user, app.state.guest_water_budget_m3)
    fields = crud._scope_fields_query(db, user_id).all()
    allocated = sum(max(0.0, float(f.allocated_water_m3)) for f in fields)
    budget_remaining = max(0.0, total - allocated)

    priorities = crud.list_irrigation_priorities(db, user_id)
    high_risk_items = [p for p in priorities if p.risk_level == "High" and p.allocated_water_m3 <= 0]

    field_map = {f.id: f for f in fields}
    for item in high_risk_items:
        if budget_remaining <= 0:
            break
        target_field = field_map.get(item.field_id)
        if not target_field:
            continue
        grant = min(budget_remaining, max(10.0, item.estimated_water_need_m3))
        target_field.allocated_water_m3 = grant
        target_field.irrigation_status = "Scheduled"
        budget_remaining -= grant

    db.commit()
    crud.recalculate_priorities_for_scope(db, current_user, total)
    return crud.list_fields(db, user_id)


# --- Priority & Prediction History Endpoints ---

@app.get("/irrigation-priority", response_model=list[IrrigationPriorityItem])
def get_irrigation_priorities(
    db: Session = Depends(_require_db),
    current_user: Optional[User] = Depends(get_optional_user),
):
    user_id = current_user.id if current_user else None
    return crud.list_irrigation_priorities(db, user_id)


@app.get("/predictions/history", response_model=list[PredictionHistoryItem])
def get_prediction_history(
    field_id: Optional[int] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    db: Session = Depends(_require_db),
    current_user: Optional[User] = Depends(get_optional_user),
):
    user_id = current_user.id if current_user else None
    return crud.list_prediction_history(db, user_id, field_id=field_id, limit=limit)


@app.delete("/predictions/history")
def clear_prediction_history(
    db: Session = Depends(_require_db),
    current_user: Optional[User] = Depends(get_optional_user),
):
    user_id = current_user.id if current_user else None
    query = db.query(StressPrediction)
    if user_id is not None:
        query = query.filter(StressPrediction.user_id == user_id)
    else:
        query = query.filter(StressPrediction.user_id.is_(None))
    deleted_count = query.delete(synchronize_session=False)
    db.commit()
    return {"status": "cleared", "deleted": deleted_count}


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("main:app", host="0.0.0.0", port=port)
