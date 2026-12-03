(() => {
  "use strict";

  const CONFIG_STORAGE_KEY = "crop_stress_dss_config_v2";

  const CROP_TYPES = ["Barley", "Cotton", "Maize", "Rice", "Soybean", "Sugarcane", "Wheat"];
  const GROWTH_STAGES = ["Initial", "Development", "Mid-season", "Late-season"];
  const SOIL_TYPES = ["Clay", "Clay Loam", "Loamy Sand", "Sandy Loam", "Silt Loam"];

  // Real dataset observations used as optional input presets (predictions always come live from FastAPI ML)
  const SAMPLE_PRESETS = {
    low: {
      crop_type: "Rice",
      growth_stage: "Mid-season",
      soil_type: "Silt Loam",
      soil_moisture_pct: 26.3,
      air_temperature_c: 28.49,
      relative_humidity_pct: 51.99,
      rainfall_7d_mm: 0.66,
      solar_radiation_mj_m2: 17.26,
      wind_speed_ms: 1.73,
      et0_ref_evapotranspiration_mm: 3.22,
      etc_crop_evapotranspiration_mm: 4.03,
      eta_actual_evapotranspiration_mm: 2.92,
      evaporative_stress_index: 0.276,
      ndvi: 0.806,
      vapor_pressure_deficit_kpa: 1.87,
      historical_stress_days_30d: 4,
    },
    moderate: {
      crop_type: "Wheat",
      growth_stage: "Mid-season",
      soil_type: "Clay",
      soil_moisture_pct: 15.57,
      air_temperature_c: 37.98,
      relative_humidity_pct: 48.55,
      rainfall_7d_mm: 0.0,
      solar_radiation_mj_m2: 24.09,
      wind_speed_ms: 1.19,
      et0_ref_evapotranspiration_mm: 6.67,
      etc_crop_evapotranspiration_mm: 7.67,
      eta_actual_evapotranspiration_mm: 1.63,
      evaporative_stress_index: 0.788,
      ndvi: 0.571,
      vapor_pressure_deficit_kpa: 3.4,
      historical_stress_days_30d: 10,
    },
    severe: {
      crop_type: "Rice",
      growth_stage: "Mid-season",
      soil_type: "Clay Loam",
      soil_moisture_pct: 6.76,
      air_temperature_c: 40.48,
      relative_humidity_pct: 79.56,
      rainfall_7d_mm: 0.0,
      solar_radiation_mj_m2: 14.45,
      wind_speed_ms: 2.86,
      et0_ref_evapotranspiration_mm: 4.36,
      etc_crop_evapotranspiration_mm: 5.45,
      eta_actual_evapotranspiration_mm: 0.27,
      evaporative_stress_index: 0.95,
      ndvi: 0.586,
      vapor_pressure_deficit_kpa: 1.55,
      historical_stress_days_30d: 14,
    },
  };

  const SAMPLE_FIELD_TEMPLATES = [
    {
      field_code: "FLD_0018",
      field_name: "East Valley Paddy",
      area: 6.5,
      area_unit: "hectares",
      features: { ...SAMPLE_PRESETS.severe },
    },
    {
      field_code: "FLD_2204",
      field_name: "North Ridge Wheat",
      area: 8.0,
      area_unit: "hectares",
      features: { ...SAMPLE_PRESETS.moderate },
    },
    {
      field_code: "FLD_2413",
      field_name: "South Terrace Rice",
      area: 5.0,
      area_unit: "hectares",
      features: { ...SAMPLE_PRESETS.low },
    },
    {
      field_code: "FLD_0159",
      field_name: "West Slope Maize",
      area: 4.5,
      area_unit: "hectares",
      features: {
        crop_type: "Maize",
        growth_stage: "Development",
        soil_type: "Clay",
        soil_moisture_pct: 5.0,
        air_temperature_c: 40.33,
        relative_humidity_pct: 78.3,
        rainfall_7d_mm: 0.0,
        solar_radiation_mj_m2: 19.96,
        wind_speed_ms: 0.94,
        et0_ref_evapotranspiration_mm: 5.99,
        etc_crop_evapotranspiration_mm: 4.8,
        eta_actual_evapotranspiration_mm: 0.24,
        evaporative_stress_index: 0.95,
        ndvi: 0.442,
        vapor_pressure_deficit_kpa: 1.63,
        historical_stress_days_30d: 13,
      },
    },
  ];

  const FEATURE_LABELS = {
    evaporative_stress_index: "Evaporative Stress Index (ESI)",
    soil_moisture_pct: "Soil Moisture (%)",
    eta_actual_evapotranspiration_mm: "Actual Evapotranspiration (ETa)",
    historical_stress_days_30d: "Historical Stress Days (30d)",
    rainfall_7d_mm: "7-Day Rainfall (mm)",
    air_temperature_c: "Air Temperature (°C)",
    ndvi: "NDVI (Vegetation Index)",
    etc_crop_evapotranspiration_mm: "Crop Evapotranspiration (ETc)",
    vapor_pressure_deficit_kpa: "Vapor Pressure Deficit (kPa)",
    et0_ref_evapotranspiration_mm: "Ref. Evapotranspiration (ET0)",
    soil_type: "Soil Type",
    solar_radiation_mj_m2: "Solar Radiation (MJ/m²)",
    relative_humidity_pct: "Relative Humidity (%)",
    wind_speed_ms: "Wind Speed (m/s)",
    crop_type: "Crop Type",
    growth_stage: "Growth Stage",
  };

  const SECTION_META = {
    overview: {
      title: "Overview",
      subtitle: "Farm-wide crop stress summary, field status, and immediate irrigation alerts",
    },
    fields: {
      title: "Add / Manage Fields",
      subtitle: "Register agricultural fields in MySQL and update soil, crop, and environmental observations",
    },
    predict: {
      title: "Crop Stress Prediction",
      subtitle: "Run live ML predictions via FastAPI and store results in MySQL",
    },
    priority: {
      title: "Irrigation Priority",
      subtitle: "Database-persisted multi-factor ranking based on ML risk, soil moisture deficit, crop stage, and water supply",
    },
    water: {
      title: "Water Management",
      subtitle: "Configure available water resources and persist irrigation allocations in MySQL",
    },
    insights: {
      title: "Environmental Insights",
      subtitle: "Model feature importance and field-level environmental factor diagnostics",
    },
    reports: {
      title: "Reports",
      subtitle: "Field monitoring table, MySQL prediction history, and CSV report export",
    },
  };

  const state = {
    apiBaseUrl: loadStoredConfig().apiBaseUrl,
    authToken: loadStoredConfig().authToken,
    currentUser: null,
    totalWater: 2500,
    fields: [],
    history: [],
    priorities: [],
    apiHealthy: false,
    dbConnected: false,
    modelInfo: null,
    lastStandalonePrediction: null,
  };

  let toastTimeout = null;

  function getDefaultApiUrl() {
    const localStaticPorts = new Set(["5500", "5505", "3000", "5173"]);
    if (window.location.protocol.startsWith("http") && !localStaticPorts.has(window.location.port)) {
      return window.location.origin;
    }
    return "http://127.0.0.1:8000";
  }

  function normalizeApiUrl(url) {
    let cleaned = (url || "").trim().replace(/\/+$/, "");
    if (!cleaned) return getDefaultApiUrl();
    if (!/^https?:\/\//i.test(cleaned)) {
      cleaned = `http://${cleaned}`;
    }
    return cleaned;
  }

  function loadStoredConfig() {
    try {
      const raw = localStorage.getItem(CONFIG_STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        return {
          apiBaseUrl: normalizeApiUrl(parsed.apiBaseUrl),
          authToken: parsed.authToken || "",
        };
      }
    } catch (err) {
      console.warn("Could not load stored config:", err);
    }
    return {
      apiBaseUrl: getDefaultApiUrl(),
      authToken: "",
    };
  }

  function saveStoredConfig() {
    try {
      localStorage.setItem(
        CONFIG_STORAGE_KEY,
        JSON.stringify({
          apiBaseUrl: state.apiBaseUrl,
          authToken: state.authToken,
        })
      );
    } catch (err) {
      console.warn("Could not save config:", err);
    }
  }

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showToast(message, isError = false) {
    const el = document.getElementById("toastBanner");
    el.textContent = message;
    el.className = isError ? "toast error" : "toast";
    if (toastTimeout) clearTimeout(toastTimeout);
    toastTimeout = setTimeout(() => {
      el.classList.add("hidden");
    }, 4200);
  }

  // API Client
  async function apiFetch(path, options = {}) {
    const headers = { ...(options.headers || {}) };
    if (options.body && !headers["Content-Type"]) {
      headers["Content-Type"] = "application/json";
    }
    if (state.authToken) {
      headers["Authorization"] = `Bearer ${state.authToken}`;
    }

    const res = await fetch(`${state.apiBaseUrl}${path}`, {
      ...options,
      headers,
    });

    const data = await res.json().catch(() => null);
    if (!res.ok) {
      const detail = data?.detail
        ? typeof data.detail === "string"
          ? data.detail
          : JSON.stringify(data.detail)
        : `HTTP ${res.status}`;
      const error = new Error(detail);
      error.status = res.status;
      throw error;
    }
    return data;
  }

  // Risk Mapping Helpers
  function getRiskKey(prediction) {
    if (!prediction || !prediction.predicted_stress_level) return "UNPREDICTED";
    const lvl = String(prediction.predicted_stress_level).toLowerCase();
    if (lvl === "severe" || lvl === "high") return "HIGH";
    if (lvl === "moderate" || lvl === "medium") return "MEDIUM";
    return "LOW";
  }

  function getRiskDisplay(prediction) {
    const key = getRiskKey(prediction);
    if (key === "HIGH") return { key, label: "HIGH RISK", raw: prediction.predicted_stress_level, cls: "risk-high" };
    if (key === "MEDIUM") return { key, label: "MEDIUM RISK", raw: prediction.predicted_stress_level, cls: "risk-medium" };
    if (key === "LOW") return { key, label: "LOW RISK", raw: prediction.predicted_stress_level, cls: "risk-low" };
    return { key, label: "NOT PREDICTED", raw: "Pending API", cls: "risk-unknown" };
  }

  // Water Estimation & Priority Fallback
  function areaInHectares(field) {
    const area = Number(field.area) || 1;
    return field.area_unit === "acres" ? area * 0.404686 : area;
  }

  function estimateFieldWaterRequirement(field) {
    if (field.priority && Number.isFinite(Number(field.priority.estimated_water_need_m3))) {
      return Math.round(Number(field.priority.estimated_water_need_m3));
    }
    const hectares = areaInHectares(field);
    const moisture = Number(field.features.soil_moisture_pct) || 0;
    const stageTargetMoisture = field.features.growth_stage === "Mid-season" ? 28 : 24;
    const moistureDeficit = Math.max(0, stageTargetMoisture - moisture);

    const riskKey = getRiskKey(field.prediction);
    if (riskKey === "LOW" && moistureDeficit <= 2) {
      return 0;
    }

    const etc = Number(field.features.etc_crop_evapotranspiration_mm) || 4;
    const demandMultiplier = riskKey === "HIGH" ? 1.15 : riskKey === "MEDIUM" ? 1.0 : 0.8;
    const baseVolume = hectares * (moistureDeficit * 14 + etc * 10) * demandMultiplier;
    return Math.round(Math.max(0, baseVolume));
  }

  function getWaterSummary() {
    const totalWater = Math.max(0, Number(state.totalWater) || 0);
    const allocatedWater = state.fields.reduce(
      (sum, f) => sum + Math.max(0, Number(f.allocated_water_m3) || 0),
      0
    );
    const remainingWater = Math.max(0, totalWater - allocatedWater);
    const highRiskFields = state.fields.filter((f) => getRiskKey(f.prediction) === "HIGH");
    const highRiskRequired = highRiskFields.reduce((sum, f) => sum + estimateFieldWaterRequirement(f), 0);

    let status = "Sufficient";
    let statusMeta = "Remaining water covers high-risk demand";
    if (highRiskRequired > 0 && remainingWater < highRiskRequired * 0.5) {
      status = "Critical Shortage";
      statusMeta = "Remaining water is below 50% of high-risk demand";
    } else if (highRiskRequired > 0 && remainingWater < highRiskRequired) {
      status = "Constrained";
      statusMeta = "Deficit irrigation scheduling recommended";
    } else if (totalWater === 0) {
      status = "No Supply Set";
      statusMeta = "Enter available water volume below";
    }

    return {
      totalWater,
      allocatedWater,
      remainingWater,
      highRiskRequired,
      status,
      statusMeta,
    };
  }

  function getFieldPriorityInfo(field) {
    if (field.priority) {
      const tier = field.priority.priority_tier;
      const tierClass = tier === "Urgent" ? "risk-high" : tier === "Medium" ? "risk-medium" : "risk-low";
      return {
        score: Number(field.priority.priority_score),
        tier,
        tierClass,
        action: field.priority.recommended_action,
        estimatedNeed: Math.round(Number(field.priority.estimated_water_need_m3)),
      };
    }
    return {
      score: -1,
      tier: "Unranked",
      tierClass: "risk-unknown",
      action: "Run ML prediction to calculate & store irrigation priority",
      estimatedNeed: estimateFieldWaterRequirement(field),
    };
  }

  // Health, Auth & Database Sync
  async function checkApiHealth() {
    const badge = document.getElementById("apiStatusBadge");
    badge.textContent = "Checking API...";
    badge.className = "api-status";
    try {
      const data = await apiFetch("/health");
      state.apiHealthy = Boolean(data.model_loaded);
      state.dbConnected = Boolean(data.database_connected);
      if (state.apiHealthy && state.dbConnected) {
        badge.textContent = "API & MySQL Connected";
        badge.className = "api-status healthy";
      } else if (state.apiHealthy) {
        badge.textContent = "API Connected (DB Offline)";
        badge.className = "api-status offline";
        badge.title = data.database_detail || "Database disconnected";
      } else {
        badge.textContent = "Model Not Loaded";
        badge.className = "api-status offline";
      }
      return state.apiHealthy;
    } catch {
      state.apiHealthy = false;
      state.dbConnected = false;
      badge.textContent = "API Offline";
      badge.className = "api-status offline";
      return false;
    }
  }

  async function fetchCurrentUser() {
    if (!state.authToken) {
      state.currentUser = null;
      renderUserBox();
      return;
    }
    try {
      state.currentUser = await apiFetch("/auth/me");
    } catch {
      state.authToken = "";
      state.currentUser = null;
      saveStoredConfig();
    }
    renderUserBox();
  }

  async function fetchModelInfo() {
    try {
      state.modelInfo = await apiFetch("/model-info");
    } catch {
      state.modelInfo = null;
    }
    renderEnvironmentalInsights();
  }

  async function loadBackendData() {
    if (!state.apiHealthy || !state.dbConnected) {
      renderAll();
      return;
    }
    try {
      const [fields, budget, history, priorities] = await Promise.all([
        apiFetch("/fields"),
        apiFetch("/water-budget"),
        apiFetch("/predictions/history?limit=100"),
        apiFetch("/irrigation-priority"),
      ]);
      state.fields = Array.isArray(fields) ? fields : [];
      state.totalWater = Number(budget?.total_water_m3 ?? 2500);
      state.history = Array.isArray(history) ? history : [];
      state.priorities = Array.isArray(priorities) ? priorities : [];
    } catch (err) {
      showToast(`Could not load database records: ${err.message}`, true);
    }
    renderAll();
  }

  async function refreshAllFieldPredictions(silent = false) {
    if (!state.dbConnected) {
      showToast("MySQL database is not connected. Configure .env and start MySQL first.", true);
      return;
    }
    if (state.fields.length === 0) {
      if (!silent) showToast("No registered fields in database to predict.");
      return;
    }

    const btn = document.getElementById("refreshAllBtn");
    const pBtn = document.getElementById("priorityRefreshBtn");
    btn.disabled = true;
    pBtn.disabled = true;
    btn.textContent = "Refreshing...";

    try {
      const prevHighIds = new Set(
        state.fields.filter((f) => getRiskKey(f.prediction) === "HIGH").map((f) => f.id)
      );
      await apiFetch("/fields/predict-all", { method: "POST" });
      await loadBackendData();

      const newlyHigh = state.fields.filter(
        (f) => getRiskKey(f.prediction) === "HIGH" && !prevHighIds.has(f.id)
      );
      if (newlyHigh.length > 0) {
        showToast(`Alert: ${newlyHigh.map((f) => f.field_name).join(", ")} reached HIGH RISK!`, true);
      } else if (!silent) {
        showToast(`Updated ML predictions in MySQL for ${state.fields.length} field(s).`);
      }
    } catch (err) {
      if (!silent) {
        showToast(`Refresh failed: ${err.message}`, true);
      }
    } finally {
      btn.disabled = false;
      pBtn.disabled = false;
      btn.textContent = "Refresh Predictions";
    }
  }

  // Filtering Helpers
  function filterFields(fields, { search, crop, risk, highRiskOnly }) {
    const q = (search || "").trim().toLowerCase();
    return fields.filter((f) => {
      if (q) {
        const match =
          f.field_name.toLowerCase().includes(q) ||
          f.field_code.toLowerCase().includes(q) ||
          f.features.crop_type.toLowerCase().includes(q);
        if (!match) return false;
      }
      if (crop && f.features.crop_type !== crop) return false;
      const rKey = getRiskKey(f.prediction);
      if (highRiskOnly && rKey !== "HIGH") return false;
      if (risk && rKey !== risk) return false;
      return true;
    });
  }

  // Rendering Functions
  function renderUserBox() {
    const nameEl = document.getElementById("currentUserName");
    const mobileEl = document.getElementById("currentUserMobile");
    const openBtn = document.getElementById("openAuthModalBtn");
    const logoutBtn = document.getElementById("logoutBtn");

    if (state.currentUser) {
    nameEl.textContent = state.currentUser.full_name;
    mobileEl.textContent = state.currentUser.mobile_number;
    openBtn.classList.add("hidden");
    logoutBtn.classList.remove("hidden");
  } else {
    nameEl.textContent = "Guest Session";
    mobileEl.textContent = "Sign in to save personal fields";
    openBtn.classList.remove("hidden");
    logoutBtn.classList.add("hidden");
  }
  }

  function renderHighRiskBanner() {
    const banner = document.getElementById("highRiskAlertBanner");
    const text = document.getElementById("highRiskAlertText");
    const highRiskFields = state.fields.filter((f) => getRiskKey(f.prediction) === "HIGH");

    if (highRiskFields.length === 0) {
      banner.classList.add("hidden");
      return;
    }

    const names = highRiskFields.slice(0, 3).map((f) => `${f.field_name} (${f.field_code})`).join(", ");
    const extra = highRiskFields.length > 3 ? ` and ${highRiskFields.length - 3} more` : "";
    text.textContent = `${highRiskFields.length} field(s) classified as HIGH RISK (Severe): ${names}${extra}. Review irrigation priority immediately.`;
    banner.classList.remove("hidden");
  }

  function renderOverview() {
    const total = state.fields.length;
    const predicted = state.fields.filter((f) => Boolean(f.prediction)).length;
    const highCount = state.fields.filter((f) => getRiskKey(f.prediction) === "HIGH").length;
    const medCount = state.fields.filter((f) => getRiskKey(f.prediction) === "MEDIUM").length;
    const lowCount = state.fields.filter((f) => getRiskKey(f.prediction) === "LOW").length;

    const water = getWaterSummary();
    const immediateCount = state.fields.filter((f) => {
      const rKey = getRiskKey(f.prediction);
      const moisture = Number(f.features.soil_moisture_pct);
      return (rKey === "HIGH" || (f.prediction && moisture < 12)) && f.irrigation_status !== "Irrigated";
    }).length;

    document.getElementById("kpiTotalFields").textContent = total;
    document.getElementById("kpiPredictedCount").textContent = `${predicted} predicted via ML`;
    document.getElementById("kpiHighRisk").textContent = highCount;
    document.getElementById("kpiMediumRisk").textContent = medCount;
    document.getElementById("kpiLowRisk").textContent = lowCount;
    document.getElementById("kpiRemainingWater").textContent = `${water.remainingWater.toLocaleString()} m³`;
    document.getElementById("kpiTotalWaterMeta").textContent = `of ${water.totalWater.toLocaleString()} m³ total (${water.status})`;
    document.getElementById("kpiImmediateIrrigation").textContent = immediateCount;

    const filtered = filterFields(state.fields, {
      search: document.getElementById("overviewSearch").value,
      crop: document.getElementById("overviewCropFilter").value,
      risk: document.getElementById("overviewRiskFilter").value,
      highRiskOnly: document.getElementById("overviewHighRiskOnly").checked,
    });

    const tbody = document.getElementById("overviewTableBody");
    if (filtered.length === 0) {
      const msg = state.dbConnected
        ? "No matching fields in database. Add a field or click 'Load Sample Fields'."
        : "Connect to FastAPI & MySQL to view registered fields.";
      tbody.innerHTML = `<tr><td colspan="9" class="muted-small">${escapeHtml(msg)}</td></tr>`;
      return;
    }

    tbody.innerHTML = filtered
      .map((f) => {
        const risk = getRiskDisplay(f.prediction);
        const statusCls = f.irrigation_status === "Irrigated" ? "irrigated" : f.irrigation_status === "Scheduled" ? "scheduled" : "";
        return `
          <tr>
            <td><strong>${escapeHtml(f.field_name)}</strong><br><span class="muted-small">${escapeHtml(f.field_code)}</span></td>
            <td>${escapeHtml(f.features.crop_type)}</td>
            <td>${escapeHtml(f.features.growth_stage)}</td>
            <td>${Number(f.features.soil_moisture_pct).toFixed(1)}%</td>
            <td>${Number(f.features.air_temperature_c).toFixed(1)}</td>
            <td>${Number(f.features.relative_humidity_pct).toFixed(1)}</td>
            <td>${Number(f.features.rainfall_7d_mm).toFixed(1)}</td>
            <td><span class="risk-badge ${risk.cls}">${escapeHtml(risk.label)}</span></td>
            <td><span class="status-badge ${statusCls}">${escapeHtml(f.irrigation_status)}</span></td>
          </tr>
        `;
      })
      .join("");
  }

  function renderFieldsTable() {
    const filtered = filterFields(state.fields, {
      search: document.getElementById("fieldsSearch").value,
      crop: document.getElementById("fieldsCropFilter").value,
      risk: document.getElementById("fieldsRiskFilter").value,
      highRiskOnly: false,
    });

    const tbody = document.getElementById("fieldsTableBody");
    if (filtered.length === 0) {
      tbody.innerHTML = `<tr><td colspan="6" class="muted-small">No registered fields match your filters.</td></tr>`;
      return;
    }

    tbody.innerHTML = filtered
      .map((f) => {
        const risk = getRiskDisplay(f.prediction);
        const idxText = f.prediction ? ` (${f.prediction.predicted_stress_index_0_to_100})` : "";
        return `
          <tr>
            <td><strong>${escapeHtml(f.field_code)}</strong><br>${escapeHtml(f.field_name)}</td>
            <td>${escapeHtml(f.features.crop_type)}<br><span class="muted-small">${escapeHtml(f.features.growth_stage)}</span></td>
            <td>${escapeHtml(f.area)} ${escapeHtml(f.area_unit)}</td>
            <td>${Number(f.features.soil_moisture_pct).toFixed(1)}%<br><span class="muted-small">${escapeHtml(f.features.soil_type)}</span></td>
            <td><span class="risk-badge ${risk.cls}">${escapeHtml(risk.label)}</span><span class="muted-small">${escapeHtml(idxText)}</span></td>
            <td>
              <div class="table-actions">
                <button type="button" class="btn btn-primary btn-sm" data-action="predict-field" data-id="${escapeHtml(f.id)}">Predict</button>
                <button type="button" class="btn btn-secondary btn-sm" data-action="edit-field" data-id="${escapeHtml(f.id)}">Edit</button>
                <button type="button" class="btn btn-danger-outline btn-sm" data-action="delete-field" data-id="${escapeHtml(f.id)}">Delete</button>
              </div>
            </td>
          </tr>
        `;
      })
      .join("");
  }

  function renderPriorityTable() {
    const waterSummary = getWaterSummary();
    document.getElementById("priorityWaterContext").innerHTML =
      `<strong>Water Supply Context:</strong> ${waterSummary.remainingWater.toLocaleString()} m³ remaining vs. ` +
      `${waterSummary.highRiskRequired.toLocaleString()} m³ estimated need for high-risk fields — Status: <strong>${escapeHtml(waterSummary.status)}</strong>.`;

    const filtered = filterFields(state.fields, {
      search: document.getElementById("prioritySearch").value,
      crop: document.getElementById("priorityCropFilter").value,
      risk: document.getElementById("priorityRiskFilter").value,
      highRiskOnly: document.getElementById("priorityHighRiskOnly").checked,
    });

    const enriched = filtered.map((field) => ({
      field,
      priority: getFieldPriorityInfo(field),
    }));

    const sortMode = document.getElementById("prioritySortSelect").value;
    enriched.sort((a, b) => {
      if (sortMode === "stress_desc") {
        const sa = a.field.prediction ? a.field.prediction.predicted_stress_index_0_to_100 : -1;
        const sb = b.field.prediction ? b.field.prediction.predicted_stress_index_0_to_100 : -1;
        return sb - sa;
      }
      if (sortMode === "moisture_asc") {
        return Number(a.field.features.soil_moisture_pct) - Number(b.field.features.soil_moisture_pct);
      }
      if (sortMode === "name_asc") {
        return a.field.field_name.localeCompare(b.field.field_name);
      }
      return b.priority.score - a.priority.score;
    });

    const tbody = document.getElementById("priorityTableBody");
    if (enriched.length === 0) {
      tbody.innerHTML = `<tr><td colspan="8" class="muted-small">No fields match the selected priority filters.</td></tr>`;
      return;
    }

    let rankCounter = 0;
    tbody.innerHTML = enriched
      .map(({ field, priority }) => {
        const risk = getRiskDisplay(field.prediction);
        const rankLabel = priority.score >= 0 ? `#${++rankCounter}` : "--";
        const idxInfo = field.prediction ? `Index: ${field.prediction.predicted_stress_index_0_to_100}` : "Unpredicted";
        const priorityDisplay =
          priority.score >= 0
            ? `<span class="risk-badge ${priority.tierClass}">${escapeHtml(priority.tier)} (${priority.score})</span>`
            : `<span class="risk-badge risk-unknown">Pending</span>`;

        return `
          <tr>
            <td><strong>${rankLabel}</strong></td>
            <td><strong>${escapeHtml(field.field_code)}</strong><br>${escapeHtml(field.field_name)}</td>
            <td>${escapeHtml(field.features.crop_type)}</td>
            <td>${Number(field.features.soil_moisture_pct).toFixed(1)}%</td>
            <td><span class="risk-badge ${risk.cls}">${escapeHtml(risk.label)}</span><br><span class="muted-small">${escapeHtml(idxInfo)}</span></td>
            <td>${priorityDisplay}</td>
            <td>${escapeHtml(priority.action)}</td>
            <td>
              <button type="button" class="btn btn-secondary btn-sm" data-action="quick-allocate" data-id="${escapeHtml(field.id)}">
                Allocate
              </button>
            </td>
          </tr>
        `;
      })
      .join("");
  }

  function renderWaterManagement() {
    const water = getWaterSummary();
    document.getElementById("wTotalWater").textContent = `${water.totalWater.toLocaleString()} m³`;
    document.getElementById("wAllocatedWater").textContent = `${water.allocatedWater.toLocaleString()} m³`;
    document.getElementById("wRemainingWater").textContent = `${water.remainingWater.toLocaleString()} m³`;
    document.getElementById("wHighRiskRequired").textContent = `${water.highRiskRequired.toLocaleString()} m³`;
    document.getElementById("wStatusLabel").textContent = water.status;
    document.getElementById("wStatusMeta").textContent = water.statusMeta;
    document.getElementById("totalWaterInput").value = water.totalWater;

    const allocPct = water.totalWater > 0 ? Math.min(100, (water.allocatedWater / water.totalWater) * 100) : 0;
    const remPct = Math.max(0, 100 - allocPct);
    document.getElementById("waterBarAllocated").style.width = `${allocPct.toFixed(1)}%`;
    document.getElementById("waterBarRemaining").style.width = `${remPct.toFixed(1)}%`;
    document.getElementById("waterBarSummary").textContent = `${allocPct.toFixed(1)}% Allocated (${water.allocatedWater.toLocaleString()} / ${water.totalWater.toLocaleString()} m³)`;

    const demandNote = document.getElementById("waterDemandNote");
    if (water.allocatedWater > water.totalWater) {
      demandNote.textContent = `Warning: Total allocations (${water.allocatedWater} m³) exceed available supply (${water.totalWater} m³).`;
    } else if (water.highRiskRequired > water.remainingWater) {
      demandNote.textContent = `High-risk fields require ~${water.highRiskRequired.toLocaleString()} m³, exceeding remaining ${water.remainingWater.toLocaleString()} m³ by ${(water.highRiskRequired - water.remainingWater).toLocaleString()} m³.`;
    } else {
      demandNote.textContent = `Remaining water (${water.remainingWater.toLocaleString()} m³) is sufficient to meet estimated high-risk field demand (${water.highRiskRequired.toLocaleString()} m³).`;
    }

    const tbody = document.getElementById("waterTableBody");
    if (state.fields.length === 0) {
      tbody.innerHTML = `<tr><td colspan="7" class="muted-small">No fields registered in database yet.</td></tr>`;
      return;
    }

    tbody.innerHTML = state.fields
      .map((f) => {
        const risk = getRiskDisplay(f.prediction);
        const estNeed = estimateFieldWaterRequirement(f);
        const statusCls = f.irrigation_status === "Irrigated" ? "irrigated" : f.irrigation_status === "Scheduled" ? "scheduled" : "";
        return `
          <tr>
            <td><strong>${escapeHtml(f.field_name)}</strong><br><span class="muted-small">${escapeHtml(f.field_code)} (${escapeHtml(f.area)} ${escapeHtml(f.area_unit)})</span></td>
            <td><span class="risk-badge ${risk.cls}">${escapeHtml(risk.label)}</span></td>
            <td>${Number(f.features.soil_moisture_pct).toFixed(1)}%</td>
            <td>${estNeed.toLocaleString()} m³</td>
            <td><strong>${Number(f.allocated_water_m3 || 0).toLocaleString()} m³</strong></td>
            <td><span class="status-badge ${statusCls}">${escapeHtml(f.irrigation_status)}</span></td>
            <td>
              <div class="table-actions">
                <button type="button" class="btn btn-secondary btn-sm" data-action="select-alloc" data-id="${escapeHtml(f.id)}">Edit Allocation</button>
                <button type="button" class="btn btn-ghost btn-sm" data-action="clear-alloc" data-id="${escapeHtml(f.id)}">Reset</button>
              </div>
            </td>
          </tr>
        `;
      })
      .join("");
  }

  function renderEnvironmentalInsights() {
    const fields = state.fields;
    if (fields.length > 0) {
      const calcStats = (fn) => {
        const vals = fields.map(fn).map(Number);
        const avg = vals.reduce((a, b) => a + b, 0) / vals.length;
        return { avg, min: Math.min(...vals), max: Math.max(...vals) };
      };
      const m = calcStats((f) => f.features.soil_moisture_pct);
      const t = calcStats((f) => f.features.air_temperature_c);
      const h = calcStats((f) => f.features.relative_humidity_pct);
      const r = calcStats((f) => f.features.rainfall_7d_mm);

      document.getElementById("insAvgMoisture").textContent = `${m.avg.toFixed(1)}%`;
      document.getElementById("insMoistureRange").textContent = `Range: ${m.min.toFixed(1)}% – ${m.max.toFixed(1)}%`;
      document.getElementById("insAvgTemp").textContent = `${t.avg.toFixed(1)} °C`;
      document.getElementById("insTempRange").textContent = `Range: ${t.min.toFixed(1)} – ${t.max.toFixed(1)} °C`;
      document.getElementById("insAvgHumidity").textContent = `${h.avg.toFixed(1)}%`;
      document.getElementById("insHumidityRange").textContent = `Range: ${h.min.toFixed(1)}% – ${h.max.toFixed(1)}%`;
      document.getElementById("insAvgRainfall").textContent = `${r.avg.toFixed(1)} mm`;
      document.getElementById("insRainfallRange").textContent = `Range: ${r.min.toFixed(1)} – ${r.max.toFixed(1)} mm`;
    } else {
      ["insAvgMoisture", "insAvgTemp", "insAvgHumidity", "insAvgRainfall"].forEach((id) => {
        document.getElementById(id).textContent = "--";
      });
    }

    const impContainer = document.getElementById("featureImportanceContainer");
    const metaEl = document.getElementById("modelInfoMeta");
    if (state.modelInfo && state.modelInfo.feature_importances && Object.keys(state.modelInfo.feature_importances).length > 0) {
      metaEl.textContent = `Model: ${state.modelInfo.classifier_name || "Classifier"} & ${state.modelInfo.regressor_name || "Regressor"} (fetched live from /model-info).`;
      const entries = Object.entries(state.modelInfo.feature_importances);
      const maxVal = Math.max(...entries.map(([, v]) => v), 0.01);
      impContainer.innerHTML =
        `<div class="importance-list">` +
        entries
          .slice(0, 10)
          .map(([feat, val]) => {
            const pct = (val * 100).toFixed(1);
            const barWidth = Math.min(100, (val / maxVal) * 100).toFixed(1);
            const label = FEATURE_LABELS[feat] || feat;
            return `
              <div class="importance-row">
                <span>${escapeHtml(label)}</span>
                <div class="progress-track"><div class="progress-fill" style="width:${barWidth}%"></div></div>
                <strong>${pct}%</strong>
              </div>
            `;
          })
          .join("") +
        `</div>`;
    } else {
      metaEl.textContent = "Feature importance requires FastAPI /model-info connection.";
      impContainer.innerHTML = `
        <div class="alert-box alert-info">
          Model feature importance is currently unavailable because the FastAPI backend is offline or does not expose <code>/model-info</code>.
        </div>
      `;
    }

    const hlContainer = document.getElementById("environmentalHighlightsContainer");
    if (fields.length === 0) {
      hlContainer.innerHTML = `<p class="muted-small">Register fields to see environmental condition insights from MySQL.</p>`;
      return;
    }

    const dryFields = fields.filter((f) => Number(f.features.soil_moisture_pct) < 15);
    const hotFields = fields.filter((f) => Number(f.features.air_temperature_c) >= 35);
    const noRainFields = fields.filter((f) => Number(f.features.rainfall_7d_mm) <= 0.5);
    const lowHumidityFields = fields.filter((f) => Number(f.features.relative_humidity_pct) < 40);

    const cards = [];
    if (dryFields.length > 0) {
      cards.push(`<div class="insight-item danger"><strong>Low Soil Moisture (&lt; 15%):</strong> ${dryFields.map((f) => `${escapeHtml(f.field_name)} (${Number(f.features.soil_moisture_pct).toFixed(1)}%)`).join(", ")}</div>`);
    } else {
      cards.push(`<div class="insight-item"><strong>Soil Moisture:</strong> All registered fields currently have soil moisture &ge; 15%.</div>`);
    }

    if (hotFields.length > 0) {
      cards.push(`<div class="insight-item warn"><strong>High Air Temperature (&ge; 35 &deg;C):</strong> ${hotFields.map((f) => `${escapeHtml(f.field_name)} (${Number(f.features.air_temperature_c).toFixed(1)} °C)`).join(", ")}</div>`);
    } else {
      cards.push(`<div class="insight-item"><strong>Temperature:</strong> No fields currently exceed 35 &deg;C.</div>`);
    }

    if (noRainFields.length > 0) {
      cards.push(`<div class="insight-item warn"><strong>Minimal 7-Day Rainfall (&le; 0.5 mm):</strong> ${noRainFields.length} of ${fields.length} fields received negligible rainfall over the past 7 days.</div>`);
    } else {
      cards.push(`<div class="insight-item"><strong>Rainfall:</strong> All registered fields received &gt; 0.5 mm rainfall in the past 7 days.</div>`);
    }

    if (lowHumidityFields.length > 0) {
      cards.push(`<div class="insight-item warn"><strong>Low Relative Humidity (&lt; 40%):</strong> ${lowHumidityFields.map((f) => `${escapeHtml(f.field_name)} (${Number(f.features.relative_humidity_pct).toFixed(1)}%)`).join(", ")}</div>`);
    } else {
      cards.push(`<div class="insight-item"><strong>Humidity:</strong> Relative humidity is &ge; 40% across all fields.</div>`);
    }

    hlContainer.innerHTML = `<div class="insight-list">${cards.join("")}</div>`;
  }

  function renderReports() {
    const filtered = filterFields(state.fields, {
      search: document.getElementById("reportsSearch").value,
      crop: document.getElementById("reportsCropFilter").value,
      risk: document.getElementById("reportsRiskFilter").value,
      highRiskOnly: document.getElementById("reportsHighRiskOnly").checked,
    });

    const tbody = document.getElementById("reportsTableBody");
    if (filtered.length === 0) {
      tbody.innerHTML = `<tr><td colspan="9" class="muted-small">No fields match the report filters.</td></tr>`;
    } else {
      tbody.innerHTML = filtered
        .map((f) => {
          const risk = getRiskDisplay(f.prediction);
          const statusCls = f.irrigation_status === "Irrigated" ? "irrigated" : f.irrigation_status === "Scheduled" ? "scheduled" : "";
          return `
            <tr>
              <td><strong>${escapeHtml(f.field_name)}</strong> (${escapeHtml(f.field_code)})</td>
              <td>${escapeHtml(f.features.crop_type)}</td>
              <td>${escapeHtml(f.features.growth_stage)}</td>
              <td>${Number(f.features.soil_moisture_pct).toFixed(1)}%</td>
              <td>${Number(f.features.air_temperature_c).toFixed(1)} &deg;C</td>
              <td>${Number(f.features.relative_humidity_pct).toFixed(1)}%</td>
              <td>${Number(f.features.rainfall_7d_mm).toFixed(1)} mm</td>
              <td><span class="risk-badge ${risk.cls}">${escapeHtml(risk.label)}</span></td>
              <td><span class="status-badge ${statusCls}">${escapeHtml(f.irrigation_status)}</span></td>
            </tr>
          `;
        })
        .join("");
    }

    const selectedHistoryFieldId = document.getElementById("historyFieldSelect").value;
    const historyItems = selectedHistoryFieldId
      ? state.history.filter((h) => String(h.field_id) === String(selectedHistoryFieldId))
      : state.history;

    const hTbody = document.getElementById("historyTableBody");
    if (historyItems.length === 0) {
      hTbody.innerHTML = `<tr><td colspan="7" class="muted-small">No prediction history found in database yet. Run predictions to build history.</td></tr>`;
    } else {
      hTbody.innerHTML = historyItems
        .map((h) => {
          const risk = getRiskDisplay({ predicted_stress_level: h.predicted_stress_level });
          const timeStr = new Date(h.predicted_at).toLocaleString();
          const inp = h.input_features || {};
          return `
            <tr>
              <td>${escapeHtml(timeStr)}</td>
              <td><strong>${escapeHtml(h.field_name || "Standalone")}</strong><br><span class="muted-small">${escapeHtml(h.field_code || "")}</span></td>
              <td>${Number(inp.soil_moisture_pct ?? 0).toFixed(1)}%</td>
              <td>${Number(inp.air_temperature_c ?? 0).toFixed(1)}&deg;C / ${Number(inp.relative_humidity_pct ?? 0).toFixed(0)}% / ${Number(inp.rainfall_7d_mm ?? 0).toFixed(1)}mm</td>
              <td><span class="risk-badge ${risk.cls}">${escapeHtml(risk.label)}</span></td>
              <td>${escapeHtml(h.predicted_stress_index_0_to_100)} (${(Number(h.confidence_probability || 0) * 100).toFixed(0)}%)</td>
              <td>${escapeHtml(h.recommendation)}</td>
            </tr>
          `;
        })
        .join("");
    }
  }

  function populateSelects() {
    const fillOptions = (id, items) => {
      const el = document.getElementById(id);
      if (!el) return;
      el.innerHTML = items.map((v) => `<option value="${escapeHtml(v)}">${escapeHtml(v)}</option>`).join("");
    };

    fillOptions("fCropType", CROP_TYPES);
    fillOptions("fGrowthStage", GROWTH_STAGES);
    fillOptions("fSoilType", SOIL_TYPES);
    fillOptions("pCropType", CROP_TYPES);
    fillOptions("pGrowthStage", GROWTH_STAGES);
    fillOptions("pSoilType", SOIL_TYPES);

    ["overviewCropFilter", "fieldsCropFilter", "priorityCropFilter", "reportsCropFilter"].forEach((id) => {
      const el = document.getElementById(id);
      const current = el.value;
      el.innerHTML =
        `<option value="">All Crops</option>` +
        CROP_TYPES.map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`).join("");
      el.value = current;
    });
  }

  function syncFieldDropdowns() {
    const fieldOptions = state.fields
      .map(
        (f) =>
          `<option value="${escapeHtml(f.id)}">${escapeHtml(f.field_code)} — ${escapeHtml(f.field_name)} (${escapeHtml(f.features.crop_type)})</option>`
      )
      .join("");

    const predictSel = document.getElementById("predictFieldSelect");
    const prevPredict = predictSel.value;
    predictSel.innerHTML = `<option value="">-- Manual Input --</option>${fieldOptions}`;
    if (state.fields.some((f) => String(f.id) === String(prevPredict))) predictSel.value = prevPredict;

    const allocSel = document.getElementById("allocFieldSelect");
    const prevAlloc = allocSel.value;
    allocSel.innerHTML = state.fields.length ? fieldOptions : `<option value="">No registered fields</option>`;
    if (state.fields.some((f) => String(f.id) === String(prevAlloc))) allocSel.value = prevAlloc;
    updateAllocationHint();

    const histSel = document.getElementById("historyFieldSelect");
    const prevHist = histSel.value;
    histSel.innerHTML = `<option value="">All Fields</option>${fieldOptions}`;
    if (state.fields.some((f) => String(f.id) === String(prevHist))) histSel.value = prevHist;
  }

  function updateAllocationHint() {
    const fieldId = document.getElementById("allocFieldSelect").value;
    const field = state.fields.find((f) => String(f.id) === String(fieldId));
    const hint = document.getElementById("allocEstimateHint");
    if (!field) {
      hint.textContent = "Estimated field need: --";
      return;
    }
    const est = estimateFieldWaterRequirement(field);
    hint.textContent = `Estimated field need: ${est} m³ (current allocation: ${field.allocated_water_m3 || 0} m³)`;
  }

  function renderAll() {
    renderUserBox();
    syncFieldDropdowns();
    renderHighRiskBanner();
    renderOverview();
    renderFieldsTable();
    renderPriorityTable();
    renderWaterManagement();
    renderEnvironmentalInsights();
    renderReports();
  }

  // Form Helpers
  function fillFormFeatures(prefix, features) {
    document.getElementById(`${prefix}CropType`).value = features.crop_type;
    document.getElementById(`${prefix}GrowthStage`).value = features.growth_stage;
    document.getElementById(`${prefix}SoilType`).value = features.soil_type;
    document.getElementById(`${prefix}SoilMoisture`).value = features.soil_moisture_pct;
    document.getElementById(`${prefix}Temperature`).value = features.air_temperature_c;
    document.getElementById(`${prefix}Humidity`).value = features.relative_humidity_pct;
    document.getElementById(`${prefix}Rainfall`).value = features.rainfall_7d_mm;
    document.getElementById(`${prefix}SolarRadiation`).value = features.solar_radiation_mj_m2;
    document.getElementById(`${prefix}WindSpeed`).value = features.wind_speed_ms;
    document.getElementById(`${prefix}Et0`).value = features.et0_ref_evapotranspiration_mm;
    document.getElementById(`${prefix}Etc`).value = features.etc_crop_evapotranspiration_mm;
    document.getElementById(`${prefix}Eta`).value = features.eta_actual_evapotranspiration_mm;
    document.getElementById(`${prefix}Esi`).value = features.evaporative_stress_index;
    document.getElementById(`${prefix}Ndvi`).value = features.ndvi;
    document.getElementById(`${prefix}Vpd`).value = features.vapor_pressure_deficit_kpa;
    document.getElementById(`${prefix}HistStressDays`).value = features.historical_stress_days_30d;
  }

  function readFormFeatures(prefix) {
    return {
      crop_type: document.getElementById(`${prefix}CropType`).value,
      growth_stage: document.getElementById(`${prefix}GrowthStage`).value,
      soil_type: document.getElementById(`${prefix}SoilType`).value,
      soil_moisture_pct: Number(document.getElementById(`${prefix}SoilMoisture`).value),
      air_temperature_c: Number(document.getElementById(`${prefix}Temperature`).value),
      relative_humidity_pct: Number(document.getElementById(`${prefix}Humidity`).value),
      rainfall_7d_mm: Number(document.getElementById(`${prefix}Rainfall`).value),
      solar_radiation_mj_m2: Number(document.getElementById(`${prefix}SolarRadiation`).value),
      wind_speed_ms: Number(document.getElementById(`${prefix}WindSpeed`).value),
      et0_ref_evapotranspiration_mm: Number(document.getElementById(`${prefix}Et0`).value),
      etc_crop_evapotranspiration_mm: Number(document.getElementById(`${prefix}Etc`).value),
      eta_actual_evapotranspiration_mm: Number(document.getElementById(`${prefix}Eta`).value),
      evaporative_stress_index: Number(document.getElementById(`${prefix}Esi`).value),
      ndvi: Number(document.getElementById(`${prefix}Ndvi`).value),
      vapor_pressure_deficit_kpa: Number(document.getElementById(`${prefix}Vpd`).value),
      historical_stress_days_30d: parseInt(document.getElementById(`${prefix}HistStressDays`).value, 10),
    };
  }

  function resetFieldForm() {
    document.getElementById("fieldForm").reset();
    document.getElementById("editingFieldInternalId").value = "";
    document.getElementById("fieldFormTitle").textContent = "Register Agricultural Field";
    document.getElementById("cancelFieldEditBtn").classList.add("hidden");
  }

  function displayPredictionResult(prediction) {
    const emptyEl = document.getElementById("predictEmpty");
    const panelEl = document.getElementById("predictResultPanel");
    const risk = getRiskDisplay(prediction);

    emptyEl.classList.add("hidden");
    panelEl.classList.remove("hidden");

    const badge = document.getElementById("resRiskBadge");
    badge.textContent = risk.label;
    badge.className = `risk-badge ${risk.cls}`;

    document.getElementById("resRawLevel").textContent = `(Model class: ${prediction.predicted_stress_level})`;
    document.getElementById("resStressIndex").textContent = `${prediction.predicted_stress_index_0_to_100} / 100`;

    const bar = document.getElementById("resStressBar");
    bar.style.width = `${Math.min(100, Math.max(0, prediction.predicted_stress_index_0_to_100))}%`;
    bar.style.background =
      risk.key === "HIGH" ? "#b91c1c" : risk.key === "MEDIUM" ? "#c25e00" : "#2d6a4f";

    const probContainer = document.getElementById("resProbabilities");
    const probs = prediction.class_probabilities || {};
    const orderedLevels = ["Severe", "Moderate", "Low"].filter((k) => k in probs);
    for (const k of Object.keys(probs)) {
      if (!orderedLevels.includes(k)) orderedLevels.push(k);
    }

    probContainer.innerHTML = orderedLevels
      .map((label) => {
        const pct = ((Number(probs[label]) || 0) * 100).toFixed(1);
        const mapped = getRiskDisplay({ predicted_stress_level: label });
        const fillColor = mapped.key === "HIGH" ? "#b91c1c" : mapped.key === "MEDIUM" ? "#c25e00" : "#2d6a4f";
        return `
          <div class="prob-row">
            <span>${escapeHtml(label)}</span>
            <div class="progress-track">
              <div class="progress-fill" style="width:${pct}%; background:${fillColor}"></div>
            </div>
            <strong>${pct}%</strong>
          </div>
        `;
      })
      .join("");

    document.getElementById("resRecommendation").textContent = prediction.irrigation_priority_recommendation || "--";
    document.getElementById("resNote").textContent = prediction.note || "";
  }

  // CSV Export
  function exportFieldsToCsv() {
    const filtered = filterFields(state.fields, {
      search: document.getElementById("reportsSearch").value,
      crop: document.getElementById("reportsCropFilter").value,
      risk: document.getElementById("reportsRiskFilter").value,
      highRiskOnly: document.getElementById("reportsHighRiskOnly").checked,
    });

    if (filtered.length === 0) {
      showToast("No fields available to export.", true);
      return;
    }

    const headers = [
      "Field_ID",
      "Field_Name",
      "Area",
      "Area_Unit",
      "Crop_Type",
      "Growth_Stage",
      "Soil_Type",
      "Soil_Moisture_Pct",
      "Air_Temperature_C",
      "Relative_Humidity_Pct",
      "Rainfall_7d_mm",
      "Historical_Stress_Days_30d",
      "Predicted_Risk_Category",
      "Model_Stress_Level",
      "Model_Stress_Index_0_100",
      "Irrigation_Priority_Score",
      "Irrigation_Priority_Tier",
      "Estimated_Water_Need_m3",
      "Allocated_Water_m3",
      "Irrigation_Status",
      "Recommended_Action",
    ];

    const csvCell = (val) => `"${String(val ?? "").replace(/"/g, '""')}"`;

    const rows = filtered.map((f) => {
      const risk = getRiskDisplay(f.prediction);
      const priority = getFieldPriorityInfo(f);
      return [
        f.field_code,
        f.field_name,
        f.area,
        f.area_unit,
        f.features.crop_type,
        f.features.growth_stage,
        f.features.soil_type,
        f.features.soil_moisture_pct,
        f.features.air_temperature_c,
        f.features.relative_humidity_pct,
        f.features.rainfall_7d_mm,
        f.features.historical_stress_days_30d,
        risk.label,
        f.prediction ? f.prediction.predicted_stress_level : "Not Predicted",
        f.prediction ? f.prediction.predicted_stress_index_0_to_100 : "",
        priority.score >= 0 ? priority.score : "",
        priority.tier,
        priority.estimatedNeed,
        f.allocated_water_m3 || 0,
        f.irrigation_status,
        priority.action,
      ]
        .map(csvCell)
        .join(",");
    });

    const csvContent = [headers.join(","), ...rows].join("\r\n");
    const blob = new Blob([csvContent], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `crop_stress_report_${new Date().toISOString().slice(0, 10)}.csv`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
    showToast(`Exported ${filtered.length} field record(s) to CSV.`);
  }

  // Auth Modal Helpers
  function openAuthModal(mode = "login") {
    document.getElementById("authModal").classList.remove("hidden");
    document.getElementById("authErrorBox").classList.add("hidden");
    switchAuthTab(mode);
  }

  function closeAuthModal() {
    document.getElementById("authModal").classList.add("hidden");
  }

  function switchAuthTab(mode) {
    const isLogin = mode === "login";
    document.getElementById("loginForm").classList.toggle("hidden", !isLogin);
    document.getElementById("registerForm").classList.toggle("hidden", isLogin);
    document.getElementById("authTabLogin").className = isLogin ? "btn btn-primary btn-sm" : "btn btn-secondary btn-sm";
    document.getElementById("authTabRegister").className = !isLogin ? "btn btn-primary btn-sm" : "btn btn-secondary btn-sm";
    document.getElementById("authErrorBox").classList.add("hidden");
  }

  // Navigation
  function switchSection(sectionId) {
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.section === sectionId);
    });
    document.querySelectorAll(".page-section").forEach((sec) => {
      sec.classList.toggle("active", sec.id === `section-${sectionId}`);
    });
    const meta = SECTION_META[sectionId] || SECTION_META.overview;
    document.getElementById("pageTitle").textContent = meta.title;
    document.getElementById("pageSubtitle").textContent = meta.subtitle;
    document.getElementById("sidebar").classList.remove("open");
  }

  // Event Wiring
  function bindEvents() {
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.addEventListener("click", () => switchSection(btn.dataset.section));
    });

    document.querySelectorAll("[data-goto]").forEach((btn) => {
      btn.addEventListener("click", () => switchSection(btn.dataset.goto));
    });

    document.getElementById("menuToggleBtn").addEventListener("click", () => {
      document.getElementById("sidebar").classList.toggle("open");
    });

    // Auth Modal Events
    document.getElementById("openAuthModalBtn").addEventListener("click", () => openAuthModal("login"));
    document.getElementById("closeAuthModalBtn").addEventListener("click", closeAuthModal);
    document.getElementById("authTabLogin").addEventListener("click", () => switchAuthTab("login"));
    document.getElementById("authTabRegister").addEventListener("click", () => switchAuthTab("register"));

    document.getElementById("loginForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const errBox = document.getElementById("authErrorBox");
      const btn = document.getElementById("loginSubmitBtn");
      errBox.classList.add("hidden");
      btn.disabled = true;
      try {
        const res = await apiFetch("/auth/login", {
          method: "POST",
          body: JSON.stringify({
           username : document.getElementById("loginUsername").value.trim(),
            password: document.getElementById("loginPassword").value,
          }),
        });
        state.authToken = res.access_token;
        state.currentUser = res.user;
        saveStoredConfig();
        closeAuthModal();
        await loadBackendData();
        showToast(`Signed in as ${res.user.full_name}.`);
      } catch (err) {
        errBox.textContent = err.message;
        errBox.classList.remove("hidden");
      } finally {
        btn.disabled = false;
      }
    });

    document.getElementById("registerForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const errBox = document.getElementById("authErrorBox");
      const btn = document.getElementById("registerSubmitBtn");
      errBox.classList.add("hidden");
      btn.disabled = true;
      try {
        const res = await apiFetch("/auth/register", {
          method: "POST",
          body: JSON.stringify({
            full_name: document.getElementById("registerName").value.trim(),
           mobile_number : document.getElementById("registerMobile").value.trim(),
            password: document.getElementById("registerPassword").value,
          }),
        });
        state.authToken = res.access_token;
        state.currentUser = res.user;
        saveStoredConfig();
        closeAuthModal();
        await loadBackendData();
        showToast(`Account created for ${res.user.full_name}.`);
      } catch (err) {
        errBox.textContent = err.message;
        errBox.classList.remove("hidden");
      } finally {
        btn.disabled = false;
      }
    });

    document.getElementById("logoutBtn").addEventListener("click", async () => {
      state.authToken = "";
      state.currentUser = null;
      saveStoredConfig();
      await loadBackendData();
      showToast("Signed out.");
    });

    // API URL Connection
    document.getElementById("saveApiUrlBtn").addEventListener("click", async () => {
      state.apiBaseUrl = normalizeApiUrl(document.getElementById("apiUrlInput").value);
      document.getElementById("apiUrlInput").value = state.apiBaseUrl;
      saveStoredConfig();
      const ok = await checkApiHealth();
      if (ok) {
        await fetchCurrentUser();
        await fetchModelInfo();
        await loadBackendData();
      }
      showToast(
        ok
          ? state.dbConnected
            ? "Connected to FastAPI & MySQL."
            : "Connected to FastAPI (MySQL offline)."
          : "Could not reach FastAPI backend.",
        !ok || !state.dbConnected
      );
    });

    document.getElementById("refreshAllBtn").addEventListener("click", () => refreshAllFieldPredictions(false));
    document.getElementById("priorityRefreshBtn").addEventListener("click", () => refreshAllFieldPredictions(false));

    document.getElementById("viewHighRiskBtn").addEventListener("click", () => {
      switchSection("priority");
      document.getElementById("priorityHighRiskOnly").checked = true;
      renderPriorityTable();
    });

    document.getElementById("loadDemoFieldsBtn").addEventListener("click", async () => {
      if (!state.dbConnected) {
        showToast("MySQL database is offline. Connect MySQL before inserting sample fields.", true);
        return;
      }
      const existingCodes = new Set(state.fields.map((f) => f.field_code));
      const toAdd = SAMPLE_FIELD_TEMPLATES.filter((t) => !existingCodes.has(t.field_code));
      if (toAdd.length === 0) {
        showToast("All sample fields are already in the database.");
        return;
      }

      const btn = document.getElementById("loadDemoFieldsBtn");
      btn.disabled = true;
      btn.textContent = "Loading...";
      try {
        for (const tpl of toAdd) {
          await apiFetch("/fields", {
            method: "POST",
            body: JSON.stringify({ ...tpl, predict_now: true }),
          });
        }
        await loadBackendData();
        showToast(`Inserted ${toAdd.length} sample field(s) into MySQL with ML predictions.`);
      } catch (err) {
        showToast(`Failed to insert sample fields: ${err.message}`, true);
      } finally {
        btn.disabled = false;
        btn.textContent = "Load Sample Fields";
      }
    });

    // Overview, Fields, Priority, Reports filters
    ["overviewSearch", "overviewCropFilter", "overviewRiskFilter", "overviewHighRiskOnly"].forEach((id) => {
      document.getElementById(id).addEventListener("input", renderOverview);
      document.getElementById(id).addEventListener("change", renderOverview);
    });

    ["fieldsSearch", "fieldsCropFilter", "fieldsRiskFilter"].forEach((id) => {
      document.getElementById(id).addEventListener("input", renderFieldsTable);
      document.getElementById(id).addEventListener("change", renderFieldsTable);
    });

    ["prioritySearch", "priorityCropFilter", "priorityRiskFilter", "prioritySortSelect", "priorityHighRiskOnly"].forEach((id) => {
      document.getElementById(id).addEventListener("input", renderPriorityTable);
      document.getElementById(id).addEventListener("change", renderPriorityTable);
    });

    ["reportsSearch", "reportsCropFilter", "reportsRiskFilter", "reportsHighRiskOnly"].forEach((id) => {
      document.getElementById(id).addEventListener("input", renderReports);
      document.getElementById(id).addEventListener("change", renderReports);
    });

    document.getElementById("historyFieldSelect").addEventListener("change", renderReports);

    // Field Management Form
    document.getElementById("fillFieldDefaultsBtn").addEventListener("click", () => {
      fillFormFeatures("f", SAMPLE_PRESETS.moderate);
      if (!document.getElementById("fieldCode").value) {
        document.getElementById("fieldCode").value = `FLD_${Math.floor(100 + Math.random() * 900)}`;
      }
      if (!document.getElementById("fieldName").value) {
        document.getElementById("fieldName").value = "Central Plot";
      }
    });

    const handleSaveField = async (shouldPredict) => {
      const form = document.getElementById("fieldForm");
      if (!form.reportValidity()) return;

      const editingId = document.getElementById("editingFieldInternalId").value;
      const bodyPayload = {
        field_code: document.getElementById("fieldCode").value.trim(),
        field_name: document.getElementById("fieldName").value.trim(),
        area: Number(document.getElementById("fieldArea").value),
        area_unit: document.getElementById("fieldAreaUnit").value,
        features: readFormFeatures("f"),
        predict_now: shouldPredict,
      };

      const btn = document.getElementById("saveAndPredictFieldBtn");
      const saveOnlyBtn = document.getElementById("saveFieldOnlyBtn");
      btn.disabled = true;
      saveOnlyBtn.disabled = true;
      btn.textContent = shouldPredict ? "Saving & Predicting..." : "Saving...";

      try {
        const saved = editingId
          ? await apiFetch(`/fields/${editingId}`, { method: "PUT", body: JSON.stringify(bodyPayload) })
          : await apiFetch("/fields", { method: "POST", body: JSON.stringify(bodyPayload) });

        await loadBackendData();
        resetFieldForm();
        if (shouldPredict && getRiskKey(saved.prediction) === "HIGH") {
          showToast(`Warning: ${saved.field_name} (${saved.field_code}) classified as HIGH RISK!`, true);
        } else {
          showToast(`Saved ${saved.field_name} to MySQL${shouldPredict ? " with ML prediction" : ""}.`);
        }
      } catch (err) {
        showToast(`Could not save field: ${err.message}`, true);
      } finally {
        btn.disabled = false;
        saveOnlyBtn.disabled = false;
        btn.textContent = "Save & Predict Stress Risk";
      }
    };

    document.getElementById("fieldForm").addEventListener("submit", (e) => {
      e.preventDefault();
      handleSaveField(true);
    });

    document.getElementById("saveFieldOnlyBtn").addEventListener("click", () => handleSaveField(false));
    document.getElementById("cancelFieldEditBtn").addEventListener("click", resetFieldForm);

    // Table Row Actions
    document.getElementById("fieldsTableBody").addEventListener("click", async (e) => {
      const btn = e.target.closest("button[data-action]");
      if (!btn) return;
      const { action, id } = btn.dataset;
      const field = state.fields.find((f) => String(f.id) === String(id));
      if (!field) return;

      if (action === "predict-field") {
        btn.disabled = true;
        btn.textContent = "...";
        try {
          const updated = await apiFetch(`/fields/${field.id}/predict`, { method: "POST" });
          await loadBackendData();
          if (getRiskKey(updated.prediction) === "HIGH") {
            showToast(`Warning: ${updated.field_name} reached HIGH RISK!`, true);
          } else {
            showToast(`Predicted ${updated.field_name}: ${getRiskDisplay(updated.prediction).label}`);
          }
        } catch (err) {
          showToast(`Prediction error: ${err.message}`, true);
        } finally {
          btn.disabled = false;
          btn.textContent = "Predict";
        }
      } else if (action === "edit-field") {
        document.getElementById("editingFieldInternalId").value = field.id;
        document.getElementById("fieldCode").value = field.field_code;
        document.getElementById("fieldName").value = field.field_name;
        document.getElementById("fieldArea").value = field.area;
        document.getElementById("fieldAreaUnit").value = field.area_unit;
        fillFormFeatures("f", field.features);
        document.getElementById("fieldFormTitle").textContent = `Edit Field: ${field.field_name}`;
        document.getElementById("cancelFieldEditBtn").classList.remove("hidden");
        window.scrollTo({ top: 0, behavior: "smooth" });
      } else if (action === "delete-field") {
        try {
          await apiFetch(`/fields/${field.id}`, { method: "DELETE" });
          await loadBackendData();
          showToast(`Deleted field ${field.field_name} from MySQL.`);
        } catch (err) {
          showToast(`Delete failed: ${err.message}`, true);
        }
      }
    });

    document.getElementById("priorityTableBody").addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-action='quick-allocate']");
      if (!btn) return;
      const field = state.fields.find((f) => String(f.id) === String(btn.dataset.id));
      if (!field) return;
      switchSection("water");
      document.getElementById("allocFieldSelect").value = field.id;
      document.getElementById("allocAmountInput").value = estimateFieldWaterRequirement(field);
      updateAllocationHint();
    });

    document.getElementById("waterTableBody").addEventListener("click", async (e) => {
      const btn = e.target.closest("button[data-action]");
      if (!btn) return;
      const field = state.fields.find((f) => String(f.id) === String(btn.dataset.id));
      if (!field) return;

      if (btn.dataset.action === "select-alloc") {
        document.getElementById("allocFieldSelect").value = field.id;
        document.getElementById("allocAmountInput").value = field.allocated_water_m3 || estimateFieldWaterRequirement(field);
        document.getElementById("allocStatusSelect").value = field.irrigation_status || "Scheduled";
        updateAllocationHint();
      } else if (btn.dataset.action === "clear-alloc") {
        try {
          await apiFetch(`/fields/${field.id}/allocation`, {
            method: "PUT",
            body: JSON.stringify({ allocated_water_m3: 0, irrigation_status: "Pending" }),
          });
          await loadBackendData();
          showToast(`Reset water allocation for ${field.field_name}.`);
        } catch (err) {
          showToast(`Reset failed: ${err.message}`, true);
        }
      }
    });

    // Prediction Page
    document.querySelectorAll("[data-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const preset = SAMPLE_PRESETS[btn.dataset.preset];
        if (preset) {
          fillFormFeatures("p", preset);
          document.getElementById("predictFieldSelect").value = "";
        }
      });
    });

    document.getElementById("loadFieldToPredictBtn").addEventListener("click", () => {
      const id = document.getElementById("predictFieldSelect").value;
      const field = state.fields.find((f) => String(f.id) === String(id));
      if (!field) {
        showToast("Select a registered field first.", true);
        return;
      }
      fillFormFeatures("p", field.features);
      showToast(`Loaded parameters from ${field.field_name}.`);
    });

    document.getElementById("clearPredictBtn").addEventListener("click", () => {
      document.getElementById("predictForm").reset();
      document.getElementById("predictError").classList.add("hidden");
      document.getElementById("predictResultPanel").classList.add("hidden");
      document.getElementById("predictEmpty").classList.remove("hidden");
      state.lastStandalonePrediction = null;
    });

    document.getElementById("predictForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const features = readFormFeatures("p");
      const selectedFieldId = document.getElementById("predictFieldSelect").value;
      const loadingEl = document.getElementById("predictLoading");
      const errorEl = document.getElementById("predictError");
      const submitBtn = document.getElementById("predictSubmitBtn");

      errorEl.classList.add("hidden");
      loadingEl.classList.remove("hidden");
      submitBtn.disabled = true;

      try {
        const prediction = await apiFetch("/predict", {
          method: "POST",
          body: JSON.stringify({
            features,
            field_id: selectedFieldId ? Number(selectedFieldId) : null,
          }),
        });
        state.lastStandalonePrediction = { features, prediction };
        displayPredictionResult(prediction);
        await loadBackendData();

        if (getRiskKey(prediction) === "HIGH") {
          showToast("High Crop Stress Risk detected by ML model!", true);
        }
      } catch (err) {
        errorEl.textContent = `Prediction failed: ${err.message}. Verify FastAPI is running at ${state.apiBaseUrl}.`;
        errorEl.classList.remove("hidden");
      } finally {
        loadingEl.classList.add("hidden");
        submitBtn.disabled = false;
      }
    });

    document.getElementById("applyPredictionToFieldBtn").addEventListener("click", async () => {
      if (!state.lastStandalonePrediction) return;
      const fieldId = document.getElementById("predictFieldSelect").value;
      const field = state.fields.find((f) => String(f.id) === String(fieldId));
      if (!field) {
        showToast("Select a registered field in the dropdown above to update and save.", true);
        return;
      }
      try {
        await apiFetch(`/fields/${field.id}`, {
          method: "PUT",
          body: JSON.stringify({
            field_code: field.field_code,
            field_name: field.field_name,
            area: field.area,
            area_unit: field.area_unit,
            features: state.lastStandalonePrediction.features,
            predict_now: true,
          }),
        });
        await loadBackendData();
        showToast(`Saved ML prediction and parameters to ${field.field_name} in MySQL.`);
      } catch (err) {
        showToast(`Failed to update field: ${err.message}`, true);
      }
    });

    // Water Management Forms
    document.getElementById("waterBudgetForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const val = Math.max(0, Number(document.getElementById("totalWaterInput").value));
      try {
        await apiFetch("/water-budget", {
          method: "PUT",
          body: JSON.stringify({ total_water_m3: val }),
        });
        await loadBackendData();
        showToast(`Total available water updated to ${state.totalWater.toLocaleString()} m³.`);
      } catch (err) {
        showToast(`Failed to update water supply: ${err.message}`, true);
      }
    });

    document.getElementById("allocFieldSelect").addEventListener("change", updateAllocationHint);

    document.getElementById("allocationForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const fieldId = document.getElementById("allocFieldSelect").value;
      const field = state.fields.find((f) => String(f.id) === String(fieldId));
      if (!field) {
        showToast("Select a field to allocate water.", true);
        return;
      }
      const amount = Math.max(0, Number(document.getElementById("allocAmountInput").value));
      const status = document.getElementById("allocStatusSelect").value;

      const otherAllocated = state.fields
        .filter((f) => f.id !== field.id)
        .reduce((sum, f) => sum + (Number(f.allocated_water_m3) || 0), 0);

      try {
        await apiFetch(`/fields/${field.id}/allocation`, {
          method: "PUT",
          body: JSON.stringify({ allocated_water_m3: amount, irrigation_status: status }),
        });
        await loadBackendData();
        if (otherAllocated + amount > state.totalWater) {
          showToast(
            `Warning: Allocation exceeds total water supply (${otherAllocated + amount} m³ > ${state.totalWater} m³).`,
            true
          );
        } else {
          showToast(`Saved allocation (${amount} m³, ${status}) for ${field.field_name} in MySQL.`);
        }
      } catch (err) {
        showToast(`Allocation failed: ${err.message}`, true);
      }
    });

    document.getElementById("autoAllocateHighRiskBtn").addEventListener("click", async () => {
      try {
        await apiFetch("/water-budget/auto-allocate", { method: "POST" });
        await loadBackendData();
        showToast("Auto-allocated water to eligible high-risk fields in MySQL.");
      } catch (err) {
        showToast(`Auto-allocation failed: ${err.message}`, true);
      }
    });

    // Insights & Reports
    document.getElementById("reloadModelInfoBtn").addEventListener("click", async () => {
      await checkApiHealth();
      await fetchModelInfo();
      showToast(state.modelInfo ? "Reloaded model info from FastAPI." : "Could not load /model-info.", !state.modelInfo);
    });

    document.getElementById("exportCsvBtn").addEventListener("click", exportFieldsToCsv);

    document.getElementById("clearHistoryBtn").addEventListener("click", async () => {
      try {
        await apiFetch("/predictions/history", { method: "DELETE" });
        await loadBackendData();
        showToast("Cleared prediction history in database.");
      } catch (err) {
        showToast(`Failed to clear history: ${err.message}`, true);
      }
    });
  }

  // Initialization
  async function init() {
    document.getElementById("apiUrlInput").value = state.apiBaseUrl;
    populateSelects();
    fillFormFeatures("p", SAMPLE_PRESETS.moderate);
    bindEvents();
    renderAll();

    let healthy = await checkApiHealth();
    if (!healthy && state.apiBaseUrl !== getDefaultApiUrl()) {
      const previousUrl = state.apiBaseUrl;
      state.apiBaseUrl = getDefaultApiUrl();
      healthy = await checkApiHealth();
      if (healthy) {
        document.getElementById("apiUrlInput").value = state.apiBaseUrl;
        saveStoredConfig();
      } else {
        state.apiBaseUrl = previousUrl;
      }
    }

    if (healthy) {
      await fetchCurrentUser();
      await fetchModelInfo();
      await loadBackendData();
    } else {
      renderEnvironmentalInsights();
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
