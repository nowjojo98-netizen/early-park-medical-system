from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, FileResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import joblib
from datetime import datetime
import uvicorn
import os
import time
import json
import hashlib
import secrets
import sqlite3
from typing import Optional, List
from uuid import uuid4

try:
    import pandas as pd
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        confusion_matrix,
        classification_report,
    )
    EVALUATION_IMPORT_ERROR = None
except ImportError as exc:
    pd = None
    EVALUATION_IMPORT_ERROR = str(exc)

app = FastAPI(title="Smart IoMT Medical AI Server")


@app.middleware("http")
async def measure_response_time(request: Request, call_next):
    start_time = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start_time) * 1000
    response.headers["X-Response-Time-ms"] = f"{elapsed_ms:.2f}"
    return response


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Response-Time-ms"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(BASE_DIR, "medical_ai_model.pkl")
EVALUATION_FILE = os.path.join(BASE_DIR, "evaluation_dataset.csv")
TEST_EVALUATION_FILE = os.path.join(BASE_DIR, "test_dataset_1000.csv")
DB_FILE = os.path.join(BASE_DIR, "parkinson_diacure.db")
ADMIN_CONFIG_FILE = os.path.join(BASE_DIR, "admin_config.json")
MODEL_FEATURE_COLUMNS = ["heart_rate_bpm", "tremor_magnitude_rms_g", "tremor_dom_freq_hz", "emg_rms_uv"]
ai_model = None

if os.path.exists(MODEL_FILE):
    try:
        ai_model = joblib.load(MODEL_FILE)
        print("✅ تم تحميل نموذج الذكاء الاصطناعي بنجاح!")
    except Exception as e:
        print(f"⚠️ خطأ أثناء تحميل النموذج: {e}")
else:
    print("⚠️ تحذير: لم يتم العثور على medical_ai_model.pkl - سيتم استخدام نظام التقييم الاحتياطي.")


# ==============================================================================
# SQLite Persistent Database Layer
# ==============================================================================
def get_db():
    conn = sqlite3.connect(DB_FILE, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db():
    with get_db() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS doctors (
                doctor_id TEXT PRIMARY KEY,
                doctor_code TEXT NOT NULL,
                name TEXT NOT NULL,
                phone TEXT NOT NULL,
                organization TEXT NOT NULL,
                email TEXT DEFAULT '',
                account_id TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS patients (
                patient_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                email TEXT DEFAULT '',
                phone TEXT DEFAULT '',
                screening_score INTEGER,
                account_id TEXT,
                doctor_id TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS user_accounts (
                account_id TEXT PRIMARY KEY,
                role TEXT NOT NULL,
                identifier TEXT NOT NULL,
                profile_id TEXT,
                created_at TEXT NOT NULL,
                last_login TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS auth_sessions (
                session_token TEXT PRIMARY KEY,
                account_id TEXT,
                role TEXT NOT NULL,
                identifier TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS telemetry_readings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                received_at_ms INTEGER NOT NULL,
                patient_id TEXT,
                source TEXT NOT NULL,
                source_ar TEXT NOT NULL,
                source_en TEXT NOT NULL,
                bpm REAL NOT NULL,
                tremor_freq REAL NOT NULL,
                tremor_mag REAL NOT NULL,
                emg_rms REAL NOT NULL,
                tremor_band_ratio REAL DEFAULT 0.0,
                battery_pct REAL,
                battery_v REAL,
                rr_intervals_json TEXT DEFAULT '[]',
                hrv_available INTEGER NOT NULL DEFAULT 0,
                hrv_rmssd_ms REAL,
                hrv_sdnn_ms REAL,
                rr_interval_count INTEGER NOT NULL DEFAULT 0,
                hrv_note TEXT DEFAULT '',
                status_ar TEXT NOT NULL,
                status_en TEXT NOT NULL,
                risk_ar TEXT NOT NULL,
                risk_en TEXT NOT NULL,
                confidence REAL NOT NULL,
                ai_confidence REAL NOT NULL,
                model_response_time_ms REAL NOT NULL,
                color TEXT NOT NULL,
                prediction_code INTEGER NOT NULL,
                reading_status_ar TEXT NOT NULL,
                reading_status_en TEXT NOT NULL,
                reading_consistent INTEGER NOT NULL,
                abnormal_parameter_count INTEGER NOT NULL,
                parkinson_screening_flag INTEGER NOT NULL,
                parkinson_screening_probability REAL NOT NULL,
                irregular_reasons_ar_json TEXT DEFAULT '[]',
                irregular_reasons_en_json TEXT DEFAULT '[]',
                smoothed_prediction INTEGER,
                smoothed_status_ar TEXT DEFAULT '',
                smoothed_status_en TEXT DEFAULT '',
                explainability_json TEXT DEFAULT '[]'
            );

            CREATE INDEX IF NOT EXISTS idx_telemetry_patient ON telemetry_readings(patient_id);
            CREATE INDEX IF NOT EXISTS idx_telemetry_received ON telemetry_readings(received_at_ms);
            """
        )
        # Safe migration for existing SQLite databases
        cols = [r[1] for r in conn.execute("PRAGMA table_info(telemetry_readings)").fetchall()]
        if "battery_pct" not in cols:
            conn.execute("ALTER TABLE telemetry_readings ADD COLUMN battery_pct REAL")
        if "battery_v" not in cols:
            conn.execute("ALTER TABLE telemetry_readings ADD COLUMN battery_v REAL")
        if "tremor_band_ratio" not in cols:
            conn.execute("ALTER TABLE telemetry_readings ADD COLUMN tremor_band_ratio REAL DEFAULT 0.0")
        if "smoothed_prediction" not in cols:
            conn.execute("ALTER TABLE telemetry_readings ADD COLUMN smoothed_prediction INTEGER")
        if "smoothed_status_ar" not in cols:
            conn.execute("ALTER TABLE telemetry_readings ADD COLUMN smoothed_status_ar TEXT DEFAULT ''")
        if "smoothed_status_en" not in cols:
            conn.execute("ALTER TABLE telemetry_readings ADD COLUMN smoothed_status_en TEXT DEFAULT ''")
        if "explainability_json" not in cols:
            conn.execute("ALTER TABLE telemetry_readings ADD COLUMN explainability_json TEXT DEFAULT '[]'")


init_db()


def row_to_telemetry_dict(row: sqlite3.Row) -> dict:
    item = dict(row)
    item["rr_intervals_ms"] = json.loads(item.pop("rr_intervals_json", "[]") or "[]")
    item["irregular_reasons_ar"] = json.loads(item.pop("irregular_reasons_ar_json", "[]") or "[]")
    item["irregular_reasons_en"] = json.loads(item.pop("irregular_reasons_en_json", "[]") or "[]")
    item["explainability"] = json.loads(item.pop("explainability_json", "[]") or "[]")
    item["hrv_available"] = bool(item.get("hrv_available"))
    item["reading_consistent"] = bool(item.get("reading_consistent"))
    item["parkinson_screening_flag"] = bool(item.get("parkinson_screening_flag"))
    return item


def fetch_telemetry_records(patient_id: Optional[str] = None, limit: int = 100) -> List[dict]:
    with get_db() as conn:
        if patient_id is None:
            rows = conn.execute(
                "SELECT * FROM telemetry_readings ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM telemetry_readings WHERE patient_id = ? ORDER BY id DESC LIMIT ?",
                (patient_id, limit),
            ).fetchall()
    return [row_to_telemetry_dict(r) for r in reversed(rows)]


def load_admin_config():
    configured_email = os.getenv("PARKINSON_ADMIN_EMAIL", "").strip().casefold()
    configured = {"email": configured_email, "password_hash": ""}
    if os.path.exists(ADMIN_CONFIG_FILE):
        try:
            with open(ADMIN_CONFIG_FILE, "r", encoding="utf-8") as file:
                saved = json.load(file)
                configured.update({
                    "email": str(saved.get("email", configured_email)).strip().casefold(),
                    "password_hash": str(saved.get("password_hash", "")),
                })
        except Exception as exc:
            print(f"⚠️ تعذر قراءة إعداد الأدمن: {exc}")
    return configured


admin_config = load_admin_config()


def password_digest(password: str):
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


class LoginRequest(BaseModel):
    role: str
    identifier: str
    password: str


class LogoutRequest(BaseModel):
    session_token: str


def require_admin_session(session_token: Optional[str]):
    if not session_token:
        raise HTTPException(status_code=403, detail="Admin access required")
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM auth_sessions WHERE session_token = ?",
            (session_token,),
        ).fetchone()
    if not row or row["role"] != "admin":
        raise HTTPException(status_code=403, detail="Admin access required")
    return dict(row)


def revoke_sessions_for(account_id: Optional[str] = None, identifier: Optional[str] = None, role: Optional[str] = None):
    norm_id = identifier.strip().casefold() if identifier else None
    with get_db() as conn:
        if account_id:
            conn.execute("DELETE FROM auth_sessions WHERE account_id = ?", (account_id,))
        if norm_id:
            if role is None:
                conn.execute("DELETE FROM auth_sessions WHERE LOWER(TRIM(identifier)) = ?", (norm_id,))
            else:
                conn.execute(
                    "DELETE FROM auth_sessions WHERE LOWER(TRIM(identifier)) = ? AND role = ?",
                    (norm_id, role),
                )


class TelemetryData(BaseModel):
    bpm: float
    tremor_freq: float
    tremor_mag: float = 0.20
    tremor_band_ratio: Optional[float] = None
    emg_rms: float
    battery_pct: Optional[float] = None
    battery_v: Optional[float] = None
    patient_id: Optional[str] = None
    rr_intervals_ms: Optional[List[float]] = None


class ManualTelemetryData(TelemetryData):
    """قراءة يتم إدخالها يدويًا من لوحة التحكم."""


class DoctorProfile(BaseModel):
    name: str
    phone: str
    organization: str
    email: Optional[str] = None
    account_id: Optional[str] = None
    session_token: Optional[str] = None


class PatientProfile(BaseModel):
    name: str
    email: Optional[str] = None
    phone: Optional[str] = None
    screening_score: Optional[int] = None
    account_id: Optional[str] = None
    session_token: Optional[str] = None


class ScreeningUpdateRequest(BaseModel):
    screening_score: int


class DoctorLinkRequest(BaseModel):
    doctor_id: str


@app.post("/api/auth/login")
def login(request: LoginRequest):
    role = request.role.strip().casefold()
    identifier = request.identifier.strip()
    password = request.password
    if role not in {"patient", "doctor", "admin"} or not identifier or not password:
        raise HTTPException(status_code=400, detail="Role, identifier, and password are required")

    normalized_identifier = identifier.casefold()
    first_admin_setup = False
    account_id = None

    with get_db() as conn:
        if role == "admin":
            if "@" not in normalized_identifier:
                raise HTTPException(status_code=400, detail="Admin identifier must be a valid email")
            if not admin_config["email"]:
                admin_config["email"] = normalized_identifier
                admin_config["password_hash"] = password_digest(password)
                with open(ADMIN_CONFIG_FILE, "w", encoding="utf-8") as file:
                    json.dump(admin_config, file, ensure_ascii=False, indent=2)
                first_admin_setup = True
            elif normalized_identifier != admin_config["email"] or password_digest(password) != admin_config["password_hash"]:
                raise HTTPException(status_code=401, detail="Invalid admin credentials")
        else:
            now_iso = datetime.now().isoformat()
            existing_account = conn.execute(
                "SELECT * FROM user_accounts WHERE role = ? AND LOWER(identifier) = ?",
                (role, normalized_identifier),
            ).fetchone()
            if existing_account:
                account_id = existing_account["account_id"]
                conn.execute(
                    "UPDATE user_accounts SET last_login = ? WHERE account_id = ?",
                    (now_iso, account_id),
                )
            else:
                account_id = f"acc_{uuid4().hex[:12]}"
                conn.execute(
                    """
                    INSERT INTO user_accounts (account_id, role, identifier, profile_id, created_at, last_login)
                    VALUES (?, ?, ?, NULL, ?, ?)
                    """,
                    (account_id, role, identifier, now_iso, now_iso),
                )

        session_token = secrets.token_urlsafe(32)
        created_at = datetime.now().isoformat()
        conn.execute(
            """
            INSERT INTO auth_sessions (session_token, account_id, role, identifier, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (session_token, account_id, role, identifier, created_at),
        )

    return {
        "session_token": session_token,
        "account_id": account_id,
        "role": role,
        "identifier": identifier,
        "created_at": created_at,
        "first_admin_setup": first_admin_setup,
        "message": "Admin account provisioned" if first_admin_setup else "Login successful",
    }


@app.get("/api/auth/me")
def get_current_session(session_token: Optional[str] = None):
    if not session_token:
        raise HTTPException(status_code=401, detail="Session expired or account deleted")
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM auth_sessions WHERE session_token = ?",
            (session_token,),
        ).fetchone()
    if not row:
        raise HTTPException(status_code=401, detail="Session expired or account deleted")
    return dict(row)


@app.post("/api/auth/logout")
def logout(request: LogoutRequest):
    with get_db() as conn:
        conn.execute("DELETE FROM auth_sessions WHERE session_token = ?", (request.session_token,))
    return {"status": "success"}


@app.get("/api/admin/overview")
def admin_overview(session_token: Optional[str] = None):
    require_admin_session(session_token)

    with get_db() as conn:
        doctor_rows = conn.execute("SELECT * FROM doctors ORDER BY created_at DESC").fetchall()
        patient_rows = conn.execute("SELECT * FROM patients ORDER BY created_at DESC").fetchall()
        account_rows = conn.execute("SELECT * FROM user_accounts ORDER BY created_at DESC").fetchall()
        session_rows = conn.execute("SELECT * FROM auth_sessions").fetchall()
        total_readings = conn.execute("SELECT COUNT(*) AS cnt FROM telemetry_readings").fetchone()["cnt"]

        doctor_map = {r["doctor_id"]: dict(r) for r in doctor_rows}
        patient_map = {r["patient_id"]: dict(r) for r in patient_rows}
        account_map = {r["account_id"]: dict(r) for r in account_rows}

        doctors = []
        for doc in doctor_map.values():
            linked_patients = [
                {
                    "patient_id": p["patient_id"],
                    "name": p["name"],
                    "email": p.get("email") or "",
                }
                for p in patient_map.values()
                if p.get("doctor_id") == doc["doctor_id"]
            ]
            account = account_map.get(doc.get("account_id") or "")
            doctors.append({
                **doc,
                "email": doc.get("email") or (account["identifier"] if account else ""),
                "last_login": account["last_login"] if account else None,
                "patients_count": len(linked_patients),
                "linked_patients": linked_patients,
            })

        patients = []
        for pat in patient_map.values():
            doc = doctor_map.get(pat.get("doctor_id") or "")
            readings_count = conn.execute(
                "SELECT COUNT(*) AS cnt FROM telemetry_readings WHERE patient_id = ?",
                (pat["patient_id"],),
            ).fetchone()["cnt"]
            recent_pat_readings = fetch_telemetry_records(patient_id=pat["patient_id"], limit=20)
            account = account_map.get(pat.get("account_id") or "")
            patients.append({
                **pat,
                "email": pat.get("email") or (account["identifier"] if account else ""),
                "last_login": account["last_login"] if account else None,
                "doctor_name": doc.get("name") if doc else None,
                "doctor_organization": doc.get("organization") if doc else None,
                "readings_count": readings_count,
                "latest_reading": recent_pat_readings[-1] if recent_pat_readings else None,
                "readings": recent_pat_readings,
            })

        accounts = []
        for acc in account_map.values():
            profile_name = None
            pid = acc.get("profile_id")
            if acc["role"] == "doctor" and pid in doctor_map:
                profile_name = doctor_map[pid]["name"]
            elif acc["role"] == "patient" and pid in patient_map:
                profile_name = patient_map[pid]["name"]
            active_sessions_count = sum(1 for s in session_rows if s["account_id"] == acc["account_id"])
            accounts.append({
                **acc,
                "profile_name": profile_name,
                "active_sessions": active_sessions_count,
            })

        recent_raw = fetch_telemetry_records(limit=100)
        enriched_readings = []
        for record in recent_raw:
            pid = record.get("patient_id")
            enriched_readings.append({
                **record,
                "patient_name": patient_map.get(pid, {}).get("name") if pid else None,
            })

    return {
        "status": "success",
        "admin_email": admin_config.get("email"),
        "summary": {
            "doctors": len(doctors),
            "patients": len(patients),
            "accounts": len(accounts),
            "telemetry_readings": total_readings,
        },
        "doctors": doctors,
        "patients": patients,
        "accounts": accounts,
        "recent_readings": enriched_readings,
    }


def _delete_doctor_internal(doctor_id: str):
    with get_db() as conn:
        doctor_row = conn.execute("SELECT * FROM doctors WHERE doctor_id = ?", (doctor_id,)).fetchone()
        if not doctor_row:
            return None
        doctor = dict(doctor_row)
        affected_rows = conn.execute(
            "SELECT patient_id FROM patients WHERE doctor_id = ?",
            (doctor_id,),
        ).fetchall()
        affected_patients = [r["patient_id"] for r in affected_rows]

        conn.execute("UPDATE patients SET doctor_id = NULL WHERE doctor_id = ?", (doctor_id,))
        conn.execute("DELETE FROM doctors WHERE doctor_id = ?", (doctor_id,))

        linked_acc_rows = conn.execute(
            "SELECT * FROM user_accounts WHERE account_id = ? OR profile_id = ?",
            (doctor.get("account_id"), doctor_id),
        ).fetchall()
        linked_acc_ids = [r["account_id"] for r in linked_acc_rows]
        for r in linked_acc_rows:
            conn.execute("DELETE FROM user_accounts WHERE account_id = ?", (r["account_id"],))

    for r in linked_acc_rows:
        revoke_sessions_for(account_id=r["account_id"], identifier=r["identifier"], role="doctor")
    if doctor.get("email"):
        revoke_sessions_for(identifier=doctor["email"], role="doctor")

    return {"deleted_doctor_id": doctor_id, "unlinked_patients": affected_patients, "deleted_accounts": linked_acc_ids}


def _delete_patient_internal(patient_id: str):
    with get_db() as conn:
        patient_row = conn.execute("SELECT * FROM patients WHERE patient_id = ?", (patient_id,)).fetchone()
        if not patient_row:
            return None
        patient = dict(patient_row)
        conn.execute("DELETE FROM telemetry_readings WHERE patient_id = ?", (patient_id,))
        conn.execute("DELETE FROM patients WHERE patient_id = ?", (patient_id,))

        linked_acc_rows = conn.execute(
            "SELECT * FROM user_accounts WHERE account_id = ? OR profile_id = ?",
            (patient.get("account_id"), patient_id),
        ).fetchall()
        linked_acc_ids = [r["account_id"] for r in linked_acc_rows]
        for r in linked_acc_rows:
            conn.execute("DELETE FROM user_accounts WHERE account_id = ?", (r["account_id"],))

    for r in linked_acc_rows:
        revoke_sessions_for(account_id=r["account_id"], identifier=r["identifier"], role="patient")
    if patient.get("email"):
        revoke_sessions_for(identifier=patient["email"], role="patient")

    return {"deleted_patient_id": patient_id, "deleted_accounts": linked_acc_ids}


@app.delete("/api/admin/doctors/{doctor_id}")
def admin_delete_doctor(doctor_id: str, session_token: Optional[str] = None):
    require_admin_session(session_token)
    result = _delete_doctor_internal(doctor_id)
    if not result:
        raise HTTPException(status_code=404, detail="Doctor profile not found")
    return {"status": "success", **result}


@app.delete("/api/admin/patients/{patient_id}")
def admin_delete_patient(patient_id: str, session_token: Optional[str] = None):
    require_admin_session(session_token)
    result = _delete_patient_internal(patient_id)
    if not result:
        raise HTTPException(status_code=404, detail="Patient profile not found")
    return {"status": "success", **result}


@app.delete("/api/admin/accounts/{account_id}")
def admin_delete_account(account_id: str, session_token: Optional[str] = None):
    require_admin_session(session_token)
    with get_db() as conn:
        acc_row = conn.execute("SELECT * FROM user_accounts WHERE account_id = ?", (account_id,)).fetchone()
        if not acc_row:
            raise HTTPException(status_code=404, detail="Account not found")
        account = dict(acc_row)
        conn.execute("DELETE FROM user_accounts WHERE account_id = ?", (account_id,))

    revoke_sessions_for(account_id=account_id, identifier=account.get("identifier"), role=account.get("role"))
    profile_id = account.get("profile_id")
    if account["role"] == "doctor" and profile_id:
        _delete_doctor_internal(profile_id)
    elif account["role"] == "patient" and profile_id:
        _delete_patient_internal(profile_id)

    return {"status": "success", "deleted_account_id": account_id, "deleted_profile_id": profile_id}


def assess_reading_consistency(data: TelemetryData):
    """تصنيف انتظام القراءة للمشاركة مع الطبيب، وليس تشخيصًا طبيًا مستقلًا."""
    reasons_ar = []
    reasons_en = []

    if data.bpm < 60 or data.bpm > 100:
        reasons_ar.append("معدل النبض خارج النطاق المعتاد")
        reasons_en.append("heart rate outside the usual range")
    if data.tremor_freq > 7:
        reasons_ar.append("تردد الرعشة مرتفع")
        reasons_en.append("high tremor frequency")
    elif 4 <= data.tremor_freq <= 7 and data.emg_rms > 1200:
        reasons_ar.append("تردد رعشة مع نشاط عضلي مرتفع")
        reasons_en.append("tremor frequency with high muscle activity")
    if data.emg_rms > 180:
        reasons_ar.append("نشاط العضلة أعلى من المستوى المتابع")
        reasons_en.append("muscle activity above the monitored level")

    abnormal_parameter_count = len(reasons_ar)
    is_regular = abnormal_parameter_count == 0
    screening_probability = 0.0 if abnormal_parameter_count < 2 else round(min(95.0, 45.0 + abnormal_parameter_count * 15.0), 1)
    return {
        "reading_status_ar": "القراءة منتظمة" if is_regular else "القراءة غير منتظمة",
        "reading_status_en": "Regular reading" if is_regular else "Irregular reading",
        "reading_consistent": is_regular,
        "abnormal_parameter_count": abnormal_parameter_count,
        "parkinson_screening_flag": abnormal_parameter_count >= 2,
        "parkinson_screening_probability": screening_probability,
        "irregular_reasons_ar": reasons_ar,
        "irregular_reasons_en": reasons_en,
    }


def calculate_hrv(rr_intervals_ms: Optional[List[float]]):
    """Calculate time-domain HRV (RMSSD & SDNN) from valid consecutive NN/RR intervals."""
    if not rr_intervals_ms:
        return {
            "hrv_available": False,
            "hrv_rmssd_ms": None,
            "hrv_sdnn_ms": None,
            "rr_interval_count": 0,
            "hrv_note": "RR intervals are required; BPM alone cannot calculate HRV.",
        }

    valid = []
    for interval in rr_intervals_ms:
        try:
            value = float(interval)
            if 300.0 <= value <= 2000.0:
                valid.append(value)
        except (TypeError, ValueError):
            continue

    if len(valid) < 2:
        return {
            "hrv_available": False,
            "hrv_rmssd_ms": None,
            "hrv_sdnn_ms": None,
            "rr_interval_count": len(valid),
            "hrv_note": "At least two valid RR intervals are required for HRV.",
        }

    values = np.asarray(valid, dtype=float)
    differences = np.diff(values)
    rmssd = float(np.sqrt(np.mean(np.square(differences))))
    sdnn = float(np.std(values, ddof=1))
    return {
        "hrv_available": True,
        "hrv_rmssd_ms": round(rmssd, 2),
        "hrv_sdnn_ms": round(sdnn, 2),
        "rr_interval_count": len(valid),
        "hrv_note": "Time-domain HRV calculated from supplied RR intervals.",
    }


FEATURE_META = {
    "tremor_dom_freq_hz": {
        "ar": "تردد الرعشة",
        "en": "Tremor Frequency",
        "fmt": lambda d: f"{float(d.tremor_freq):.2f} Hz",
    },
    "emg_rms_uv": {
        "ar": "نشاط العضلة",
        "en": "Muscle Activity (EMG)",
        "fmt": lambda d: f"{float(d.emg_rms):.1f} uV",
    },
    "tremor_magnitude_rms_g": {
        "ar": "شدة التسارع",
        "en": "Tremor Magnitude",
        "fmt": lambda d: f"{float(d.tremor_mag):.3f} g",
    },
    "heart_rate_bpm": {
        "ar": "معدل النبض",
        "en": "Heart Rate",
        "fmt": lambda d: f"{float(d.bpm):.1f} BPM",
    },
}


def compute_band_power_ratio_4_6hz(data: TelemetryData) -> float:
    """
    يحسب نسبة طاقة نطاق باركنسون (4-6 Hz).
    إذا أرسل الـ Pico القيمة المحسوبة بالـ DFT (tremor_band_ratio) تُستخدم مباشرة،
    وإلا يتم تقديرها من تردد الرعشة السائد وشدته.
    """
    if data.tremor_band_ratio is not None and np.isfinite(float(data.tremor_band_ratio)):
        return round(max(0.0, min(1.0, float(data.tremor_band_ratio))), 3)
    freq = float(data.tremor_freq or 0.0)
    mag = float(data.tremor_mag or 0.0)
    if mag < 0.02 or freq <= 0.0:
        return 0.0
    if 4.0 <= freq <= 6.0:
        return 0.82
    if 3.0 <= freq < 4.0 or 6.0 < freq <= 7.0:
        return 0.35
    return 0.12


def build_explainability(data: TelemetryData) -> List[dict]:
    """يستخرج مساهمة كل مؤشر في قرار الموديل (feature_importances_)."""
    raw_importances = None
    if ai_model is not None and hasattr(ai_model, "feature_importances_"):
        try:
            imp_arr = np.asarray(ai_model.feature_importances_, dtype=float)
            cols = list(getattr(ai_model, "feature_names_in_", MODEL_FEATURE_COLUMNS))
            if len(imp_arr) == len(cols) and np.sum(imp_arr) > 0:
                norm_arr = imp_arr / np.sum(imp_arr)
                raw_importances = dict(zip(cols, norm_arr))
        except Exception:
            raw_importances = None

    if not raw_importances:
        raw_importances = {
            "tremor_dom_freq_hz": 0.42,
            "emg_rms_uv": 0.28,
            "tremor_magnitude_rms_g": 0.20,
            "heart_rate_bpm": 0.10,
        }

    items = []
    for col in MODEL_FEATURE_COLUMNS:
        meta = FEATURE_META[col]
        contrib_pct = round(float(raw_importances.get(col, 0.0)) * 100.0, 1)
        items.append({
            "feature": col,
            "label_ar": meta["ar"],
            "label_en": meta["en"],
            "value_str": meta["fmt"](data),
            "contribution_pct": contrib_pct,
        })

    items.sort(key=lambda x: x["contribution_pct"], reverse=True)
    return items


def apply_temporal_smoothing(current_pred: int, patient_id: Optional[str]) -> dict:
    """
    تصويت الأغلبية لآخر 3 قراءات (شاملة القراءة الحالية) لتقليل الإنذارات الكاذبة
    قبل تغيير الحالة من طبيعي إلى اشتباه رعشة.
    """
    recent = fetch_telemetry_records(patient_id=patient_id, limit=2)
    votes = [int(r.get("prediction_code", 0)) for r in recent] + [int(current_pred)]
    window_size = len(votes)

    counts = {}
    for v in votes:
        counts[v] = counts.get(v, 0) + 1

    # في حال التعادل، تُعطى الأولوية للقراءة الحالية
    smoothed_pred = max(
        counts.keys(),
        key=lambda k: (counts[k], 1 if k == int(current_pred) else 0),
    )
    sm_diag = DIAGNOSES.get(smoothed_pred, DIAGNOSES[0])
    return {
        "smoothed_prediction": int(smoothed_pred),
        "smoothed_status_ar": sm_diag["status_ar"],
        "smoothed_status_en": sm_diag["status_en"],
        "smoothing_window_size": window_size,
        "smoothing_votes": votes,
    }


def analyze_telemetry(data: TelemetryData, source: str):
    """تحليل القراءة وتخزينها في SQLite مع التفسير وتصويت آخر 3 قراءات."""
    input_values = [[data.bpm, data.tremor_mag, data.tremor_freq, data.emg_rms]]
    input_features = (
        pd.DataFrame(input_values, columns=MODEL_FEATURE_COLUMNS)
        if pd is not None else np.array(input_values)
    )

    model_start_time = time.perf_counter()
    if ai_model is not None:
        try:
            prediction = int(ai_model.predict(input_features)[0])
            if hasattr(ai_model, "predict_proba"):
                probabilities = ai_model.predict_proba(input_features)[0]
                classes = list(getattr(ai_model, "classes_", range(len(probabilities))))
                class_index = classes.index(prediction) if prediction in classes else int(np.argmax(probabilities))
                confidence = round(float(probabilities[class_index]) * 100, 1)
            else:
                confidence = 80.0
        except Exception as e:
            print(f"خطأ التنبؤ: {e}")
            prediction = 0
            confidence = 80.0
    else:
        if 4.0 <= data.tremor_freq <= 7.0 and data.emg_rms > 1200:
            prediction = 1
        elif data.tremor_freq > 7.0:
            prediction = 2
        else:
            prediction = 0
        confidence = 88.5

    model_response_time_ms = round((time.perf_counter() - model_start_time) * 1000, 2)
    result = DIAGNOSES.get(prediction, DIAGNOSES[0])
    consistency = assess_reading_consistency(data)
    hrv = calculate_hrv(data.rr_intervals_ms)
    band_ratio = compute_band_power_ratio_4_6hz(data)
    explainability = build_explainability(data)
    smoothing = apply_temporal_smoothing(prediction, data.patient_id)

    now_ts = datetime.now().strftime("%H:%M:%S")
    received_ms = int(time.time() * 1000)
    rr_list = data.rr_intervals_ms or []

    with get_db() as conn:
        cur = conn.execute(
            """
            INSERT INTO telemetry_readings (
                timestamp, received_at_ms, patient_id, source, source_ar, source_en,
                bpm, tremor_freq, tremor_mag, emg_rms, tremor_band_ratio, battery_pct, battery_v,
                rr_intervals_json, hrv_available, hrv_rmssd_ms, hrv_sdnn_ms, rr_interval_count, hrv_note,
                status_ar, status_en, risk_ar, risk_en,
                confidence, ai_confidence, model_response_time_ms, color, prediction_code,
                reading_status_ar, reading_status_en, reading_consistent,
                abnormal_parameter_count, parkinson_screening_flag, parkinson_screening_probability,
                irregular_reasons_ar_json, irregular_reasons_en_json,
                smoothed_prediction, smoothed_status_ar, smoothed_status_en, explainability_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now_ts,
                received_ms,
                data.patient_id,
                source,
                "إدخال يدوي" if source == "manual" else "حساس",
                "Manual" if source == "manual" else "Sensor",
                data.bpm,
                data.tremor_freq,
                data.tremor_mag,
                data.emg_rms,
                band_ratio,
                data.battery_pct,
                data.battery_v,
                json.dumps(rr_list),
                1 if hrv["hrv_available"] else 0,
                hrv["hrv_rmssd_ms"],
                hrv["hrv_sdnn_ms"],
                hrv["rr_interval_count"],
                hrv["hrv_note"],
                result["status_ar"],
                result["status_en"],
                result["risk_ar"],
                result["risk_en"],
                confidence,
                confidence,
                model_response_time_ms,
                result["color"],
                prediction,
                consistency["reading_status_ar"],
                consistency["reading_status_en"],
                1 if consistency["reading_consistent"] else 0,
                consistency["abnormal_parameter_count"],
                1 if consistency["parkinson_screening_flag"] else 0,
                consistency["parkinson_screening_probability"],
                json.dumps(consistency["irregular_reasons_ar"], ensure_ascii=False),
                json.dumps(consistency["irregular_reasons_en"], ensure_ascii=False),
                smoothing["smoothed_prediction"],
                smoothing["smoothed_status_ar"],
                smoothing["smoothed_status_en"],
                json.dumps(explainability, ensure_ascii=False),
            ),
        )
        record_id = cur.lastrowid

    record = {
        "id": record_id,
        "timestamp": now_ts,
        "received_at_ms": received_ms,
        "patient_id": data.patient_id,
        "source": source,
        "source_ar": "إدخال يدوي" if source == "manual" else "حساس",
        "source_en": "Manual" if source == "manual" else "Sensor",
        "bpm": data.bpm,
        "tremor_freq": data.tremor_freq,
        "tremor_mag": data.tremor_mag,
        "tremor_band_ratio": band_ratio,
        "emg_rms": data.emg_rms,
        "battery_pct": data.battery_pct,
        "battery_v": data.battery_v,
        "rr_intervals_ms": rr_list,
        **hrv,
        "status_ar": result["status_ar"],
        "status_en": result["status_en"],
        "risk_ar": result["risk_ar"],
        "risk_en": result["risk_en"],
        "confidence": confidence,
        "ai_confidence": confidence,
        "model_response_time_ms": model_response_time_ms,
        "color": result["color"],
        "prediction_code": prediction,
        **consistency,
        **smoothing,
        "explainability": explainability,
    }

    return {"status": "success", "analysis": record}


DIAGNOSES = {
    0: {
        "status_ar": "سليم - لا توجد أعراض (No Tremor)",
        "status_en": "Normal (No Tremor)",
        "risk_ar": "منخفض",
        "risk_en": "Low",
        "color": "green",
    },
    1: {
        "status_ar": "اشتباه رعشة باركنسون (Rest Tremor)",
        "status_en": "Suspected Parkinson's Rest Tremor",
        "risk_ar": "مرتفع",
        "risk_en": "High",
        "color": "red",
    },
    2: {
        "status_ar": "رعشة حركية (Postural/Kinetic Tremor)",
        "status_en": "Postural / Kinetic Tremor",
        "risk_ar": "متوسط",
        "risk_en": "Moderate",
        "color": "orange",
    },
}


@app.post("/api/telemetry")
def receive_telemetry(data: TelemetryData):
    start_time = time.perf_counter()
    result = analyze_telemetry(data, source="sensor")
    result["backend_response_time_ms"] = round((time.perf_counter() - start_time) * 1000, 2)
    return result


@app.post("/api/telemetry/manual")
def receive_manual_telemetry(data: ManualTelemetryData):
    start_time = time.perf_counter()
    result = analyze_telemetry(data, source="manual")
    result["backend_response_time_ms"] = round((time.perf_counter() - start_time) * 1000, 2)
    return result


@app.get("/api/telemetry")
@app.get("/api/telemetry/latest")
def get_latest_telemetry(patient_id: Optional[str] = None):
    readings = fetch_telemetry_records(patient_id=patient_id, limit=1)
    if not readings:
        return {}
    return readings[-1]


@app.get("/api/history")
def get_history(patient_id: Optional[str] = None, limit: int = 100):
    return fetch_telemetry_records(patient_id=patient_id, limit=max(1, min(limit, 1000)))


# ==============================================================================
# Medical PDF Report Generator (Zero external PDF dependencies required)
# ==============================================================================
def _pdf_escape(text: str) -> str:
    safe = "".join(ch if 32 <= ord(ch) <= 126 else "?" for ch in str(text))
    return safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _wrap_text(text: str, max_chars: int = 86) -> List[str]:
    words = str(text).split()
    if not words:
        return [""]
    lines = []
    current = words[0]
    for w in words[1:]:
        if len(current) + 1 + len(w) <= max_chars:
            current += " " + w
        else:
            lines.append(current)
            current = w
    lines.append(current)
    return lines


def build_clinical_pdf_bytes(report_ctx: dict) -> bytes:
    """
    Generates a clean, structured A4 clinical summary PDF using pure PDF 1.4 operators
    so it runs on any Python installation without external C/font dependencies.
    """
    pages_ops: List[List[str]] = [[]]
    y = 775.0

    def new_page():
        nonlocal y
        pages_ops.append([])
        y = 785.0

    def ensure_space(needed: float):
        if y - needed < 55:
            new_page()

    def add_rect(x: float, bottom_y: float, w: float, h: float, rgb=(0.94, 0.97, 0.99), stroke_rgb=None):
        r, g, b = rgb
        ops = [f"q {r:.3f} {g:.3f} {b:.3f} rg"]
        if stroke_rgb:
            sr, sg, sb = stroke_rgb
            ops.append(f"{sr:.3f} {sg:.3f} {sb:.3f} RG 0.8 w {x:.1f} {bottom_y:.1f} {w:.1f} {h:.1f} re B")
        else:
            ops.append(f"{x:.1f} {bottom_y:.1f} {w:.1f} {h:.1f} re f")
        ops.append("Q")
        pages_ops[-1].append(" ".join(ops))

    def add_line(x1: float, y1: float, x2: float, y2: float, rgb=(0.78, 0.85, 0.90), width: float = 0.8):
        r, g, b = rgb
        pages_ops[-1].append(
            f"q {r:.3f} {g:.3f} {b:.3f} RG {width:.2f} w {x1:.1f} {y1:.1f} m {x2:.1f} {y2:.1f} l S Q"
        )

    def add_text(x: float, ty: float, text: str, size: float = 10.0, bold: bool = False, rgb=(0.08, 0.16, 0.25)):
        font = "/F2" if bold else "/F1"
        r, g, b = rgb
        escaped = _pdf_escape(text)
        pages_ops[-1].append(
            f"BT {font} {size:.1f} Tf {r:.3f} {g:.3f} {b:.3f} rg 1 0 0 1 {x:.1f} {ty:.1f} Tm ({escaped}) Tj ET"
        )

    def section_heading(title: str):
        nonlocal y
        ensure_space(34)
        y -= 8
        add_rect(42, y - 4, 511, 20, rgb=(0.89, 0.95, 0.98))
        add_rect(42, y - 4, 4, 20, rgb=(0.06, 0.56, 0.68))
        add_text(52, y + 2, title.upper(), size=10.5, bold=True, rgb=(0.05, 0.24, 0.38))
        y -= 18

    # Top Clinical Header Banner
    add_rect(42, 742, 511, 66, rgb=(0.05, 0.20, 0.34))
    add_rect(42, 742, 511, 4, rgb=(0.19, 0.84, 0.91))
    add_text(56, 784, "PARKINSON DIACURE", size=17, bold=True, rgb=(1.0, 1.0, 1.0))
    add_text(56, 767, "AI Neuro-Monitoring & Clinical Decision Support Report", size=10.5, bold=False, rgb=(0.76, 0.93, 0.97))
    add_text(56, 752, f"Generated: {report_ctx['generated_at']}   |   Report ID: {report_ctx['report_id']}", size=8.5, rgb=(0.65, 0.82, 0.90))
    y = 726.0

    # 1. Patient & Care Coordination Card
    section_heading("1. Patient & Care Coordination Profile")
    add_rect(42, y - 44, 511, 48, rgb=(0.97, 0.99, 1.0), stroke_rgb=(0.82, 0.89, 0.94))
    add_text(52, y - 10, f"Patient Name: {report_ctx['patient_name']}", size=10, bold=True)
    add_text(315, y - 10, f"Patient ID: {report_ctx['patient_id']}", size=9.5, rgb=(0.25, 0.36, 0.45))
    add_text(52, y - 25, f"Assigned Clinician: {report_ctx['doctor_name']}", size=9.5)
    add_text(315, y - 25, f"Facility: {report_ctx['doctor_org']}", size=9.5, rgb=(0.25, 0.36, 0.45))
    add_text(52, y - 39, f"Contact: {report_ctx['patient_contact']}   |   Telemetry Window: {report_ctx['window_label']}", size=9.0, rgb=(0.30, 0.40, 0.48))
    y -= 58

    # 2. Initial Clinical Screening (10-Question Assessment)
    section_heading("2. Initial Clinical Screening (10-Item Questionnaire)")
    score_val = report_ctx["screening_score"]
    score_str = f"{score_val}%" if score_val is not None else "Not Completed"
    is_high_screen = score_val is not None and score_val > 50
    box_bg = (1.0, 0.94, 0.95) if is_high_screen else (0.93, 0.98, 0.96)
    box_border = (0.88, 0.35, 0.42) if is_high_screen else (0.15, 0.72, 0.62)
    add_rect(42, y - 36, 511, 40, rgb=box_bg, stroke_rgb=box_border)
    add_text(52, y - 12, f"Screening Indicator Score: {score_str}", size=11, bold=True,
             rgb=(0.72, 0.12, 0.20) if is_high_screen else (0.04, 0.44, 0.38))
    add_text(52, y - 27, report_ctx["screening_summary"], size=9.2, rgb=(0.15, 0.24, 0.32))
    y -= 50

    # 3. Vital, Movement & HRV Summary Metrics
    section_heading("3. Vital, Tremor & HRV Summary Metrics")
    headers = ["Parameter", "Mean", "Min", "Max", "Clinical / Reference Band"]
    col_x = [50, 215, 280, 345, 410]
    add_rect(42, y - 16, 511, 18, rgb=(0.10, 0.24, 0.38))
    for cx, h_txt in zip(col_x, headers):
        add_text(cx, y - 11, h_txt, size=9, bold=True, rgb=(1.0, 1.0, 1.0))
    y -= 18

    for idx, row in enumerate(report_ctx["summary_rows"]):
        ensure_space(18)
        if idx % 2 == 1:
            add_rect(42, y - 15, 511, 16, rgb=(0.96, 0.98, 0.99))
        for cx, val in zip(col_x, row):
            add_text(cx, y - 11, str(val), size=9, bold=(cx == 50))
        add_line(42, y - 16, 553, y - 16, rgb=(0.86, 0.91, 0.94), width=0.5)
        y -= 17
    y -= 6

    # 4. AI Interpretation & Irregularity Flags
    section_heading("4. AI Model Interpretation & Irregularity Analysis")
    ai_lines = [
        f"Total Readings Evaluated: {report_ctx['readings_count']}   |   Mean AI Model Confidence: {report_ctx['mean_confidence']}",
        f"AI Classification Breakdown: {report_ctx['ai_breakdown']}",
        f"Regular vs. Irregular Readings: {report_ctx['regular_count']} Regular  /  {report_ctx['irregular_count']} Irregular",
        f"Key Technical Flags: {report_ctx['top_flags']}",
    ]
    for line in ai_lines:
        for wrapped in _wrap_text(line, max_chars=92):
            ensure_space(15)
            add_text(50, y - 6, wrapped, size=9.3)
            y -= 14
    y -= 4

    # 5. Clinical Follow-Up Recommendations & Disclaimer
    section_heading("5. Follow-Up Recommendations & Medical Disclaimer")
    for rec in report_ctx["recommendations"]:
        for i, wrapped in enumerate(_wrap_text(rec, max_chars=90)):
            ensure_space(15)
            prefix = "- " if i == 0 else "  "
            add_text(50, y - 6, prefix + wrapped, size=9.3)
            y -= 14

    ensure_space(34)
    y -= 6
    add_rect(42, y - 24, 511, 26, rgb=(0.99, 0.97, 0.91), stroke_rgb=(0.88, 0.72, 0.30))
    add_text(
        50,
        y - 9,
        "DISCLAIMER: Technical monitoring & screening support output only. Not a standalone medical diagnosis.",
        size=8.4,
        bold=True,
        rgb=(0.48, 0.34, 0.05),
    )
    add_text(
        50,
        y - 20,
        "All findings must be interpreted alongside clinical examination by a qualified neurologist or physician.",
        size=8.2,
        rgb=(0.48, 0.34, 0.05),
    )
    y -= 36

    # 6. Recent Telemetry Log Table
    if report_ctx["recent_table"]:
        section_heading("6. Recent Telemetry Log (Latest Readings)")
        t_headers = ["Time", "Source", "BPM", "HRV (ms)", "Freq (Hz)", "Mag (g)", "EMG (uV)", "AI Assessment"]
        t_x = [48, 96, 144, 184, 246, 300, 350, 405]
        add_rect(42, y - 16, 511, 18, rgb=(0.10, 0.24, 0.38))
        for cx, h_txt in zip(t_x, t_headers):
            add_text(cx, y - 11, h_txt, size=8.3, bold=True, rgb=(1.0, 1.0, 1.0))
        y -= 18

        for idx, trow in enumerate(report_ctx["recent_table"]):
            ensure_space(16)
            if idx % 2 == 1:
                add_rect(42, y - 14, 511, 15, rgb=(0.96, 0.98, 0.99))
            for cx, val in zip(t_x, trow):
                add_text(cx, y - 10, str(val)[:26], size=8.2)
            add_line(42, y - 15, 553, y - 15, rgb=(0.86, 0.91, 0.94), width=0.5)
            y -= 15

    # Assemble raw PDF 1.4 binary objects
    num_pages = len(pages_ops)
    objects: List[bytes] = []
    kids_refs = " ".join(f"{5 + 2 * i} 0 R" for i in range(num_pages))

    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [ {kids_refs} ] /Count {num_pages} >>".encode("ascii"))
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")

    for i, ops in enumerate(pages_ops):
        footer_op = (
            f"BT /F1 8 Tf 0.45 0.53 0.60 rg 1 0 0 1 42 28 Tm "
            f"(Parkinson Diacure Clinical Report  |  Page {i + 1} of {num_pages}) Tj ET"
        )
        stream_str = "\n".join(ops + [footer_op]) + "\n"
        stream_bytes = stream_str.encode("latin-1", errors="replace")
        content_obj_num = 6 + 2 * i
        page_obj = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
            f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> "
            f"/Contents {content_obj_num} 0 R >>"
        ).encode("ascii")
        content_obj = (
            f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"endstream"
        )
        objects.append(page_obj)
        objects.append(content_obj)

    pdf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for obj_idx, obj_bytes in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf.extend(f"{obj_idx} 0 obj\n".encode("ascii"))
        pdf.extend(obj_bytes)
        pdf.extend(b"\nendobj\n")

    xref_offset = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("ascii"))

    pdf.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(pdf)


@app.get("/api/report/pdf")
def generate_medical_pdf_report(
    patient_id: Optional[str] = None,
    screening_score: Optional[int] = None,
    limit: int = 30,
):
    """توليد وتنزيل تقرير طبي PDF شامل للمريض أو الطبيب."""
    patient_name = "Direct Monitoring Session (Unlinked)"
    patient_id_label = patient_id or "N/A"
    patient_contact = "Not specified"
    doctor_name = "Unassigned"
    doctor_org = "General Monitoring"
    effective_screening = screening_score

    if patient_id:
        with get_db() as conn:
            pat_row = conn.execute("SELECT * FROM patients WHERE patient_id = ?", (patient_id,)).fetchone()
            if pat_row:
                pat = dict(pat_row)
                patient_name = pat.get("name") or patient_name
                contact_parts = [p for p in [pat.get("phone"), pat.get("email")] if p]
                if contact_parts:
                    patient_contact = " / ".join(contact_parts)
                if effective_screening is None and pat.get("screening_score") is not None:
                    effective_screening = pat.get("screening_score")
                if pat.get("doctor_id"):
                    doc_row = conn.execute(
                        "SELECT * FROM doctors WHERE doctor_id = ?",
                        (pat["doctor_id"],),
                    ).fetchone()
                    if doc_row:
                        doctor_name = doc_row["name"]
                        doctor_org = doc_row["organization"]

    records = fetch_telemetry_records(patient_id=patient_id, limit=max(1, min(limit, 200)))
    if not records and patient_id:
        records = fetch_telemetry_records(patient_id=None, limit=max(1, min(limit, 200)))

    if effective_screening is None:
        screening_summary = "Initial 10-question clinical screening was not submitted in this session."
    elif effective_screening > 50:
        screening_summary = f"Score {effective_screening}% (>50% threshold): Elevated symptom indicators; specialist review advised."
    else:
        screening_summary = f"Score {effective_screening}% (<=50% threshold): Low symptom indicator score; continue routine monitoring."

    if records:
        bpms = [float(r["bpm"]) for r in records]
        freqs = [float(r["tremor_freq"]) for r in records]
        mags = [float(r["tremor_mag"]) for r in records]
        emgs = [float(r["emg_rms"]) for r in records]
        confs = [float(r["ai_confidence"]) for r in records]
        rmssds = [float(r["hrv_rmssd_ms"]) for r in records if r.get("hrv_available") and r.get("hrv_rmssd_ms") is not None]
        sdnns = [float(r["hrv_sdnn_ms"]) for r in records if r.get("hrv_available") and r.get("hrv_sdnn_ms") is not None]

        window_label = f"{records[0]['timestamp']} - {records[-1]['timestamp']} ({len(records)} records)"
        hrv_rmssd_row = (
            ["HRV - RMSSD (ms)", f"{np.mean(rmssds):.2f}", f"{np.min(rmssds):.2f}", f"{np.max(rmssds):.2f}", "Time-domain vagal tone"]
            if rmssds else
            ["HRV - RMSSD (ms)", "N/A", "N/A", "N/A", "Requires ECG RR intervals"]
        )
        hrv_sdnn_row = (
            ["HRV - SDNN (ms)", f"{np.mean(sdnns):.2f}", f"{np.min(sdnns):.2f}", f"{np.max(sdnns):.2f}", "Overall beat variability"]
            if sdnns else
            ["HRV - SDNN (ms)", "N/A", "N/A", "N/A", "Requires ECG RR intervals"]
        )

        summary_rows = [
            ["Heart Rate (BPM)", f"{np.mean(bpms):.1f}", f"{np.min(bpms):.1f}", f"{np.max(bpms):.1f}", "60.0 - 100.0 BPM"],
            hrv_rmssd_row,
            hrv_sdnn_row,
            ["Tremor Frequency (Hz)", f"{np.mean(freqs):.2f}", f"{np.min(freqs):.2f}", f"{np.max(freqs):.2f}", "4.0 - 6.0 Hz rest band"],
            ["Tremor Magnitude (g)", f"{np.mean(mags):.3f}", f"{np.min(mags):.3f}", f"{np.max(mags):.3f}", "< 0.120 g resting baseline"],
            ["Muscle Activity EMG (uV)", f"{np.mean(emgs):.1f}", f"{np.min(emgs):.1f}", f"{np.max(emgs):.1f}", "<= 180.0 uV monitored"],
        ]

        status_counts = {}
        for r in records:
            label = r.get("status_en") or "Normal"
            status_counts[label] = status_counts.get(label, 0) + 1
        ai_breakdown = ", ".join(f"{k}: {v} ({round(v / len(records) * 100)}%)" for k, v in status_counts.items())

        regular_count = sum(1 for r in records if r.get("reading_consistent"))
        irregular_count = len(records) - regular_count

        all_flags = []
        for r in records:
            all_flags.extend(r.get("irregular_reasons_en") or [])
        if all_flags:
            flag_freq = {}
            for fl in all_flags:
                flag_freq[fl] = flag_freq.get(fl, 0) + 1
            sorted_flags = sorted(flag_freq.items(), key=lambda x: x[1], reverse=True)
            top_flags = "; ".join(f"{k} ({v}x)" for k, v in sorted_flags[:3])
        else:
            top_flags = "None detected across recorded window"

        mean_confidence = f"{np.mean(confs):.1f}%"
        mean_freq = float(np.mean(freqs))
        mean_emg = float(np.mean(emgs))
        mean_bpm = float(np.mean(bpms))

        recommendations = []
        if (4.0 <= mean_freq <= 6.5 and np.mean(mags) > 0.12) or irregular_count > len(records) * 0.3:
            recommendations.append(
                "Schedule a specialist neurology consultation to review resting tremor frequency (4-6 Hz) and motor telemetry trends."
            )
        else:
            recommendations.append(
                "Motor tremor parameters remain within stable baseline limits; continue scheduled daily wearable monitoring."
            )
        if mean_emg > 180:
            recommendations.append(
                "Elevated mean EMG muscle activity detected (>180 uV); verify resting limb posture during measurements and review with clinician."
            )
        if mean_bpm < 60 or mean_bpm > 100:
            recommendations.append(
                f"Mean heart rate ({mean_bpm:.1f} BPM) fell outside 60-100 BPM; correlate with medication timing and resting state."
            )
        if not rmssds:
            recommendations.append(
                "Connect ECG RR-interval telemetry (rr_intervals_ms) to include autonomic HRV (RMSSD/SDNN) markers in future reports."
            )

        recent_table = []
        for r in records[-12:]:
            hrv_cell = f"{r['hrv_rmssd_ms']}/{r['hrv_sdnn_ms']}" if r.get("hrv_available") else "--"
            recent_table.append([
                r.get("timestamp", "--"),
                r.get("source_en", "--"),
                f"{r.get('bpm', 0):.1f}",
                hrv_cell,
                f"{r.get('tremor_freq', 0):.2f}",
                f"{r.get('tremor_mag', 0):.3f}",
                f"{r.get('emg_rms', 0):.1f}",
                r.get("risk_en", "--"),
            ])
    else:
        window_label = "No telemetry records captured yet"
        summary_rows = [
            ["Heart Rate (BPM)", "--", "--", "--", "60.0 - 100.0 BPM"],
            ["HRV - RMSSD (ms)", "--", "--", "--", "Requires ECG RR intervals"],
            ["HRV - SDNN (ms)", "--", "--", "--", "Requires ECG RR intervals"],
            ["Tremor Frequency (Hz)", "--", "--", "--", "4.0 - 6.0 Hz rest band"],
            ["Tremor Magnitude (g)", "--", "--", "--", "< 0.120 g resting baseline"],
            ["Muscle Activity EMG (uV)", "--", "--", "--", "<= 180.0 uV monitored"],
        ]
        ai_breakdown = "No telemetry readings available yet"
        regular_count = 0
        irregular_count = 0
        top_flags = "N/A"
        mean_confidence = "--"
        recommendations = [
            "Record at least one live sensor session or manual telemetry entry before clinical review."
        ]
        recent_table = []

    report_ctx = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "report_id": f"PD-{uuid4().hex[:8].upper()}",
        "patient_name": patient_name,
        "patient_id": patient_id_label,
        "patient_contact": patient_contact,
        "doctor_name": doctor_name,
        "doctor_org": doctor_org,
        "window_label": window_label,
        "screening_score": effective_screening,
        "screening_summary": screening_summary,
        "readings_count": len(records),
        "mean_confidence": mean_confidence,
        "ai_breakdown": ai_breakdown,
        "regular_count": regular_count,
        "irregular_count": irregular_count,
        "top_flags": top_flags,
        "summary_rows": summary_rows,
        "recommendations": recommendations,
        "recent_table": recent_table,
    }

    pdf_bytes = build_clinical_pdf_bytes(report_ctx)
    safe_slug = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in patient_name).strip("_") or "Patient"
    filename = f"Parkinson_Diacure_Report_{safe_slug}_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf"

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


def calculate_model_metrics():
    if ai_model is None:
        return {"available": False, "message": "AI model is not loaded"}
    if pd is None:
        return {
            "available": False,
            "message": "Install pandas and scikit-learn to enable model evaluation",
            "details": EVALUATION_IMPORT_ERROR,
        }
    evaluation_file = TEST_EVALUATION_FILE if os.path.exists(TEST_EVALUATION_FILE) else EVALUATION_FILE
    if not os.path.exists(evaluation_file):
        return {
            "available": False,
            "message": "No test/evaluation CSV was found next to app.py",
        }

    required_columns = ["bpm", "tremor_freq", "tremor_mag", "emg_rms", "label"]
    try:
        df = pd.read_csv(evaluation_file)
        if all(column in df.columns for column in MODEL_FEATURE_COLUMNS + ["label"]):
            df = df[MODEL_FEATURE_COLUMNS + ["label"]].copy()
            X_test = df[MODEL_FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
            y_test = pd.to_numeric(df["label"], errors="coerce")
        else:
            missing = [column for column in required_columns if column not in df.columns]
            if missing:
                return {"available": False, "message": f"Missing columns: {', '.join(missing)}"}
            df = df.dropna(subset=required_columns)
            feature_aliases = {
                "heart_rate_bpm": "bpm",
                "tremor_magnitude_rms_g": "tremor_mag",
                "tremor_dom_freq_hz": "tremor_freq",
                "emg_rms_uv": "emg_rms",
            }
            X_test = pd.DataFrame({
                model_column: pd.to_numeric(df[csv_column], errors="coerce")
                for model_column, csv_column in feature_aliases.items()
            })[MODEL_FEATURE_COLUMNS]
            y_test = pd.to_numeric(df["label"], errors="coerce")
        if df.empty:
            return {"available": False, "message": "Evaluation dataset is empty"}

        valid_rows = X_test.notna().all(axis=1) & y_test.notna()
        X_test = X_test.loc[valid_rows]
        y_test = y_test.loc[valid_rows].astype(int)
        if X_test.empty:
            return {"available": False, "message": "Evaluation dataset has no valid numeric rows"}

        y_pred = [int(value) for value in ai_model.predict(X_test)]
        labels = sorted(set(y_test.tolist()) | set(y_pred))
        return {
            "available": True,
            "samples": int(len(X_test)),
            "accuracy": round(float(accuracy_score(y_test, y_pred) * 100), 2),
            "balanced_accuracy": round(float(balanced_accuracy_score(y_test, y_pred) * 100), 2),
            "precision": round(float(precision_score(y_test, y_pred, labels=labels, average="weighted", zero_division=0) * 100), 2),
            "recall": round(float(recall_score(y_test, y_pred, labels=labels, average="weighted", zero_division=0) * 100), 2),
            "f1_score": round(float(f1_score(y_test, y_pred, labels=labels, average="weighted", zero_division=0) * 100), 2),
            "labels": labels,
            "confusion_matrix": confusion_matrix(y_test, y_pred, labels=labels).tolist(),
            "classification_report": classification_report(y_test, y_pred, labels=labels, output_dict=True, zero_division=0),
            "note": "Performance on the supplied labeled dataset; not a clinical validation result.",
        }
    except Exception as exc:
        return {"available": False, "message": f"Evaluation failed: {exc}"}


@app.get("/api/model-metrics")
def get_model_metrics():
    start_time = time.perf_counter()
    result = calculate_model_metrics()
    result["response_time_ms"] = round((time.perf_counter() - start_time) * 1000, 2)
    return result


@app.post("/api/doctors")
def create_doctor(profile: DoctorProfile):
    normalized_name = " ".join(profile.name.casefold().split())
    with get_db() as conn:
        existing_rows = conn.execute("SELECT name FROM doctors").fetchall()
        for existing in existing_rows:
            if " ".join(existing["name"].casefold().split()) == normalized_name:
                raise HTTPException(status_code=409, detail="A doctor with the same name already exists")

        session = None
        if profile.session_token:
            s_row = conn.execute(
                "SELECT * FROM auth_sessions WHERE session_token = ?",
                (profile.session_token,),
            ).fetchone()
            if s_row:
                session = dict(s_row)

        account_id = profile.account_id or (session.get("account_id") if session else None)
        email = profile.email or (session.get("identifier") if session else "")

        doctor_id = f"doc_{uuid4().hex[:12]}"
        doctor_code = uuid4().hex[:8].upper()
        created_at = datetime.now().isoformat()

        conn.execute(
            """
            INSERT INTO doctors (doctor_id, doctor_code, name, phone, organization, email, account_id, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (doctor_id, doctor_code, profile.name, profile.phone, profile.organization, email, account_id, created_at),
        )
        if account_id:
            conn.execute(
                "UPDATE user_accounts SET profile_id = ? WHERE account_id = ?",
                (doctor_id, account_id),
            )

    return {
        "doctor_id": doctor_id,
        "doctor_code": doctor_code,
        "name": profile.name,
        "phone": profile.phone,
        "organization": profile.organization,
        "email": email,
        "account_id": account_id,
        "created_at": created_at,
    }


@app.get("/api/doctors")
def list_doctors():
    with get_db() as conn:
        rows = conn.execute("SELECT doctor_id, name, organization FROM doctors ORDER BY created_at ASC").fetchall()
    unique_doctors = {}
    for doctor in rows:
        key = " ".join(doctor["name"].casefold().split())
        unique_doctors.setdefault(key, {
            "doctor_id": doctor["doctor_id"],
            "name": doctor["name"],
            "organization": doctor["organization"],
        })
    return list(unique_doctors.values())


@app.post("/api/patients")
def create_patient(profile: PatientProfile):
    with get_db() as conn:
        session = None
        if profile.session_token:
            s_row = conn.execute(
                "SELECT * FROM auth_sessions WHERE session_token = ?",
                (profile.session_token,),
            ).fetchone()
            if s_row:
                session = dict(s_row)

        account_id = profile.account_id or (session.get("account_id") if session else None)
        email = profile.email or (session.get("identifier") if session else "")

        patient_id = f"pat_{uuid4().hex[:12]}"
        created_at = datetime.now().isoformat()

        conn.execute(
            """
            INSERT INTO patients (patient_id, name, email, phone, screening_score, account_id, doctor_id, created_at)
            VALUES (?, ?, ?, ?, ?, ?, NULL, ?)
            """,
            (patient_id, profile.name, email, profile.phone or "", profile.screening_score, account_id, created_at),
        )
        if account_id:
            conn.execute(
                "UPDATE user_accounts SET profile_id = ? WHERE account_id = ?",
                (patient_id, account_id),
            )

    return {
        "patient_id": patient_id,
        "name": profile.name,
        "email": email,
        "phone": profile.phone or "",
        "screening_score": profile.screening_score,
        "account_id": account_id,
        "created_at": created_at,
    }


@app.post("/api/patients/{patient_id}/screening")
def update_patient_screening(patient_id: str, request: ScreeningUpdateRequest):
    with get_db() as conn:
        cur = conn.execute(
            "UPDATE patients SET screening_score = ? WHERE patient_id = ?",
            (request.screening_score, patient_id),
        )
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Patient profile not found")
    return {"status": "success", "patient_id": patient_id, "screening_score": request.screening_score}


@app.post("/api/patients/{patient_id}/doctor")
def link_patient_to_doctor(patient_id: str, request: DoctorLinkRequest):
    with get_db() as conn:
        pat_row = conn.execute("SELECT * FROM patients WHERE patient_id = ?", (patient_id,)).fetchone()
        if not pat_row:
            raise HTTPException(status_code=404, detail="Patient profile not found")
        doc_row = conn.execute("SELECT * FROM doctors WHERE doctor_id = ?", (request.doctor_id,)).fetchone()
        if not doc_row:
            raise HTTPException(status_code=404, detail="Doctor profile not found")
        conn.execute(
            "UPDATE patients SET doctor_id = ? WHERE patient_id = ?",
            (request.doctor_id, patient_id),
        )
        doctor_dict = dict(doc_row)

    return {
        "status": "success",
        "patient_id": patient_id,
        "doctor": doctor_dict,
    }


@app.get("/api/patients/{patient_id}")
def get_patient_profile(patient_id: str):
    with get_db() as conn:
        pat_row = conn.execute("SELECT * FROM patients WHERE patient_id = ?", (patient_id,)).fetchone()
        if not pat_row:
            raise HTTPException(status_code=404, detail="Patient profile not found")
        patient = dict(pat_row)
        doctor_id = patient.get("doctor_id")
        if doctor_id:
            doc_row = conn.execute("SELECT * FROM doctors WHERE doctor_id = ?", (doctor_id,)).fetchone()
            patient["doctor"] = dict(doc_row) if doc_row else None
        else:
            patient["doctor"] = None
    return patient


@app.get("/api/doctors/{doctor_id}/patients")
def get_doctor_patients(doctor_id: str):
    with get_db() as conn:
        doc_row = conn.execute("SELECT * FROM doctors WHERE doctor_id = ?", (doctor_id,)).fetchone()
        if not doc_row:
            raise HTTPException(status_code=404, detail="Doctor profile not found")
        pat_rows = conn.execute(
            "SELECT * FROM patients WHERE doctor_id = ? ORDER BY created_at DESC",
            (doctor_id,),
        ).fetchall()

    patients = []
    for p in pat_rows:
        p_dict = dict(p)
        latest = fetch_telemetry_records(patient_id=p_dict["patient_id"], limit=1)
        patients.append({
            **p_dict,
            "latest": latest[-1] if latest else None,
        })
    return patients


@app.get("/api/patients/{patient_id}/history")
def get_patient_history(patient_id: str):
    with get_db() as conn:
        pat_row = conn.execute("SELECT * FROM patients WHERE patient_id = ?", (patient_id,)).fetchone()
        if not pat_row:
            raise HTTPException(status_code=404, detail="Patient profile not found")
    return fetch_telemetry_records(patient_id=patient_id, limit=200)


@app.get("/", response_class=HTMLResponse)
def serve_dashboard():
    index_file = os.path.join(BASE_DIR, "index.html")
    if os.path.exists(index_file):
        with open(index_file, "r", encoding="utf-8") as f:
            return f.read()
    return HTMLResponse("<h2>ملف index.html غير موجود</h2>", status_code=404)


@app.get("/logo.png")
def serve_logo():
    logo_file = os.path.join(BASE_DIR, "logo.png")
    if os.path.exists(logo_file):
        return FileResponse(logo_file, media_type="image/png")
    raise HTTPException(status_code=404, detail="logo.png غير موجود بجانب app.py")


@app.get("/chart.umd.min.js")
def serve_chart_js():
    chart_file = os.path.join(BASE_DIR, "chart.umd.min.js")
    if os.path.exists(chart_file):
        return FileResponse(chart_file, media_type="application/javascript")
    raise HTTPException(status_code=404, detail="chart.umd.min.js غير موجود بجانب app.py")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
