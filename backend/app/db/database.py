"""Database initialization and utilities"""
import os
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv()
from sqlalchemy.orm import sessionmaker

from backend.app.models.models import Base

DATABASE_URL = os.getenv('DATABASE_URL', 'sqlite:///./rppg_system.db')

_engine_kwargs = {}
if DATABASE_URL.startswith('sqlite'):
    _engine_kwargs['connect_args'] = {'check_same_thread': False}

engine = create_engine(DATABASE_URL, **_engine_kwargs)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base.metadata.create_all(bind=engine)


def _ensure_table_columns(engine_obj, table_name: str, columns: dict):
    """Ensure table has required columns, adding missing ones (SQLite/Postgres safe)."""
    with engine_obj.begin() as conn:
        if DATABASE_URL.startswith('sqlite'):
            result = conn.execute(text(f'PRAGMA table_info({table_name})'))
            existing_columns = {row[1] for row in result}
        else:
            result = conn.execute(text(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_name = :t"
            ), {'t': table_name})
            existing_columns = {row[0] for row in result}
        for column_name, column_type in columns.items():
            if column_name not in existing_columns:
                conn.execute(text(f'ALTER TABLE {table_name} ADD COLUMN {column_name} {column_type}'))


for table_name, columns in {
    'sessions': {
        'ai_summary': 'TEXT',
        'status': 'VARCHAR(32)',
        'session_phase': 'VARCHAR(32)',
        'duration_limit_sec': 'INTEGER',
        'metrics_json': 'TEXT',
        'affect_state': 'VARCHAR(64)',
        'session_quality': 'REAL',
        'wellness_score': 'REAL',
        'report_generated': 'BOOLEAN',
    },
    'patient_profiles': {
        'allergies': 'TEXT',
        'medical_history': 'TEXT',
        'medications': 'TEXT',
        'blood_group': 'VARCHAR(8)',
        'smoking_status': 'VARCHAR(32)',
        'alcohol_consumption': 'VARCHAR(32)',
        'sleep_quality': 'VARCHAR(32)',
        'exercise_frequency': 'VARCHAR(32)',
        'stress_level': 'VARCHAR(32)',
        'emergency_contact': 'VARCHAR(128)',
        'cardiac_conditions': 'TEXT',
        'respiratory_conditions': 'TEXT',
        'stress_anxiety_history': 'TEXT',
        'resting_bpm': 'REAL',
        'activity_level': 'VARCHAR(64)',
    },
    'predictions': {
        'respiratory_rate': 'REAL',
        'hrv_ms': 'REAL',
        'stress_score': 'REAL',
        'signal_quality': 'REAL',
        'health_score': 'REAL',
        'ai_insight': 'TEXT',
    },
}.items():
    try:
        _ensure_table_columns(engine, table_name, columns)
    except Exception:
        pass


def get_db():
    """Dependency for database sessions"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def _seed_demo_user():
    """Ensure demo account exists for quick login."""
    from backend.app.models.models import UserRecord
    from backend.app.services.auth_service import _hash_password
    db = SessionLocal()
    try:
        if not db.query(UserRecord).filter(UserRecord.email == 'demo@vitalsense.com').first():
            db.add(UserRecord(
                user_id='usr_demo_123',
                email='demo@vitalsense.com',
                name='Demo User',
                password_hash=_hash_password('demo123'),
            ))
            db.commit()
    except Exception:
        db.rollback()
    finally:
        db.close()


def init_db():
    """Initialize database and apply lightweight migrations."""
    Base.metadata.create_all(bind=engine)
    _seed_demo_user()
    _ensure_table_columns(engine, 'sessions', {
        'ai_summary': 'TEXT',
        'status': 'VARCHAR(32)',
        'duration_limit_sec': 'INTEGER',
        'metrics_json': 'TEXT',
        'affect_state': 'VARCHAR(64)',
        'session_quality': 'REAL',
        'report_generated': 'BOOLEAN',
    })
    _ensure_table_columns(engine, 'predictions', {
        'respiratory_rate': 'REAL',
        'hrv_ms': 'REAL',
        'stress_score': 'REAL',
        'signal_quality': 'REAL',
        'health_score': 'REAL',
        'ai_insight': 'TEXT',
    })
    _ensure_table_columns(engine, 'patient_profiles', {
        'allergies': 'TEXT',
        'medical_history': 'TEXT',
        'medications': 'TEXT',
        'smoking_status': 'VARCHAR(32)',
        'alcohol_consumption': 'VARCHAR(32)',
        'sleep_quality': 'VARCHAR(32)',
        'exercise_frequency': 'VARCHAR(32)',
        'stress_level': 'VARCHAR(32)',
        'emergency_contact': 'VARCHAR(128)',
        'cardiac_conditions': 'TEXT',
        'respiratory_conditions': 'TEXT',
        'stress_anxiety_history': 'TEXT',
        'resting_bpm': 'REAL',
        'activity_level': 'VARCHAR(64)',
    })
