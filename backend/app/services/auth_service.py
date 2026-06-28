"""Database-backed authentication with JWT + refresh tokens."""
from __future__ import annotations

import hashlib
import os
import secrets
import uuid
from datetime import datetime, timedelta
from typing import Dict, Optional

import jwt
from sqlalchemy.orm import Session

from backend.app.models.models import UserRecord, PatientProfileRecord, RefreshTokenRecord

SECRET_KEY = os.getenv('JWT_SECRET', 'vitalsense-secret-key-change-in-production')
ALGORITHM = 'HS256'
ACCESS_TOKEN_HOURS = int(os.getenv('ACCESS_TOKEN_HOURS', '24'))
REFRESH_TOKEN_DAYS = int(os.getenv('REFRESH_TOKEN_DAYS', '30'))


def _hash_password(password: str) -> str:
    return hashlib.sha256(password.encode('utf-8')).hexdigest()


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode('utf-8')).hexdigest()


def create_access_token(user_id: str, email: str, remember: bool = False) -> str:
    hours = ACCESS_TOKEN_HOURS * (7 if remember else 1)
    expire = datetime.utcnow() + timedelta(hours=hours)
    return jwt.encode(
        {'sub': user_id, 'email': email, 'exp': expire, 'type': 'access'},
        SECRET_KEY,
        algorithm=ALGORITHM,
    )


def decode_access_token(token: str) -> Optional[Dict]:
    try:
        return jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
    except Exception:
        return None


class AuthService:
    @staticmethod
    def login(db: Session, email: str, password: str, remember: bool = False) -> Optional[Dict]:
        user = db.query(UserRecord).filter(UserRecord.email == email).first()
        if not user or user.password_hash != _hash_password(password):
            return None
        access = create_access_token(user.user_id, user.email, remember=remember)
        refresh = AuthService._issue_refresh(db, user.user_id, remember=remember)
        return {
            'access_token': access,
            'refresh_token': refresh,
            'token_type': 'bearer',
            'user_id': user.user_id,
            'email': user.email,
            'name': user.name,
        }

    @staticmethod
    def signup(db: Session, email: str, password: str, name: str, remember: bool = False) -> Dict:
        if db.query(UserRecord).filter(UserRecord.email == email).first():
            raise ValueError('Email already registered')
        user_id = f'usr_{uuid.uuid4().hex[:12]}'
        user = UserRecord(
            user_id=user_id,
            email=email,
            name=name,
            password_hash=_hash_password(password),
        )
        db.add(user)
        db.commit()
        access = create_access_token(user_id, email, remember=remember)
        refresh = AuthService._issue_refresh(db, user_id, remember=remember)
        return {
            'access_token': access,
            'refresh_token': refresh,
            'token_type': 'bearer',
            'user_id': user_id,
            'email': email,
            'name': name,
        }

    @staticmethod
    def revoke_refresh_token(db: Session, refresh_token: str) -> bool:
        token_hash = _hash_token(refresh_token)
        rec = db.query(RefreshTokenRecord).filter(RefreshTokenRecord.token_hash == token_hash).first()
        if not rec:
            return False
        db.delete(rec)
        db.commit()
        return True

    @staticmethod
    def refresh(db: Session, refresh_token: str) -> Optional[Dict]:
        token_hash = _hash_token(refresh_token)
        rec = db.query(RefreshTokenRecord).filter(
            RefreshTokenRecord.token_hash == token_hash
        ).first()
        if not rec or rec.expires_at < datetime.utcnow():
            return None
        user = db.query(UserRecord).filter(UserRecord.user_id == rec.user_id).first()
        if not user:
            return None
        access = create_access_token(user.user_id, user.email, remember=True)
        return {
            'access_token': access,
            'token_type': 'bearer',
            'user_id': user.user_id,
            'email': user.email,
            'name': user.name,
        }

    @staticmethod
    def _issue_refresh(db: Session, user_id: str, remember: bool = False) -> str:
        raw = secrets.token_urlsafe(48)
        days = REFRESH_TOKEN_DAYS if remember else 7
        rec = RefreshTokenRecord(
            user_id=user_id,
            token_hash=_hash_token(raw),
            expires_at=datetime.utcnow() + timedelta(days=days),
        )
        db.add(rec)
        db.commit()
        return raw

    @staticmethod
    def upsert_profile(db: Session, user_id: str, data: Dict) -> Dict:
        profile = db.query(PatientProfileRecord).filter(
            PatientProfileRecord.user_id == user_id
        ).first()
        if not profile:
            profile = PatientProfileRecord(user_id=user_id, name=data.get('name', ''))
            db.add(profile)
        field_map = {
            'name': 'name', 'age': 'age', 'gender': 'gender',
            'height_cm': 'height_cm', 'height': 'height_cm',
            'weight_kg': 'weight_kg', 'weight': 'weight_kg',
            'blood_group': 'blood_group', 'bloodGroup': 'blood_group',
            'allergies': 'allergies',
            'medical_history': 'medical_history', 'medicalHistory': 'medical_history',
            'medications': 'medications',
            'smoking_status': 'smoking_status', 'smokingStatus': 'smoking_status',
            'alcohol_consumption': 'alcohol_consumption', 'alcoholConsumption': 'alcohol_consumption',
            'sleep_quality': 'sleep_quality', 'sleepQuality': 'sleep_quality',
            'exercise_frequency': 'exercise_frequency', 'exerciseFrequency': 'exercise_frequency',
            'stress_level': 'stress_level', 'stressLevel': 'stress_level',
            'emergency_contact': 'emergency_contact', 'emergencyContact': 'emergency_contact',
            'cardiac_conditions': 'cardiac_conditions', 'cardiacConditions': 'cardiac_conditions',
            'respiratory_conditions': 'respiratory_conditions', 'respiratoryConditions': 'respiratory_conditions',
            'stress_anxiety_history': 'stress_anxiety_history', 'stressAnxietyHistory': 'stress_anxiety_history',
            'resting_bpm': 'resting_bpm', 'restingBPM': 'resting_bpm',
            'activity_level': 'activity_level', 'activityLevel': 'activity_level',
        }
        for key, attr in field_map.items():
            if key in data and data[key] is not None:
                setattr(profile, attr, data[key])
        profile.updated_at = datetime.utcnow()
        db.commit()
        return AuthService.profile_to_dict(profile)

    @staticmethod
    def get_profile(db: Session, user_id: str) -> Optional[Dict]:
        profile = db.query(PatientProfileRecord).filter(
            PatientProfileRecord.user_id == user_id
        ).first()
        return AuthService.profile_to_dict(profile) if profile else None

    @staticmethod
    def get_user_bundle(db: Session, user_id: str) -> Optional[Dict]:
        user = db.query(UserRecord).filter(UserRecord.user_id == user_id).first()
        if not user:
            return None
        profile = AuthService.get_profile(db, user_id)
        return {
            'user_id': user.user_id,
            'email': user.email,
            'name': user.name,
            'profile': profile,
        }

    @staticmethod
    def profile_to_dict(profile: PatientProfileRecord) -> Dict:
        return {
            'user_id': profile.user_id,
            'name': profile.name,
            'age': profile.age,
            'gender': profile.gender,
            'height': profile.height_cm,
            'weight': profile.weight_kg,
            'blood_group': profile.blood_group,
            'allergies': profile.allergies,
            'medical_history': profile.medical_history,
            'medications': profile.medications,
            'smoking_status': profile.smoking_status,
            'alcohol_consumption': profile.alcohol_consumption,
            'sleep_quality': profile.sleep_quality,
            'exercise_frequency': profile.exercise_frequency,
            'stress_level': profile.stress_level,
            'emergency_contact': profile.emergency_contact,
            'cardiac_conditions': profile.cardiac_conditions,
            'respiratory_conditions': profile.respiratory_conditions,
            'stress_anxiety_history': profile.stress_anxiety_history,
            'restingBPM': profile.resting_bpm,
            'activityLevel': profile.activity_level,
            'onboardingComplete': bool(profile.age and profile.gender),
        }
