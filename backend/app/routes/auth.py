"""Authentication routes"""
from fastapi import APIRouter, HTTPException, status, Depends, Header
from pydantic import BaseModel
from typing import Optional
from sqlalchemy.orm import Session

from backend.app.db.database import get_db
from backend.app.services.auth_service import AuthService, decode_access_token

router = APIRouter(prefix='/api/auth', tags=['auth'])


class LoginRequest(BaseModel):
    email: str
    password: str
    remember_me: bool = False


class SignupRequest(BaseModel):
    email: str
    password: str
    name: str
    remember_me: bool = False
    age: Optional[int] = None
    gender: Optional[str] = None
    height: Optional[float] = None
    weight: Optional[float] = None
    blood_group: Optional[str] = None
    allergies: Optional[str] = None
    medical_history: Optional[str] = None
    medications: Optional[str] = None
    smoking_status: Optional[str] = None
    alcohol_consumption: Optional[str] = None
    sleep_quality: Optional[str] = None
    exercise_frequency: Optional[str] = None
    stress_level: Optional[str] = None
    emergency_contact: Optional[str] = None
    cardiac_conditions: Optional[str] = None
    respiratory_conditions: Optional[str] = None
    stress_anxiety_history: Optional[str] = None
    resting_bpm: Optional[float] = None
    activity_level: Optional[str] = None


class RefreshRequest(BaseModel):
    refresh_token: str


class LoginResponse(BaseModel):
    access_token: str
    refresh_token: Optional[str] = None
    token_type: str
    user_id: str
    email: str
    name: str
    profile: Optional[dict] = None


class HealthProfileRequest(BaseModel):
    name: Optional[str] = None
    age: Optional[int] = None
    gender: Optional[str] = None
    height: Optional[float] = None
    weight: Optional[float] = None
    blood_group: Optional[str] = None
    allergies: Optional[str] = None
    medical_history: Optional[str] = None
    medications: Optional[str] = None
    smoking_status: Optional[str] = None
    alcohol_consumption: Optional[str] = None
    sleep_quality: Optional[str] = None
    exercise_frequency: Optional[str] = None
    stress_level: Optional[str] = None
    emergency_contact: Optional[str] = None
    cardiac_conditions: Optional[str] = None
    respiratory_conditions: Optional[str] = None
    stress_anxiety_history: Optional[str] = None
    restingBPM: Optional[float] = None
    activityLevel: Optional[str] = None


def _user_id_from_header(authorization: Optional[str] = Header(None)) -> str:
    if not authorization or not authorization.startswith('Bearer '):
        return 'guest'
    payload = decode_access_token(authorization.split(' ', 1)[1])
    return payload.get('sub', 'guest') if payload else 'guest'


@router.post('/login', response_model=LoginResponse)
async def login(request: LoginRequest, db: Session = Depends(get_db)):
    result = AuthService.login(db, request.email, request.password, remember=request.remember_me)
    if not result:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail='Invalid email or password')
    result['profile'] = AuthService.get_profile(db, result['user_id'])
    return LoginResponse(**result)


@router.post('/signup', response_model=LoginResponse)
async def signup(request: SignupRequest, db: Session = Depends(get_db)):
    try:
        result = AuthService.signup(
            db, request.email, request.password, request.name, remember=request.remember_me
        )
        profile_payload = {
            'name': request.name,
            'age': request.age,
            'gender': request.gender,
            'height': request.height,
            'weight': request.weight,
            'blood_group': request.blood_group,
            'allergies': request.allergies,
            'medical_history': request.medical_history,
            'medications': request.medications,
            'smoking_status': request.smoking_status,
            'alcohol_consumption': request.alcohol_consumption,
            'sleep_quality': request.sleep_quality,
            'exercise_frequency': request.exercise_frequency,
            'stress_level': request.stress_level,
            'emergency_contact': request.emergency_contact,
            'cardiac_conditions': request.cardiac_conditions,
            'respiratory_conditions': request.respiratory_conditions,
            'stress_anxiety_history': request.stress_anxiety_history,
            'resting_bpm': request.resting_bpm,
            'activity_level': request.activity_level,
        }
        AuthService.upsert_profile(db, result['user_id'], profile_payload)
        result['profile'] = AuthService.get_profile(db, result['user_id'])
        return LoginResponse(**result)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))


@router.post('/refresh')
async def refresh_token(request: RefreshRequest, db: Session = Depends(get_db)):
    result = AuthService.refresh(db, request.refresh_token)
    if not result:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail='Invalid refresh token')
    result['profile'] = AuthService.get_profile(db, result['user_id'])
    return result


@router.post('/logout')
async def logout(request: RefreshRequest, db: Session = Depends(get_db)):
    revoked = AuthService.revoke_refresh_token(db, request.refresh_token)
    return {'success': revoked}


@router.get('/me')
async def me(db: Session = Depends(get_db), authorization: Optional[str] = Header(None)):
    user_id = _user_id_from_header(authorization)
    if user_id == 'guest':
        raise HTTPException(status_code=401, detail='Authentication required')
    bundle = AuthService.get_user_bundle(db, user_id)
    if not bundle:
        raise HTTPException(status_code=404, detail='User not found')
    return bundle


@router.post('/health-profile')
async def update_health_profile(
    request: HealthProfileRequest,
    db: Session = Depends(get_db),
    authorization: Optional[str] = Header(None),
):
    user_id = _user_id_from_header(authorization)
    if user_id == 'guest':
        raise HTTPException(status_code=401, detail='Authentication required')
    profile = AuthService.upsert_profile(db, user_id, request.dict(exclude_none=True))
    return {'success': True, 'profile': profile}


@router.get('/health-profile')
async def get_health_profile(
    db: Session = Depends(get_db),
    authorization: Optional[str] = Header(None),
):
    user_id = _user_id_from_header(authorization)
    if user_id == 'guest':
        raise HTTPException(status_code=401, detail='Authentication required')
    profile = AuthService.get_profile(db, user_id)
    if not profile:
        raise HTTPException(status_code=404, detail='Health profile not found')
    return profile
