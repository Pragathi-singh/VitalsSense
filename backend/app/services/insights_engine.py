"""AI Health Insights Engine"""
from typing import Dict, List, Tuple
import numpy as np
from datetime import datetime
import os
import requests


class InsightsEngine:
    """Generate health insights from BPM data"""
    
    # Constants for insights
    NORMAL_HR_RESTING = (60, 100)
    NORMAL_HR_ACTIVE = (100, 160)
    BRADYCARDIA = 60
    TACHYCARDIA = 100
    STRESS_THRESHOLD = 110
    
    @staticmethod
    def analyze_session(bpms: List[float], confidences: List[float], duration_seconds: float) -> Dict:
        """Analyze session and generate insights"""
        if not bpms:
            return {"status": "error", "message": "No BPM data"}
        
        bpms_array = np.array(bpms)
        confidences_array = np.array(confidences)
        
        # Calculate metrics
        mean_bpm = float(np.mean(bpms_array))
        std_bpm = float(np.std(bpms_array))
        min_bpm = float(np.min(bpms_array))
        max_bpm = float(np.max(bpms_array))
        mean_confidence = float(np.mean(confidences_array))
        
        # Detect anomalies
        anomalies = InsightsEngine._detect_anomalies(bpms_array, confidences_array)
        
        # Classify heart rate
        hr_classification = InsightsEngine._classify_heart_rate(mean_bpm)
        
        # Generate insights
        insights = InsightsEngine._generate_insights(
            mean_bpm, std_bpm, min_bpm, max_bpm,
            anomalies, hr_classification, duration_seconds, mean_confidence
        )
        
        # Generate recommendations
        recommendations = InsightsEngine._generate_recommendations(
            mean_bpm, std_bpm, anomalies, hr_classification
        )

        gemini_summary = None
        try:
            from backend.app.services.gemini_service import GeminiService
            if GeminiService.is_configured():
                gemini_summary = GeminiService.generate(
                    InsightsEngine._build_gemini_prompt(
                        mean_bpm, std_bpm, min_bpm, max_bpm, anomalies, hr_classification,
                        duration_seconds, mean_confidence,
                    ),
                    context={
                        'mean_bpm': mean_bpm,
                        'std_bpm': std_bpm,
                        'classification': hr_classification,
                        'anomalies': anomalies,
                    },
                )
        except Exception:
            gemini_summary = None
        
        return {
            "status": "success",
            "metrics": {
                "mean_bpm": mean_bpm,
                "std_bpm": std_bpm,
                "min_bpm": min_bpm,
                "max_bpm": max_bpm,
                "mean_confidence": mean_confidence,
                "duration_seconds": duration_seconds
            },
            "classification": hr_classification,
            "anomalies": anomalies,
            "insights": insights,
            "recommendations": recommendations
            ,"gemini_summary": gemini_summary
        }

    @staticmethod
    def analyze_session_extended(
        bpms: List[float],
        confidences: List[float],
        duration_seconds: float,
        metrics: Dict = None,
    ) -> Dict:
        """Extended session analysis using full physiological timeline metrics."""
        base = InsightsEngine.analyze_session(bpms, confidences, duration_seconds)
        metrics = metrics or {}
        findings: List[str] = []
        warnings: List[str] = []

        bpm_std = (metrics.get('bpm') or {}).get('std')
        fft_consistency = float(metrics.get('fft_consistency', 0.0))
        session_quality = float(metrics.get('session_quality', 0.0))
        motion_mean = (metrics.get('motion_score') or {}).get('mean')
        illum_mean = (metrics.get('illumination_stability') or {}).get('mean')
        rr_mean = (metrics.get('respiratory_rate') or {}).get('mean')
        hrv_mean = (metrics.get('hrv_ms') or {}).get('mean')
        affect = metrics.get('affect') or {}

        if base.get('classification', {}).get('is_normal'):
            findings.append('Heart rate remained within a normal resting range during the session.')
        if bpm_std is not None and bpm_std < 5:
            findings.append('BPM variability was low, indicating stable cardiovascular rhythm.')
        elif bpm_std is not None and bpm_std > 12:
            warnings.append('BPM fluctuated significantly — motion or lighting may have affected readings.')
        if fft_consistency >= 0.65:
            findings.append('FFT peak frequency was consistent with displayed heart rate.')
        elif fft_consistency < 0.4 and bpms:
            warnings.append('FFT consistency was weak; verify face position and lighting.')
        if motion_mean is not None and motion_mean >= 0.7:
            findings.append('Motion artifacts were low throughout most of the session.')
        elif motion_mean is not None and motion_mean < 0.45:
            warnings.append('Elevated head motion detected — hold still for improved accuracy.')
        if illum_mean is not None and illum_mean < 0.45:
            warnings.append('Lighting stability was suboptimal; use even frontal lighting.')
        if rr_mean and 10 <= rr_mean <= 22:
            findings.append(f'Respiratory rate averaged near {rr_mean:.0f} breaths/min, within expected range.')
        if hrv_mean and hrv_mean >= 25:
            findings.append(f'HRV (SDNN proxy) averaged {hrv_mean:.0f} ms, suggesting autonomic responsiveness.')
        if affect.get('affect_valid'):
            findings.append(f'Physiological affect state: {affect.get("affect_state")}.')

        summary_parts = findings[:3] if findings else ['Session completed with limited valid physiological data.']
        session_summary = ' '.join(summary_parts)

        base['session_summary'] = session_summary
        base['findings'] = findings
        base['warnings'] = warnings
        base['recovery_indicators'] = [
            f for f in findings
            if any(k in f.lower() for k in ('stable', 'consistent', 'low', 'normal', 'hrv'))
        ]
        base['physiological_interpretation'] = session_summary
        try:
            from backend.app.services.gemini_service import GeminiService
            if GeminiService.is_configured() and metrics:
                gemini_text = GeminiService.interpret_session(metrics, rule_insights=base)
                if gemini_text:
                    base['gemini_summary'] = gemini_text
                    base['physiological_interpretation'] = gemini_text
        except Exception:
            pass
        base['extended_metrics'] = {
            'session_quality': session_quality,
            'fft_consistency': fft_consistency,
            'respiratory_rate_mean': rr_mean,
            'hrv_mean': hrv_mean,
            'motion_mean': motion_mean,
            'illumination_mean': illum_mean,
            'affect_state': affect.get('affect_state'),
        }
        return base
    
    @staticmethod
    def _detect_anomalies(bpms: np.ndarray, confidences: np.ndarray) -> Dict:
        """Detect anomalies in BPM data"""
        anomalies = {
            "detected": False,
            "count": 0,
            "types": [],
            "details": []
        }
        
        # Calculate statistics
        mean_bpm = np.mean(bpms)
        std_bpm = np.std(bpms)
        
        # Detect outliers (> 2 standard deviations)
        z_scores = np.abs((bpms - mean_bpm) / (std_bpm + 1e-6))
        outlier_indices = np.where(z_scores > 2)[0]
        
        if len(outlier_indices) > 0:
            anomalies["detected"] = True
            anomalies["count"] = len(outlier_indices)
            anomalies["types"].append("bpm_spikes")
            
            for idx in outlier_indices[:5]:  # Report first 5
                anomalies["details"].append({
                    "index": int(idx),
                    "bpm": float(bpms[idx]),
                    "severity": "high" if z_scores[idx] > 3 else "medium"
                })
        
        # Detect low confidence readings
        low_confidence_count = np.sum(confidences < 0.7)
        if low_confidence_count > len(confidences) * 0.1:
            anomalies["detected"] = True
            anomalies["types"].append("low_confidence")
        
        return anomalies
    
    @staticmethod
    def _classify_heart_rate(mean_bpm: float) -> Dict:
        """Classify heart rate based on mean BPM"""
        if mean_bpm < 60:
            return {
                "classification": "bradycardia",
                "description": "Lower than normal resting heart rate",
                "severity": "low",
                "is_normal": False
            }
        elif mean_bpm <= 100:
            return {
                "classification": "normal",
                "description": "Heart rate in normal resting range",
                "severity": "none",
                "is_normal": True
            }
        elif mean_bpm <= 120:
            return {
                "classification": "elevated",
                "description": "Heart rate slightly elevated - may indicate mild stress",
                "severity": "low",
                "is_normal": False
            }
        else:
            return {
                "classification": "tachycardia",
                "description": "Higher than normal heart rate - indicates stress or physical activity",
                "severity": "medium",
                "is_normal": False
            }
    
    @staticmethod
    def _generate_insights(
        mean_bpm: float,
        std_bpm: float,
        min_bpm: float,
        max_bpm: float,
        anomalies: Dict,
        classification: Dict,
        duration_seconds: float,
        mean_confidence: float
    ) -> List[Dict]:
        """Generate medical-style insights"""
        insights = []
        
        # Basic classification insight
        insights.append({
            "title": "Heart Rate Classification",
            "category": "cardiovascular",
            "message": classification["description"],
            "severity": classification["severity"],
            "confidence": "high"
        })
        
        # Variability insight
        if std_bpm < 5:
            insights.append({
                "title": "Heart Rate Stability",
                "category": "cardiovascular",
                "message": "Heart rate remained very stable throughout the session, indicating a relaxed state.",
                "severity": "none",
                "confidence": "high"
            })
        elif std_bpm > 20:
            insights.append({
                "title": "Heart Rate Variability",
                "category": "cardiovascular",
                "message": f"Heart rate showed significant variability (±{std_bpm:.1f} bpm). This may indicate stress or physical activity changes.",
                "severity": "medium",
                "confidence": "high"
            })
        else:
            insights.append({
                "title": "Heart Rate Variability",
                "category": "cardiovascular",
                "message": "Heart rate showed normal variability, consistent with typical monitoring session.",
                "severity": "none",
                "confidence": "high"
            })
        
        # Anomaly insight
        if anomalies["detected"]:
            insights.append({
                "title": "Anomalies Detected",
                "category": "alert",
                "message": f"Detected {anomalies['count']} anomalies in heart rate pattern. {', '.join(anomalies['types'])}.",
                "severity": "low",
                "confidence": "medium"
            })
        
        # Duration-based insight
        if duration_seconds > 3600:  # > 1 hour
            insights.append({
                "title": "Long Monitoring Session",
                "category": "session",
                "message": f"Extended monitoring period ({duration_seconds/60:.0f} minutes). Data quality is reliable for analysis.",
                "severity": "none",
                "confidence": "high"
            })
        
        # Data quality insight
        if mean_confidence > 0.9:
            insights.append({
                "title": "Excellent Signal Quality",
                "category": "technical",
                "message": "Signal quality was excellent throughout the session.",
                "severity": "none",
                "confidence": "high"
            })
        elif mean_confidence < 0.7:
            insights.append({
                "title": "Low Signal Quality",
                "category": "technical",
                "message": "Signal quality was lower than optimal. Consider recalibrating or adjusting camera position.",
                "severity": "low",
                "confidence": "medium"
            })
        
        return insights
    
    @staticmethod
    def _generate_recommendations(
        mean_bpm: float,
        std_bpm: float,
        anomalies: Dict,
        classification: Dict
    ) -> List[Dict]:
        """Generate health recommendations"""
        recommendations = []
        
        # Based on classification
        if mean_bpm < 60:
            recommendations.append({
                "title": "Consult Healthcare Provider",
                "category": "health",
                "priority": "medium",
                "action": "Consider consulting a doctor if low heart rate persists.",
                "reason": "Bradycardia detected"
            })
        elif mean_bpm > 120:
            recommendations.append({
                "title": "Stress Management",
                "category": "wellness",
                "priority": "low",
                "action": "Practice relaxation techniques such as deep breathing or meditation.",
                "reason": "Elevated heart rate detected"
            })
        
        # Based on variability
        if std_bpm > 25:
            recommendations.append({
                "title": "Relaxation Techniques",
                "category": "wellness",
                "priority": "low",
                "action": "Practice steady breathing exercises to stabilize heart rate.",
                "reason": "High heart rate variability"
            })
        
        # Based on anomalies
        if anomalies["detected"] and "bpm_spikes" in anomalies["types"]:
            recommendations.append({
                "title": "Monitor for Patterns",
                "category": "health",
                "priority": "low",
                "action": "Track when heart rate spikes occur to identify triggers.",
                "reason": "Heart rate spikes detected"
            })
        
        # General wellness
        recommendations.append({
            "title": "Regular Monitoring",
            "category": "health",
            "priority": "low",
            "action": "Continue regular heart rate monitoring for ongoing health tracking.",
            "reason": "Baseline establishment"
        })
        
        return recommendations[:3]  # Return top 3 recommendations

    @staticmethod
    def _build_gemini_prompt(mean_bpm, std_bpm, min_bpm, max_bpm, anomalies, classification, duration_seconds, mean_confidence):
        """Build prompt for Gemini summarization"""
        prompt = (
            f"You are a medical-friendly assistant. Given the following session metrics, produce a concise doctor-style summary, monitoring observations, and non-diagnostic wellness recommendations.\n\n"
            f"Mean BPM: {mean_bpm:.1f}\nStd BPM: {std_bpm:.1f}\nMin BPM: {min_bpm:.1f}\nMax BPM: {max_bpm:.1f}\n"
            f"Signal quality (mean confidence): {mean_confidence:.2f}\nSession duration (s): {duration_seconds:.0f}\n"
            f"Classification: {classification.get('classification')} - {classification.get('description')}\n"
            f"Anomalies: {anomalies}\n\n"
            "Keep the summary factual, avoid medical diagnoses, and provide actionable monitoring suggestions for a clinician or wellness coach. Limit to 3 short paragraphs."
        )
        return prompt

    @staticmethod
    def _call_gemini(prompt: str, api_key: str) -> Dict:
        """Call Gemini-like API using provided API key. Returns parsed response or None."""
        # Allow override of endpoint via environment for flexibility
        gemini_url = os.getenv('GEMINI_API_URL') or 'https://api.openai.com/v1/chat/completions'
        headers = {
            'Authorization': f'Bearer {api_key}',
            'Content-Type': 'application/json'
        }
        payload = {
            'model': os.getenv('GEMINI_MODEL', 'gemini'),
            'messages': [
                {'role': 'system', 'content': 'You are a helpful medical-style summarization assistant.'},
                {'role': 'user', 'content': prompt}
            ],
            'max_tokens': 512,
            'temperature': 0.2,
        }
        resp = requests.post(gemini_url, headers=headers, json=payload, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        # Attempt to extract assistant text (OpenAI-compatible format)
        try:
            return data['choices'][0]['message']['content']
        except Exception:
            return data
