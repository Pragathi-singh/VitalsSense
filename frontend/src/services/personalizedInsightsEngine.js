"""Personalized insights engine using user health profile"""
import numpy as np
from datetime import datetime


class PersonalizedInsightsEngine:
    """Generate personalized health insights based on user profile and real-time data"""

    def __init__(self, user_profile):
        """
        Initialize with user health profile
        
        Args:
            user_profile: dict containing age, gender, restingBPM, activityLevel, etc.
        """
        self.user_profile = user_profile or {}
        self.resting_bpm = user_profile.get('restingBPM', 60) if user_profile else 60
        self.age = user_profile.get('age', 30) if user_profile else 30
        self.activity_level = user_profile.get('activityLevel', 'Moderately Active') if user_profile else 'Moderately Active'
        self.conditions = user_profile.get('knownConditions', []) if user_profile else []

    def analyze_session(self, bpms, confidences=None, duration_seconds=None):
        """
        Analyze session with personalization
        
        Args:
            bpms: list of BPM values
            confidences: list of confidence scores (0-1)
            duration_seconds: session duration
            
        Returns:
            dict with personalized analysis
        """
        if not bpms or len(bpms) == 0:
            return {
                "status": "error",
                "message": "No data available"
            }

        bpms = np.array(bpms, dtype=float)
        confidences = np.array(confidences or [0.9] * len(bpms), dtype=float)

        # Calculate statistics
        mean_bpm = float(np.mean(bpms))
        std_bpm = float(np.std(bpms))
        min_bpm = float(np.min(bpms))
        max_bpm = float(np.max(bpms))
        median_bpm = float(np.median(bpms))
        mean_confidence = float(np.mean(confidences))

        # Classify against user baseline
        classification = self._classify_heart_rate_personal(mean_bpm)
        
        # Detect anomalies
        anomalies = self._detect_anomalies(bpms, confidences)
        
        # Generate personalized insights
        insights = self._generate_personalized_insights(
            mean_bpm, std_bpm, min_bpm, max_bpm, bpms, confidences, duration_seconds
        )
        
        # Generate recommendations
        recommendations = self._generate_recommendations(
            classification, mean_bpm, std_bpm, anomalies
        )

        return {
            "status": "success",
            "metrics": {
                "mean_bpm": mean_bpm,
                "std_bpm": std_bpm,
                "min_bpm": min_bpm,
                "max_bpm": max_bpm,
                "median_bpm": median_bpm,
                "mean_confidence": mean_confidence,
                "sample_count": len(bpms),
                "duration_seconds": duration_seconds or 0,
            },
            "classification": classification,
            "anomalies": anomalies,
            "insights": insights,
            "recommendations": recommendations,
        }

    def _classify_heart_rate_personal(self, mean_bpm):
        """Classify heart rate based on user's personal baseline"""
        baseline = self.resting_bpm
        age = self.age
        activity_level = self.activity_level

        # Age-adjusted normal ranges (Karvonen formula approximation)
        max_hr = 220 - age
        
        # Expected ranges based on activity level
        if activity_level == "Sedentary":
            expected_resting = baseline
            upper_normal = baseline + 30
        elif activity_level == "Lightly Active":
            expected_resting = baseline - 5
            upper_normal = baseline + 25
        elif activity_level == "Moderately Active":
            expected_resting = baseline - 10
            upper_normal = baseline + 20
        else:  # Very Active
            expected_resting = baseline - 15
            upper_normal = baseline + 15

        # Classification
        if mean_bpm < expected_resting - 5:
            classification = "bradycardia"
            description = f"Below your personal resting baseline ({baseline} bpm)"
            severity = "low" if mean_bpm > 40 else "high"
            is_normal = False
        elif mean_bpm <= expected_resting + 5:
            classification = "resting"
            description = f"Normal resting heart rate for you"
            severity = "none"
            is_normal = True
        elif mean_bpm <= upper_normal:
            classification = "normal_elevated"
            description = f"Slightly elevated but within expected range"
            severity = "none"
            is_normal = True
        elif mean_bpm < max_hr * 0.75:
            classification = "elevated"
            description = f"Elevated from your baseline (yours: {baseline}, current: {mean_bpm:.0f})"
            severity = "low"
            is_normal = False
        elif mean_bpm < max_hr * 0.9:
            classification = "tachycardia"
            description = f"High heart rate. Consider stress or activity level."
            severity = "medium"
            is_normal = False
        else:
            classification = "severe_tachycardia"
            description = f"Very high heart rate. This is concerning."
            severity = "high"
            is_normal = False

        return {
            "classification": classification,
            "description": description,
            "severity": severity,
            "is_normal": is_normal,
            "user_baseline": baseline,
            "current_bpm": mean_bpm,
        }

    def _detect_anomalies(self, bpms, confidences):
        """Detect statistical anomalies and signal quality issues"""
        anomalies = []

        # Z-score outliers
        z_scores = np.abs((bpms - np.mean(bpms)) / (np.std(bpms) + 1e-6))
        outlier_indices = np.where(z_scores > 2.5)[0]

        if len(outlier_indices) > 0:
            anomalies.append({
                "type": "outlier",
                "count": int(len(outlier_indices)),
                "indices": [int(i) for i in outlier_indices[:5]],  # First 5
                "severity": "low" if len(outlier_indices) < len(bpms) * 0.1 else "medium",
            })

        # Low confidence readings
        low_confidence = np.where(confidences < 0.7)[0]
        if len(low_confidence) > 0:
            anomalies.append({
                "type": "low_confidence",
                "count": int(len(low_confidence)),
                "percentage": float(len(low_confidence) / len(confidences) * 100),
                "severity": "low" if len(low_confidence) < len(confidences) * 0.2 else "medium",
            })

        # High variability
        std_bpm = np.std(bpms)
        if std_bpm > 20:
            anomalies.append({
                "type": "high_variability",
                "std_dev": float(std_bpm),
                "severity": "medium" if std_bpm < 30 else "high",
            })

        return anomalies

    def _generate_personalized_insights(self, mean_bpm, std_bpm, min_bpm, max_bpm, bpms, confidences, duration_seconds):
        """Generate personalized health insights"""
        insights = []
        baseline = self.resting_bpm
        age = self.age
        
        # Baseline comparison
        bpm_diff = mean_bpm - baseline
        if abs(bpm_diff) < 5:
            insights.append({
                "title": "Baseline Match",
                "category": "baseline",
                "message": f"Your heart rate is consistent with your personal baseline ({baseline} bpm)",
                "severity": "none",
                "confidence": 0.95,
            })
        elif bpm_diff > 0 and bpm_diff < 15:
            insights.append({
                "title": "Slightly Elevated",
                "category": "baseline",
                "message": f"Heart rate is {bpm_diff:.0f} bpm above your baseline. This may indicate activity or mild stress.",
                "severity": "low",
                "confidence": 0.9,
            })
        elif bpm_diff > 15:
            insights.append({
                "title": "Elevated from Baseline",
                "category": "baseline",
                "message": f"Heart rate is {bpm_diff:.0f} bpm above your usual resting level. Consider checking your stress and activity levels.",
                "severity": "medium",
                "confidence": 0.85,
            })

        # Stability analysis
        if std_bpm < 5:
            insights.append({
                "title": "Excellent Stability",
                "category": "stability",
                "message": "Your heart rate remained very stable throughout the session",
                "severity": "none",
                "confidence": 0.95,
            })
        elif std_bpm > 15:
            insights.append({
                "title": "Variable Heart Rate",
                "category": "stability",
                "message": "Notable variations in your heart rate. This may indicate fluctuating stress or activity levels.",
                "severity": "low",
                "confidence": 0.85,
            })

        # Age-based assessment
        max_hr = 220 - age
        if mean_bpm < max_hr * 0.5:
            insights.append({
                "title": "Low Exertion",
                "category": "exertion",
                "message": f"Your heart is at low exertion level (below 50% of max HR for your age)",
                "severity": "none",
                "confidence": 0.9,
            })

        # Data quality
        low_confidence_count = np.sum(confidences < 0.7)
        if low_confidence_count / len(confidences) < 0.1:
            insights.append({
                "title": "High Quality Reading",
                "category": "quality",
                "message": "Excellent signal quality detected. Results are highly reliable.",
                "severity": "none",
                "confidence": 0.95,
            })

        # Known conditions check
        if "High Blood Pressure" in self.conditions and mean_bpm > baseline + 20:
            insights.append({
                "title": "Monitor Hypertension",
                "category": "condition",
                "message": "Your elevated heart rate may be related to your hypertension history. Consult your doctor if this persists.",
                "severity": "medium",
                "confidence": 0.8,
            })

        return insights[:5]  # Return top 5 insights

    def _generate_recommendations(self, classification, mean_bpm, std_bpm, anomalies):
        """Generate personalized recommendations"""
        recommendations = []
        baseline = self.resting_bpm

        # Based on classification
        if classification["classification"] == "resting":
            recommendations.append({
                "title": "Maintain Your Routine",
                "category": "lifestyle",
                "priority": "low",
                "action": "Continue your current activity and stress management practices",
                "reason": "Your heart rate is healthy and stable",
            })
        elif classification["classification"] in ["elevated", "tachycardia"]:
            recommendations.append({
                "title": "Manage Stress",
                "category": "wellness",
                "priority": "high",
                "action": "Try deep breathing exercises, meditation, or relaxation techniques",
                "reason": "Elevated heart rate may indicate stress. Calming activities can help reduce it.",
            })

        # Activity level specific
        if self.activity_level == "Sedentary":
            recommendations.append({
                "title": "Increase Physical Activity",
                "category": "fitness",
                "priority": "medium",
                "action": "Start with 30 minutes of moderate activity daily",
                "reason": "Regular exercise improves cardiovascular health and lowers resting heart rate",
            })

        # Variability management
        if std_bpm > 15:
            recommendations.append({
                "title": "Track Stress Triggers",
                "category": "monitoring",
                "priority": "medium",
                "action": "Keep a journal of activities and heart rate variations",
                "reason": "Identifying patterns helps manage stress-related heart rate changes",
            })

        # Known conditions
        if "High Blood Pressure" in self.conditions:
            recommendations.append({
                "title": "Regular Monitoring",
                "category": "medical",
                "priority": "high",
                "action": "Monitor daily and maintain regular check-ups with your doctor",
                "reason": "Your medical history requires consistent cardiovascular monitoring",
            })

        return recommendations[:3]  # Return top 3 recommendations
