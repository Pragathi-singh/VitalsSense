"""Gemini interpretation layer — never invents vitals, only explains real metrics."""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

import requests

from src.logger import get_logger

logger = get_logger(__name__)

SYSTEM_PROMPT = (
    'You are VitalSense, a professional wellness monitoring assistant. '
    'You ONLY interpret physiological metrics provided in JSON. '
    'NEVER invent BPM, HRV, respiratory rate, or any vital signs. '
    'If data is missing, say insufficient signal. '
    'No medical diagnoses. Use clear markdown. Be concise and clinical.'
)


class GeminiService:
    @staticmethod
    def is_configured() -> bool:
        return bool(
            os.getenv('GEMINI_API_KEY')
            or os.getenv('OPENAI_API_KEY')
            or os.getenv('LLM_API_KEY')
        )

    @staticmethod
    def _resolve_provider() -> tuple[str, Optional[str]]:
        provider = os.getenv('LLM_PROVIDER', '').strip().lower()
        gemini_key = os.getenv('GEMINI_API_KEY')
        openai_key = os.getenv('OPENAI_API_KEY') or os.getenv('OPENAI_KEY')
        generic_key = os.getenv('LLM_API_KEY')

        if provider == 'gemini' and gemini_key:
            return 'gemini', gemini_key
        if provider == 'openai' and (openai_key or generic_key):
            return 'openai', openai_key or generic_key
        if provider == 'auto':
            provider = ''

        if gemini_key:
            return 'gemini', gemini_key
        if openai_key:
            return 'openai', openai_key
        if generic_key:
            return 'openai', generic_key

        return '', None

    @staticmethod
    def _build_prompt(user_prompt: str, context: Optional[Dict[str, Any]] = None) -> str:
        ctx_block = ''
        if context:
            ctx_block = (
                '\n\nREAL SESSION DATA (do not alter numbers):\n'
                f'{json.dumps(context, indent=2, default=str)[:12000]}'
            )
        return f'{SYSTEM_PROMPT}\n\n{user_prompt}{ctx_block}'

    @staticmethod
    def _parse_openai_response(data: Dict[str, Any]) -> Optional[str]:
        choices = data.get('choices') or []
        if not choices:
            return None
        first = choices[0]
        message = first.get('message', {})
        if isinstance(message, dict):
            text = message.get('content')
            if text:
                return text.strip()
        text = first.get('text')
        return text.strip() if isinstance(text, str) else None

    @staticmethod
    def _generate_with_openai(api_key: str, prompt: str, max_tokens: int) -> Optional[str]:
        url = os.getenv('OPENAI_API_URL') or 'https://api.openai.com/v1/chat/completions'
        headers = {
            'Authorization': f'Bearer {api_key}',
            'Content-Type': 'application/json',
        }
        payload = {
            'model': os.getenv('OPENAI_MODEL', 'gpt-3.5-turbo'),
            'messages': [
                {'role': 'system', 'content': SYSTEM_PROMPT},
                {'role': 'user', 'content': prompt},
            ],
            'max_tokens': max_tokens,
            'temperature': 0.25,
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=30)
        resp.raise_for_status()
        return GeminiService._parse_openai_response(resp.json())

    @staticmethod
    def _generate_with_gemini(api_key: str, prompt: str, max_tokens: int) -> Optional[str]:
        model = os.getenv('GEMINI_MODEL', 'gemini-1.5-flash')
        base_url = os.getenv('GEMINI_API_URL') or 'https://generativelanguage.googleapis.com/v1beta/models'
        url = f'{base_url}/{model}:generateContent?key={api_key}'
        payload = {
            'contents': [{'parts': [{'text': prompt}]}],
            'generationConfig': {
                'temperature': 0.25,
                'maxOutputTokens': max_tokens,
            },
        }
        resp = requests.post(url, json=payload, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        candidates = data.get('candidates') or []
        if not candidates:
            return None
        parts = candidates[0].get('content', {}).get('parts') or []
        texts = [p.get('text', '') for p in parts if p.get('text')]
        return '\n'.join(texts).strip() or None

    @staticmethod
    def generate(
        user_prompt: str,
        *,
        context: Optional[Dict[str, Any]] = None,
        max_tokens: int = 1024,
    ) -> Optional[str]:
        provider, api_key = GeminiService._resolve_provider()
        if not api_key:
            return None

        prompt = GeminiService._build_prompt(user_prompt, context=context)
        if provider == 'gemini':
            try:
                return GeminiService._generate_with_gemini(api_key, prompt, max_tokens)
            except Exception as exc:
                logger.warning('Gemini request failed: %s', exc)
                # If Gemini fails and OpenAI is available, try OpenAI as a fallback
                openai_key = os.getenv('OPENAI_API_KEY') or os.getenv('OPENAI_KEY') or os.getenv('LLM_API_KEY')
                if openai_key:
                    try:
                        return GeminiService._generate_with_openai(openai_key, prompt, max_tokens)
                    except Exception as exc2:
                        logger.warning('OpenAI fallback also failed: %s', exc2)
                return None

        try:
            return GeminiService._generate_with_openai(api_key, prompt, max_tokens)
        except Exception as exc:
            logger.warning('OpenAI request failed: %s', exc)
            # If OpenAI fails and Gemini is available, try Gemini as a fallback
            gemini_key = os.getenv('GEMINI_API_KEY')
            if gemini_key:
                try:
                    return GeminiService._generate_with_gemini(gemini_key, prompt, max_tokens)
                except Exception as exc2:
                    logger.warning('Gemini fallback also failed: %s', exc2)
            return None

    @staticmethod
    def interpret_session(
        metrics: Dict[str, Any],
        profile: Optional[Dict] = None,
        rule_insights: Optional[Dict] = None,
    ) -> Optional[str]:
        prompt = (
            'Write a professional wellness session report with sections: '
            'Session Summary, Physiological Findings, Stress & Recovery, '
            'Signal Quality Notes, Recommendations. '
            'Reference only the numeric metrics in the JSON.'
        )
        context = {
            'metrics': metrics,
            'patient_profile': profile or {},
            'rule_based_insights': rule_insights or {},
        }
        return GeminiService.generate(prompt, context=context)

    @staticmethod
    def chat_answer(
        question: str,
        *,
        metrics: Optional[Dict[str, Any]] = None,
        profile: Optional[Dict] = None,
        session_history: Optional[List[Dict]] = None,
        insights: Optional[Dict] = None,
    ) -> Optional[str]:
        prompt = f'User question: {question}\n\nAnswer using only the provided data.'
        context = {
            'current_metrics': metrics,
            'patient_profile': profile,
            'recent_sessions': (session_history or [])[:5],
            'ai_insights': insights,
        }
        return GeminiService.generate(prompt, context=context, max_tokens=800)
