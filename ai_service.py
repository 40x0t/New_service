"""
AI Service for Smart SOC Platform
Provider-Agnostic Design supporting Groq (Default) using httpx.
Includes Dynamic Prompting based on Threat Intel Risk Scores.
"""
import os
import json
import logging
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
from datetime import datetime

import httpx
from dotenv import load_dotenv

from app.utils.cache import cache_result

load_dotenv()
logger = logging.getLogger("soc.ai_service")


# ============================================================================
# 1. AI PROVIDER STRATEGY PATTERN 
# ============================================================================

class AIProvider(ABC):
    @abstractmethod
    async def generate(self, system_prompt: str, user_prompt: str) -> str:
        pass
        
    @property
    @abstractmethod
    def model_name(self) -> str:
        pass


class GroqProvider(AIProvider):
    """Groq API Implementation using native HTTPX"""
    def __init__(self):
        self.api_key = os.getenv("GROQ_API_KEY")
        self._model_name = os.getenv("GROQ_MODEL", "llama3-8b-8192")
        self.api_url = "https://api.groq.com/openai/v1/chat/completions"
        
        if not self.api_key:
            raise ValueError("GROQ_API_KEY is not set in environment variables.")
            
    @property
    def model_name(self) -> str:
        return f"groq-{self._model_name}"

    async def generate(self, system_prompt: str, user_prompt: str) -> str:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": self._model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": 0.4, # Slightly increased for better variance
            "max_tokens": 1024
        }
        
        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.post(self.api_url, headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"]


def get_ai_provider() -> Optional[AIProvider]:
    provider_name = os.getenv("AI_PROVIDER", "groq").lower()
    try:
        if provider_name == "groq":
            return GroqProvider()
        else:
            return None
    except ValueError as e:
        logger.error(f"AI Provider Initialization Error: {e}")
        return None


# ============================================================================
# 2. MAIN AI SERVICE
# ============================================================================

class AIService:
    def __init__(self):
        self.provider = get_ai_provider()
        self.available = self.provider is not None
        
        if self.available:
            logger.info(f"✅ AI Service initialized using: {self.provider.model_name}")
        else:
            logger.warning("⚠️ AI Service is in SMART FALLBACK MODE.")

    @property
    def model_name(self) -> str:
        return self.provider.model_name if self.provider else "Smart-Fallback-Local"

    def _is_valid_alert(self, alert_data: Dict[str, Any]) -> bool:
        if not alert_data or not isinstance(alert_data, dict):
            return False
        name = alert_data.get('alert_name', '').lower()
        if not name or name == 'unknown':
            return False
        return True

    def _format_alert_data(self, alert_data: Dict[str, Any]) -> str:
        lines = ["=== SECURITY ALERT DETAILS ==="]
        lines.append(f"Alert Name: {alert_data.get('alert_name', 'Unknown')}")
        lines.append(f"Wazuh Severity: {alert_data.get('severity', 'Unknown').upper()}")
        
        if alert_data.get('source_ip'):
            lines.append(f"Source IP: {alert_data.get('source_ip')}")
            
        ti = alert_data.get('threat_intel', {})
        if isinstance(ti, dict):
            lines.append(f"Threat Intel Risk Score: {ti.get('risk_score', 0)}/100")
            factors = ti.get('risk_factors', [])
            if factors:
                lines.append("Risk Factors:")
                for f in factors[:3]:
                    lines.append(f"  - {f}")
        return "\n".join(lines)

    def _get_dynamic_context(self, alert_data: Dict[str, Any]) -> tuple[str, str]:
        """
        يحدد نبرة الذكاء الاصطناعي بناءً على درجة الخطر (Risk Score)
        """
        ti = alert_data.get('threat_intel', {})
        risk_score = ti.get('risk_score', 0) if isinstance(ti, dict) else 0

        if risk_score == 0:
            urgency = "BENIGN / FALSE POSITIVE"
            instruction = "State clearly that the Threat Intelligence shows ZERO risk. Suggest that this is likely routine traffic, a misconfiguration, or a False Positive. Do NOT recommend blocking the IP."
        elif risk_score < 50:
            urgency = "MODERATE THREAT"
            instruction = "State that the Threat Intelligence shows moderate risk. Recommend monitoring the IP and checking for related anomalies, but do not recommend immediate drastic actions like full isolation."
        else:
            urgency = "CRITICAL / CONFIRMED THREAT"
            instruction = "State clearly that the Threat Intelligence CONFIRMS this is a malicious IP. Emphasize urgency. Recommend immediate containment, blocking the IP at the firewall, and isolating affected hosts."
            
        return urgency, instruction

    @cache_result(ttl_seconds=3600)
    async def summarize_alert(self, alert_data: Dict[str, Any], include_context: bool = True) -> Dict[str, Any]:
        if not self._is_valid_alert(alert_data):
            return {"status": "success", "summary": "Insufficient data.", "model": "system"}

        if not self.available:
            return {"status": "fallback", "summary": self._generate_smart_fallback_summary(alert_data), "model": self.model_name}
            
        urgency, instruction = self._get_dynamic_context(alert_data)
        
        system_prompt = (
            f"You are a Senior Cyber Threat Analyst. This event is categorized as: {urgency}. "
            f"Provide a 2-3 sentence executive summary of the alert. "
            f"{instruction} Focus on the facts. Do NOT provide mitigation steps."
        )
        user_prompt = self._format_alert_data(alert_data)
        
        try:
            summary_text = await self.provider.generate(system_prompt, user_prompt)
            return {
                "status": "success",
                "summary": summary_text.strip(),
                "model": self.model_name,
                "timestamp": datetime.utcnow().isoformat()
            }
        except Exception as e:
            logger.error(f"AI Summary Error: {e}")
            return {"status": "fallback", "summary": self._generate_smart_fallback_summary(alert_data), "model": "Smart-Fallback"}

    @cache_result(ttl_seconds=3600)
    async def generate_recommendations(self, alert_data: Dict[str, Any], num_recommendations: int = 5) -> Dict[str, Any]:
        if not self._is_valid_alert(alert_data):
            return {"status": "success", "recommendations": ["Check raw logs."], "model": "system"}

        if not self.available:
            return {"status": "fallback", "recommendations": self._generate_smart_fallback_recommendations(alert_data), "model": self.model_name}

        urgency, instruction = self._get_dynamic_context(alert_data)
        
        system_prompt = (
            f"You are a Lead Incident Responder. This event is categorized as: {urgency}. "
            f"Provide exactly {num_recommendations} specific technical steps. "
            f"{instruction} "
            "Return ONLY a numbered list starting with '1. '. Do not include introductory text."
        )
        user_prompt = self._format_alert_data(alert_data)
        
        try:
            response_text = await self.provider.generate(system_prompt, user_prompt)
            parsed_recommendations = self._parse_recommendations(response_text)
            return {
                "status": "success",
                "recommendations": parsed_recommendations,
                "model": self.model_name,
                "timestamp": datetime.utcnow().isoformat()
            }
        except Exception as e:
            logger.error(f"AI Recommendations Error: {e}")
            return {"status": "fallback", "recommendations": self._generate_smart_fallback_recommendations(alert_data), "model": "Smart-Fallback"}

    async def analyze_alert_comprehensive(self, alert_data: Dict[str, Any]) -> Dict[str, Any]:
        try:
            summary_res = await self.summarize_alert(alert_data)
            rec_res = await self.generate_recommendations(alert_data)
            return {
                "status": "success" if summary_res["status"] == "success" else "fallback",
                "summary": summary_res.get("summary", "Analysis failed."),
                "recommendations": rec_res.get("recommendations", []),
                "model": self.model_name
            }
        except Exception as e:
            return {
                "status": "fallback",
                "summary": self._generate_smart_fallback_summary(alert_data),
                "recommendations": self._generate_smart_fallback_recommendations(alert_data),
                "model": "Smart-Fallback-Local"
            }

    def _parse_recommendations(self, text: str) -> List[str]:
        recommendations = []
        for line in text.split('\n'):
            line = line.strip()
            if line and line[0].isdigit():
                cleaned_line = line.lstrip('0123456789.-*• \t')
                if cleaned_line:
                    recommendations.append(cleaned_line.strip())
        if not recommendations:
            recommendations = [line for line in text.split('\n') if line.strip()][:5]
        return recommendations

    def _generate_smart_fallback_summary(self, alert: Dict[str, Any]) -> str:
        score = alert.get('threat_intel', {}).get('risk_score', 0) if isinstance(alert.get('threat_intel'), dict) else 0
        name = alert.get('alert_name', 'Security Event')
        ip = alert.get('source_ip', 'Unknown IP')
        
        if score == 0:
            return f"The alert '{name}' from IP {ip} shows a risk score of 0. This indicates benign traffic and is highly likely a False Positive triggered by routine network activity."
        elif score < 50:
            return f"The alert '{name}' from IP {ip} has a moderate risk score ({score}/100). This warrants further monitoring but does not indicate an immediate critical compromise."
        else:
            return f"CRITICAL: The alert '{name}' from IP {ip} is confirmed malicious with a high risk score ({score}/100) across multiple threat intelligence sources. Immediate containment is required."

    def _generate_smart_fallback_recommendations(self, alert: Dict[str, Any]) -> List[str]:
        score = alert.get('threat_intel', {}).get('risk_score', 0) if isinstance(alert.get('threat_intel'), dict) else 0
        ip = alert.get('source_ip', 'Unknown')
        
        if score == 0:
            return [
                "Close this alert as a False Positive in the SIEM.",
                "Review and tune the Wazuh rule that triggered this alert to reduce future noise.",
                "Do NOT block the IP address to avoid disrupting legitimate business traffic."
            ]
        elif score < 50:
            return [
                f"Add the IP address {ip} to a monitoring watchlist.",
                "Review server logs for the past 24 hours for any anomalies related to this IP.",
                "Verify if the traffic matches any known vulnerability scanners used by the IT team."
            ]
        else:
            return [
                f"IMMEDIATELY block the source IP {ip} at the perimeter firewall.",
                "Isolate the affected internal host from the network to prevent lateral movement.",
                "Initiate an Incident Response playbook for malware/intrusion containment.",
                "Capture memory and disk forensics from the affected machine.",
                "Reset passwords for any user accounts associated with the compromised asset."
            ]

ai_service = AIService()

async def summarize_alert(alert_data: Dict[str, Any]) -> Dict[str, Any]:
    return await ai_service.summarize_alert(alert_data)

async def generate_recommendations(alert_data: Dict[str, Any], num_recommendations: int = 5) -> Dict[str, Any]:
    return await ai_service.generate_recommendations(alert_data, num_recommendations)

async def analyze_alert_comprehensive(alert_data: Dict[str, Any]) -> Dict[str, Any]:
    return await ai_service.analyze_alert_comprehensive(alert_data)