"""AI retention copilot.

Turns a scored, explained customer into a retention playbook: the play, the owner,
the next action and a personalised outreach email.

* ``OpenAICompatibleProvider`` calls any ``/chat/completions`` endpoint that speaks the
  OpenAI wire format (OpenAI, Azure OpenAI proxies, Ollama, vLLM, LM Studio, ...).
  It is enabled only when ``OPENAI_API_KEY`` is set.
* ``TemplateProvider`` is deterministic and needs no network or key; it is also the
  fallback whenever the LLM call fails or its output breaks a guardrail.

Guardrails on LLM output: valid JSON with the expected fields, bounded length, no
mention of churn scores or internal risk language, and no discount above the policy
cap (``CHURNGUARD_MAX_DISCOUNT_PCT``). Contact emails are never sent to the LLM.
"""

from __future__ import annotations

import json
import os
import re
from typing import Protocol

import httpx
from pydantic import BaseModel, Field

from churnguard.business import play_for
from churnguard.config import MAX_DISCOUNT_PCT
from churnguard.explain import primary_category


class Playbook(BaseModel):
    customer_id: str
    company_name: str
    segment: str
    churn_probability: float = Field(ge=0, le=1)
    mrr: float
    revenue_at_risk_monthly: float
    play: str
    owner: str
    channel: str
    next_action: str
    talking_points: list[str]
    email_subject: str
    email_body: str
    generated_by: str  # "template" or "llm:<model>"
    fallback_reason: str | None = None


class LLMProvider(Protocol):
    name: str

    def complete(self, system: str, user: str) -> str: ...


class OpenAICompatibleProvider:
    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.client = client or httpx.Client(timeout=timeout)
        self.name = f"llm:{model}"

    def complete(self, system: str, user: str) -> str:
        response = self.client.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "temperature": 0.3,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            },
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]


def provider_from_env() -> LLMProvider | None:
    """Return an LLM provider if configured, otherwise ``None`` (template mode)."""
    if os.getenv("CHURNGUARD_LLM_PROVIDER", "auto").lower() == "template":
        return None
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        return None
    return OpenAICompatibleProvider(
        api_key=key,
        model=os.getenv("CHURNGUARD_LLM_MODEL", "gpt-4o-mini"),
        base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
    )


SYSTEM_PROMPT = f"""You are a B2B SaaS retention specialist. Write a short, warm, specific outreach
email from the account team to a customer, based on the signals provided.
Rules:
- Never mention churn, risk scores, probabilities, models or internal segments.
- Never invent facts beyond the signals given. No guarantees.
- Discounts are optional; if offered, never exceed {MAX_DISCOUNT_PCT}%.
- Body under 160 words, plain text, signed "The Customer Success Team".
Return ONLY a JSON object with keys: "email_subject", "email_body", "next_action",
"talking_points" (list of 2-4 short strings)."""


class GuardrailError(ValueError):
    pass


_BANNED = re.compile(r"\bchurn|risk score|probabilit|propensity|our model|segment\b", re.IGNORECASE)


def _check_llm_output(raw: str) -> dict:
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        raise GuardrailError("no JSON object in response")
    data = json.loads(match.group(0))
    for key in ("email_subject", "email_body", "next_action", "talking_points"):
        if key not in data:
            raise GuardrailError(f"missing field {key}")
    if not isinstance(data["talking_points"], list) or not data["talking_points"]:
        raise GuardrailError("talking_points must be a non-empty list")
    body = str(data["email_body"])
    if len(body.split()) > 220 or len(str(data["email_subject"])) > 120:
        raise GuardrailError("output too long")
    text = f"{data['email_subject']} {body}"
    if _BANNED.search(text):
        raise GuardrailError("mentions internal risk language")
    for pct in re.findall(r"(\d{1,3})\s?%", text):
        if int(pct) > MAX_DISCOUNT_PCT:
            raise GuardrailError(f"discount {pct}% exceeds policy cap")
    return data


def _first_name_line(company: str) -> str:
    return f"Hi {company} team,"


class TemplateProvider:
    """Deterministic playbook text built from the primary driver category."""

    name = "template"

    EMAILS = {
        "billing": (
            "Quick fix for your {company} billing",
            "We noticed a recent payment for your account didn't go through. It's usually an expired or "
            "replaced card. You can update your payment details in Settings > Billing, and we'll retry "
            "automatically. If anything looks off, reply here and we'll sort it out together.",
        ),
        "usage": (
            "Getting more value from your workspace",
            "We'd love to make sure the product is still pulling its weight for your team. Could we book "
            "30 minutes to look at your current workflows, share what similar teams automate, and agree on "
            "one concrete goal for the next month?",
        ),
        "support": (
            "Following up on your recent support requests",
            "I'm reaching out personally about your recent support conversations. I'm sorry the experience "
            "hasn't been smooth. I've reviewed the open items with our team and would like to confirm next "
            "steps and timelines with you directly. Does a short call this week work?",
        ),
        "plan": (
            "Making sure your plan fits your team",
            "Your needs may have changed recently, and we want your plan to match how your team actually works. "
            "Let's review seats and features together so you only pay for what you use.{offer}",
        ),
        "profile": (
            "A quick recap of your last quarter with us",
            "We put together a short recap of what your team has achieved recently and what's coming on our "
            "roadmap. Would a 20-minute call be useful to make sure we're focused on what matters most to you?",
        ),
        "lifecycle": (
            "Let's get your team fully set up",
            "Welcome again! Teams that finish setup in their first weeks get value fastest. We'd like to "
            "offer a guided setup session and a short checklist tailored to your goals. Which day works?",
        ),
    }

    def render(self, customer: dict) -> dict:
        drivers = customer.get("drivers") or []
        category = primary_category(drivers) or "profile"
        subject, body = self.EMAILS.get(category, self.EMAILS["profile"])
        offer = ""
        if category == "plan" and customer.get("segment") == "Save now":
            offer = (
                f" If it helps during the transition, we can apply up to {MAX_DISCOUNT_PCT}% off for the next 3 months."
            )
        company = customer.get("company_name", "there")
        email_body = (
            f"{_first_name_line(company)}\n\n{body.format(offer=offer)}\n\nBest regards,\nThe Customer Success Team"
        )
        talking_points = [d["description"] for d in drivers[:3]] or ["Check in on goals and adoption"]
        return {
            "email_subject": subject.format(company=company),
            "email_body": email_body,
            "next_action": play_for(category)["action"],
            "talking_points": talking_points,
        }


class RetentionCopilot:
    def __init__(self, provider: LLMProvider | None = None) -> None:
        self.provider = provider
        self.template = TemplateProvider()

    @classmethod
    def from_env(cls) -> RetentionCopilot:
        return cls(provider_from_env())

    @staticmethod
    def _llm_prompt(customer: dict) -> str:
        # Only what the email needs: no contact details, no internal scores.
        signals = [d["description"] for d in customer.get("drivers", [])]
        play = play_for(primary_category(customer.get("drivers") or []))
        return json.dumps(
            {
                "company_name": customer.get("company_name"),
                "plan": customer.get("plan_name"),
                "signals": signals,
                "recommended_play": play["play"],
                "play_guidance": play["action"],
            },
            indent=2,
        )

    def playbook(self, customer: dict) -> Playbook:
        play = play_for(primary_category(customer.get("drivers") or []))
        content, generated_by, fallback_reason = None, "template", None
        if self.provider is not None:
            try:
                content = _check_llm_output(self.provider.complete(SYSTEM_PROMPT, self._llm_prompt(customer)))
                generated_by = self.provider.name
            except Exception as exc:  # network, HTTP, JSON or guardrail failures all fall back
                fallback_reason = f"{type(exc).__name__}: {exc}"[:200]
                content = None
        if content is None:
            content = self.template.render(customer)
        return Playbook(
            customer_id=customer["customer_id"],
            company_name=customer.get("company_name", ""),
            segment=customer.get("segment", "Unknown"),
            churn_probability=float(customer["churn_probability"]),
            mrr=float(customer["mrr"]),
            revenue_at_risk_monthly=float(customer.get("revenue_at_risk_monthly", 0.0)),
            play=play["play"],
            owner=play["owner"],
            channel=play["channel"],
            next_action=str(content["next_action"]),
            talking_points=[str(t) for t in content["talking_points"]][:4],
            email_subject=str(content["email_subject"]),
            email_body=str(content["email_body"]),
            generated_by=generated_by,
            fallback_reason=fallback_reason,
        )
