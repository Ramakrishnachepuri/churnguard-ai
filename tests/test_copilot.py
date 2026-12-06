from __future__ import annotations

import json

import httpx
import pytest

from churnguard.copilot import OpenAICompatibleProvider, RetentionCopilot, provider_from_env

CUSTOMER = {
    "customer_id": "C00042",
    "company_name": "Acme Labs",
    "contact_email": "ceo@acme.example.com",
    "plan_name": "Pro",
    "mrr": 800.0,
    "churn_probability": 0.31,
    "revenue_at_risk_monthly": 248.0,
    "segment": "Save now",
    "drivers": [
        {"feature": "mrr", "category": "profile", "value": 800.0, "contribution": 0.9, "description": "MRR $800"},
        {
            "feature": "payment_failures_30d",
            "category": "billing",
            "value": 2.0,
            "contribution": 0.7,
            "description": "2 failed payment attempt(s) in the last 30 days",
        },
    ],
}


class FakeProvider:
    name = "llm:fake"

    def __init__(self, reply: str | Exception):
        self.reply = reply
        self.prompts: list[str] = []

    def complete(self, system: str, user: str) -> str:
        self.prompts.append(user)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def _llm_json(**overrides) -> str:
    data = {
        "email_subject": "Let's fix your billing",
        "email_body": "Hi Acme Labs team, a payment didn't go through. Update your card and we'll retry.",
        "next_action": "Send card update link",
        "talking_points": ["Two failed payments", "Offer help"],
    }
    data.update(overrides)
    return "Sure! " + json.dumps(data)


def test_template_fallback_without_provider():
    pb = RetentionCopilot(provider=None).playbook(CUSTOMER)
    assert pb.generated_by == "template"
    assert pb.play == "Payment recovery"  # profile driver skipped, billing is the actionable one
    assert "Acme Labs" in pb.email_body
    assert "churn" not in pb.email_body.lower()
    assert pb.talking_points[1].startswith("2 failed payment")


def test_template_is_deterministic():
    a = RetentionCopilot().playbook(CUSTOMER)
    b = RetentionCopilot().playbook(CUSTOMER)
    assert a == b


def test_llm_success_and_prompt_privacy():
    provider = FakeProvider(_llm_json())
    pb = RetentionCopilot(provider).playbook(CUSTOMER)
    assert pb.generated_by == "llm:fake" and pb.fallback_reason is None
    assert pb.email_subject == "Let's fix your billing"
    prompt = provider.prompts[0]
    assert "ceo@acme.example.com" not in prompt  # no contact details
    assert "0.31" not in prompt  # no internal scores


@pytest.mark.parametrize(
    "reply",
    [
        RuntimeError("provider down"),
        "not json at all",
        _llm_json(email_body="We can give you 50% off forever!"),
        _llm_json(email_body="Our model says your churn risk is high."),
        json.dumps({"email_subject": "x"}),
    ],
)
def test_llm_failures_fall_back_to_template(reply):
    pb = RetentionCopilot(FakeProvider(reply)).playbook(CUSTOMER)
    assert pb.generated_by == "template"
    assert pb.fallback_reason


def test_provider_from_env(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert provider_from_env() is None
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("CHURNGUARD_LLM_MODEL", "local-model")
    p = provider_from_env()
    assert isinstance(p, OpenAICompatibleProvider) and p.model == "local-model"
    monkeypatch.setenv("CHURNGUARD_LLM_PROVIDER", "template")
    assert provider_from_env() is None


def test_openai_compatible_wire_format():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": _llm_json()}}]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = OpenAICompatibleProvider("k", model="m", base_url="http://llm.local/v1/", client=client)
    pb = RetentionCopilot(provider).playbook(CUSTOMER)
    assert pb.generated_by == "llm:m"
    assert seen["url"] == "http://llm.local/v1/chat/completions"
    assert seen["auth"] == "Bearer k"
    assert seen["body"]["model"] == "m" and seen["body"]["messages"][0]["role"] == "system"
