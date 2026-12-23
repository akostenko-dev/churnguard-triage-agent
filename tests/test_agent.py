import pytest
from src.agent import graph
from src.agent.nodes import select_offer
from src.agent.state import DraftReply
from src.schemas.models import (
    ChurnScoreResult,
    CustomerProfile,
    ParsedTicket,
    TicketRequest,
)

OFFER_25 = "We would like to offer you a 25% discount for 6 months."


# Always returns the churn risk chosen by the test
class FakePredictor:
    def __init__(self, risk):
        self.risk = risk

    def predict(self, customer):
        return ChurnScoreResult(churn_prob=0.5, risk_level=self.risk, model_used="fake")


# Always finds all three policies, including retention.md
class FakeRetriever:
    def search(self, query, top_k=None):
        return [
            {"source": "refunds.md", "text": "Outage credit is 10%.", "similarity": 0.9},
            {"source": "retention.md", "text": "INTERNAL retention rules", "similarity": 0.8},
            {"source": "sla_and_bugs.md", "text": "Support SLA", "similarity": 0.7},
        ]


# Returns prepared answers instead of running Qwen and remembers the last prompt
class FakeLLM:
    def __init__(self, reply, offer, wants_to_cancel, needs_clarification):
        self.draft = DraftReply(final_response=reply, retention_offer=offer)
        self.parsed = ParsedTicket(
            category="general",
            urgency="low",
            mentions_refund_or_cancel=wants_to_cancel,
            wants_to_cancel=wants_to_cancel,
            needs_clarification=needs_clarification,
            summary="test",
        )
        self.last_prompt = ""

    def generate_structured(self, system_prompt, user_prompt, schema_cls):
        self.last_prompt = system_prompt + user_prompt
        return self.parsed if schema_cls is ParsedTicket else self.draft


def make_customer(tenure=48, charges=45.0, contract="Two year", internet="DSL"):
    return CustomerProfile(
        customer_id="CUST-1",
        tenure_months=tenure,
        monthly_charges=charges,
        total_charges=tenure * charges,
        contract_type=contract,
        internet_service=internet,
        payment_method="Mailed check",
    )


# Runs the real graph with fake models and returns the response with the last prompt
@pytest.fixture
def run_agent(monkeypatch):
    def run(
        reply="Hello!",
        offer=None,
        risk="low",
        wants_to_cancel=False,
        needs_clarification=False,
        charges=45.0,
    ):
        llm = FakeLLM(reply, offer, wants_to_cancel, needs_clarification)
        monkeypatch.setattr(graph, "ChurnPredictor", lambda config_path: FakePredictor(risk))
        monkeypatch.setattr(graph, "KnowledgeRetriever", lambda config_path: FakeRetriever())
        monkeypatch.setattr(graph, "QwenTransformersClient", lambda model_name: llm)

        request = TicketRequest(
            ticket_id="T-1", text="Test ticket", customer=make_customer(charges=charges)
        )
        return graph.SupportTriageAgent().run(request), llm.last_prompt

    return run


def sources_of(result):
    return [source.source for source in result.sources]


def test_standard_flow_hides_retention_policy(run_agent):
    result, _ = run_agent()

    assert result.route == "auto_reply"
    assert "standard_flow" in result.trace
    assert "retention.md" not in sources_of(result)


# A loyal customer with low churn risk still gets an offer when asking to leave
def test_cancel_intent_triggers_retention(run_agent):
    result, _ = run_agent(reply=OFFER_25, wants_to_cancel=True)

    assert "high_risk_flow" in result.trace
    assert result.retention_offer == "25% discount for 6 months"
    assert result.route == "human_review"
    assert result.grounded is True


def test_high_paying_customer_goes_to_vip(run_agent):
    result, _ = run_agent(reply=OFFER_25, risk="high", charges=80.0)

    assert result.route == "vip_escalation"


def test_vague_ticket_gets_no_offer(run_agent):
    result, _ = run_agent(risk="high", needs_clarification=True)

    assert result.route == "clarification_needed"
    assert result.retention_offer is None


# Internal data must not reach the LLM, otherwise it can repeat it to the customer
def test_prompt_has_no_internal_data(run_agent):
    _, prompt = run_agent(reply=OFFER_25, risk="high")

    assert "INTERNAL retention rules" not in prompt
    assert "Predicted Churn Risk" not in prompt


def test_percentage_from_policy_is_allowed(run_agent):
    result, _ = run_agent(reply="You get a 10% credit.")

    assert result.grounded is True
    assert result.route == "auto_reply"


@pytest.mark.parametrize(
    "case",
    [
        {"reply": "Enjoy a 50% discount!"},  # invented percentage
        {"reply": "Hello!", "offer": "free month"},  # offer without permission
        {"reply": "No offers apply.", "risk": "high"},  # approved offer is missing
        {"reply": "Take 10% off.", "risk": "high"},  # wrong offer
    ],
)
def test_bad_reply_goes_to_human(run_agent, case):
    result, _ = run_agent(**case)

    assert result.grounded is False
    assert result.route == "human_review"


@pytest.mark.parametrize(
    ("tenure", "charges", "contract", "internet", "expected"),
    [
        (24, 95.0, "Month-to-month", "Fiber optic", "25%"),  # loyalty beats everything
        (23, 95.0, "Month-to-month", "Fiber optic", "15%"),
        (2, 70.0, "Month-to-month", "Fiber optic", "20%"),  # $70 is not above $70
        (12, 45.0, "Month-to-month", "DSL", None),  # no longer a new customer
    ],
)
def test_select_offer(tenure, charges, contract, internet, expected):
    offer = select_offer(make_customer(tenure, charges, contract, internet))

    if expected is None:
        assert offer is None
    else:
        assert offer.startswith(expected)
