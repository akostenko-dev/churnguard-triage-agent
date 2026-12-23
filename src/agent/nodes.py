import re
from typing import Literal
from src.agent.llm import QwenTransformersClient
from src.agent.state import DraftReply, TriageState
from src.ml.predict import ChurnPredictor
from src.rag.retriever import KnowledgeRetriever
from src.schemas.models import CustomerProfile, ParsedTicket, RetrievedChunk


# Matches the number in a percentage: "15%", "15 %", "12.5%"
PERCENT_PATTERN = r"\d+(?:\.\d+)?(?=\s*%)"


# Pick the retention offer by the rules in retention.md, highest-priority segment first
def select_offer(customer: CustomerProfile) -> str | None:
    if customer.tenure_months >= 24:
        return "25% discount for 6 months"
    if customer.monthly_charges > 70 and customer.internet_service == "Fiber optic":
        return "15% discount for 6 months and a one-time $15 account credit"
    if customer.contract_type == "Month-to-month" and customer.tenure_months < 12:
        return "20% discount for 3 months when upgrading to a one-year contract"
    return None


# LangGraph nodes with explicit branching based on churn risk level
class TriageNodes:
    def __init__(
        self,
        predictor: ChurnPredictor,
        retriever: KnowledgeRetriever,
        llm: QwenTransformersClient,
    ) -> None:
        self.predictor = predictor
        self.retriever = retriever
        self.llm = llm

    # Node 1: ML churn probability scoring
    def predict_churn(self, state: TriageState) -> dict:
        request = state["request"]
        churn_result = self.predictor.predict(request.customer)
        return {
            "churn": churn_result,
            "trace": state.get("trace", []) + ["predict_churn"],
        }

    # Node 2: ticket classification via Qwen
    def parse_ticket(self, state: TriageState) -> dict:
        request = state["request"]
        parsed = self.llm.generate_structured(
            system_prompt=(
                "You are a telecom customer support triage classifier for NovaTel. "
                "Classify the customer ticket accurately."
            ),
            user_prompt=f"Customer ticket:\n{request.text}",
            schema_cls=ParsedTicket,
        )
        return {
            "parsed": parsed,
            "trace": state.get("trace", []) + ["parse_ticket"],
        }

    # Conditional router: directs ticket to retention flow or standard support
    def route_by_risk(self, state: TriageState) -> Literal["high_risk_flow", "standard_flow"]:
        if state["churn"].risk_level == "high" or state["parsed"].wants_to_cancel:
            return "high_risk_flow"
        return "standard_flow"

    # Retention branch (high churn risk or intent to cancel): VIPs and leaving customers go to a human
    def high_risk_flow(self, state: TriageState) -> dict:
        request = state["request"]

        raw_hits = self.retriever.search(request.text)
        sources = [RetrievedChunk(**hit) for hit in raw_hits]

        if not any(s.source == "retention.md" for s in sources):
            retention_hits = self.retriever.search(
                "retention discount offer high churn risk", top_k=1
            )
            for hit in retention_hits:
                if hit["source"] == "retention.md":
                    sources.append(RetrievedChunk(**hit))

        if state["parsed"].needs_clarification:
            route = "clarification_needed"
        elif request.customer.monthly_charges >= 80.0:
            route = "vip_escalation"
        elif state["parsed"].wants_to_cancel:
            route = "human_review"
        else:
            route = "auto_reply"

        return {
            "sources": sources,
            "route": route,
            "trace": state.get("trace", []) + ["high_risk_flow"],
        }

    # Low/medium-risk branch: retrieves policies strictly by ticket text without retention offers
    def standard_flow(self, state: TriageState) -> dict:
        request = state["request"]

        raw_hits = self.retriever.search(request.text)
        sources = [RetrievedChunk(**hit) for hit in raw_hits if hit["source"] != "retention.md"]
        route = "clarification_needed" if state["parsed"].needs_clarification else "auto_reply"

        return {
            "sources": sources,
            "route": route,
            "trace": state.get("trace", []) + ["standard_flow"],
        }

    # Final node: ticket classification and response generation via Qwen
    def generate_reply(self, state: TriageState) -> dict:
        request = state["request"]
        sources = state["sources"]

        # retention.md only unlocks an offer; its internal wording is never shown to the LLM
        policies_context = "\n\n---\n\n".join(
            f"[Document: {s.source}]\n{s.text}" for s in sources if s.source != "retention.md"
        )
        retention_allowed = any(s.source == "retention.md" for s in sources)
        offer = None

        if state["route"] == "clarification_needed":
            retention_instruction = (
                "The ticket is unclear: ask one short clarifying question, "
                "do NOT offer anything and set retention_offer to null."
            )
        else:
            offer = select_offer(request.customer) if retention_allowed else None
            retention_instruction = (
                f"You MUST include this approved offer in the reply, with its exact terms: {offer}. "
                "Introduce it with 'We would like to offer you'. "
                "Do not add other discounts or combine it with a direct card refund."
                if offer
                else "Discounts are NOT permitted: set retention_offer to null and do NOT offer any."
            )

        draft = self.llm.generate_structured(
            system_prompt=(
                "You are a senior support specialist at NovaTel. "
                "Write a helpful response strictly following the provided company policies. "
                "Never invent discounts or refund terms not explicitly stated in the documents. "
                "Never mention churn risk, customer segments, internal policies or the reason for an offer. "
                "Never state the cause of an outage or promise a credit unless the ticket and policies clearly support it. "
                f"{retention_instruction}"
            ),
            user_prompt=(
                f"Customer Profile:\n"
                f"- Tenure: {request.customer.tenure_months} months\n"
                f"- Contract: {request.customer.contract_type}\n"
                f"- MonthlyCharges: ${request.customer.monthly_charges}\n"
                f"- InternetService: {request.customer.internet_service}\n\n"
                f"Customer Ticket:\n{request.text}\n\n"
                f"Retrieved Company Policies:\n{policies_context}"
            ),
            schema_cls=DraftReply,
        )

        # Percentages must come from the policies or the approved offer
        reply_text = f"{draft.final_response} {draft.retention_offer or ''}"
        offer_percents = set(re.findall(PERCENT_PATTERN, offer or ""))
        allowed_percents = set(re.findall(PERCENT_PATTERN, policies_context)) | offer_percents
        used_percents = set(re.findall(PERCENT_PATTERN, reply_text))
        # The customer must actually see the approved offer, and get none if none was approved
        if offer:
            offer_ok = offer_percents <= set(re.findall(PERCENT_PATTERN, draft.final_response))
        else:
            offer_ok = draft.retention_offer is None
        grounded = offer_ok and used_percents <= allowed_percents

        # The offer field is set by the rules, not by the LLM
        draft = draft.model_copy(update={"retention_offer": offer})

        return {
            "route": state["route"] if grounded else "human_review",
            "draft": draft,
            "grounded": grounded,
            "trace": state.get("trace", []) + ["generate_reply"],
        }