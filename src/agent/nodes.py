import re
from typing import Literal
from src.agent.llm import QwenTransformersClient
from src.agent.state import DraftReply, TriageState
from src.ml.predict import ChurnPredictor
from src.rag.retriever import KnowledgeRetriever
from src.schemas.models import ParsedTicket, RetrievedChunk


# Matches the number in a percentage: "15%", "15 %", "12.5%"
PERCENT_PATTERN = r"\d+(?:\.\d+)?(?=\s*%)"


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

    # High-risk branch: injects retention.md and assigns VIP escalation for high-value accounts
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
        churn = state["churn"]
        sources = state["sources"]

        policies_context = "\n\n---\n\n".join(
            f"[Document: {s.source}]\n{s.text}" for s in sources
        )
        retention_allowed = any(s.source == "retention.md" for s in sources)
        retention_instruction = (
            "Retention offers ARE permitted strictly according to retention.md."
            if retention_allowed
            else "Retention offers are NOT permitted: set retention_offer to null and do NOT offer retention discounts."
        )

        if state["route"] == "clarification_needed":
            retention_instruction = (
                "The ticket is unclear: ask one short clarifying question, "
                "do NOT offer anything and set retention_offer to null."
            )

        draft = self.llm.generate_structured(
            system_prompt=(
                "You are a senior support specialist at NovaTel. "
                "Write a helpful response strictly following the provided company policies. "
                "Never invent discounts or refund terms not explicitly stated in the documents. "
                f"{retention_instruction}"
            ),
            user_prompt=(
                f"Customer Profile:\n"
                f"- Tenure: {request.customer.tenure_months} months\n"
                f"- Contract: {request.customer.contract_type}\n"
                f"- MonthlyCharges: ${request.customer.monthly_charges}\n"
                f"- InternetService: {request.customer.internet_service}\n"
                f"- Predicted Churn Risk: {churn.risk_level.upper()} ({churn.churn_prob})\n\n"
                f"Customer Ticket:\n{request.text}\n\n"
                f"Retrieved Company Policies:\n{policies_context}"
            ),
            schema_cls=DraftReply,
        )

        # Every percentage in the reply must appear in the policies the LLM was given
        reply_text = f"{draft.final_response} {draft.retention_offer or ''}"
        allowed_percents = set(re.findall(PERCENT_PATTERN, policies_context))
        used_percents = set(re.findall(PERCENT_PATTERN, reply_text))
        offer_ok = retention_allowed or draft.retention_offer is None
        grounded = offer_ok and used_percents <= allowed_percents

        return {
            "route": state["route"] if grounded else "human_review",
            "draft": draft,
            "grounded": grounded,
            "trace": state.get("trace", []) + ["generate_reply"],
        }