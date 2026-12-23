import yaml
from langgraph.graph import END, START, StateGraph
from src.agent.llm import QwenTransformersClient
from src.agent.nodes import TriageNodes
from src.agent.state import DraftReply, TriageState
from src.ml.predict import ChurnPredictor
from src.rag.retriever import KnowledgeRetriever
from src.schemas.models import TicketRequest, TriageResponse


# LangGraph orchestrator with conditional routing by churn risk
class SupportTriageAgent:
    def __init__(self, config_path: str = "configs/config.yaml") -> None:
        with open(config_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        predictor = ChurnPredictor(config_path=config_path)
        retriever = KnowledgeRetriever(config_path=config_path)
        llm_model = self.cfg.get("llm", {}).get(
            "model_name", "Qwen/Qwen3-4B-Instruct-2507"
        )
        llm = QwenTransformersClient(model_name=llm_model)

        self.nodes = TriageNodes(predictor=predictor, retriever=retriever, llm=llm)
        self.graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(TriageState)

        builder.add_node("predict_churn", self.nodes.predict_churn)
        builder.add_node("parse_ticket", self.nodes.parse_ticket)
        builder.add_node("high_risk_flow", self.nodes.high_risk_flow)
        builder.add_node("standard_flow", self.nodes.standard_flow)
        builder.add_node("generate_reply", self.nodes.generate_reply)

        builder.add_edge(START, "predict_churn")
        builder.add_edge("predict_churn", "parse_ticket")
        builder.add_conditional_edges(
            "parse_ticket",
            self.nodes.route_by_risk,
            {
                "high_risk_flow": "high_risk_flow",
                "standard_flow": "standard_flow",
            },
        )
        builder.add_edge("high_risk_flow", "generate_reply")
        builder.add_edge("standard_flow", "generate_reply")
        builder.add_edge("generate_reply", END)

        return builder.compile()

    def run(self, request: TicketRequest) -> TriageResponse:
        final_state = self.graph.invoke({"request": request, "trace": []})
        draft: DraftReply = final_state["draft"]

        return TriageResponse(
            ticket_id=request.ticket_id,
            route=final_state["route"],
            parsed=final_state["parsed"],
            churn=final_state["churn"],
            sources=final_state["sources"],
            retention_offer=draft.retention_offer,
            final_response=draft.final_response,
            grounded=final_state["grounded"],
            trace=final_state["trace"],
        )