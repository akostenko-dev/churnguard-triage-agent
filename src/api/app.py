from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from src.agent.graph import SupportTriageAgent
from src.schemas.models import TicketRequest, TriageResponse

agent: SupportTriageAgent | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global agent
    agent = SupportTriageAgent()
    yield
    agent = None


app = FastAPI(
    title="NovaTel Support Triage Agent",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "agent_loaded": str(agent is not None)}


@app.post("/triage", response_model=TriageResponse)
def triage_ticket(request: TicketRequest) -> TriageResponse:
    if agent is None:
        raise HTTPException(status_code=503, detail="Agent is not initialized")
    return agent.run(request)