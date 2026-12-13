# ChurnGuard Triage Agent

An AI-powered telecom customer support triage and retention agent that combines tabular churn prediction, policy-grounded Retrieval-Augmented Generation (RAG), stateful workflow orchestration, and structured LLM generation.

Instead of treating every support ticket identically, ChurnGuard scores the customer's churn risk in real time and dynamically routes high-risk accounts to retention workflows while keeping standard support responses strictly grounded in company policies.

## Architecture & Workflow

```text
Ticket + Customer Profile
          │
          ▼
  [1. predict_churn] ──► PyTorch ChurnMLP (probability & risk level)
          │
          ├── risk == "high" ──► [2a. high_risk_flow] ──► RAG + retention.md + VIP routing
          │
          └── risk != "high" ──► [2b. standard_flow]  ──► RAG (standard policies only)
                                         │
                                         ▼
                               [3. generate_reply] ──► Qwen3-4B (Pydantic JSON output)
                                         │
                                         ▼
                            Structured TriageResponse
```
## Key Features

* **Churn-Aware Routing (PyTorch + LangGraph):** Predicts churn probability from customer billing and service features (`ChurnMLP`), branching execution between retention handling (`high_risk_flow`) and standard troubleshooting (`standard_flow`).
* **Parent-Child RAG Pipeline (ChromaDB):** Indexes small overlapping child chunks for precise semantic retrieval (`all-MiniLM-L6-v2`) and returns full parent Markdown policy documents (`sla_and_bugs.md`, `refunds.md`, `retention.md`) so the LLM never loses context.
* **Strict Structured Generation (Qwen3-4B + Pydantic):** Enforces JSON Schema validation with automatic retry feedback loops (`QwenTransformersClient`) to guarantee typed ticket classification (`ParsedTicket`) and grounded replies (`DraftReply`).
* **Policy Guardrails:** Prevents hallucinated discounts by blocking `retention.md` injection and enforcing `retention_offer = null` for low- and medium-risk customers (`grounded` verification flag).
* **Production-Ready API (FastAPI):** Exposes a `/triage` REST endpoint with `lifespan` model initialization and threadpool execution for blocking ML/LLM inference.

## Tech Stack

* **Orchestration:** LangGraph
* **LLM & Structured Output:** HuggingFace `transformers` (`Qwen/Qwen3-4B-Instruct-2507`), Pydantic v2
* **Tabular ML:** PyTorch (`ChurnMLP`), scikit-learn (`ColumnTransformer`, `StandardScaler`, `OneHotEncoder`), pandas
* **RAG & Vector Store:** ChromaDB (cosine similarity), `sentence-transformers`
* **API & Tooling:** FastAPI, Uvicorn, PyYAML

## Dataset & Data Flow

* **Training Data:** Built on the [IBM Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (7,043 customer records with 19 demographic, account, and service features).
* **API Input (`TicketRequest`):** Customer support ticket text paired with a `CustomerProfile` (tenure, monthly/total charges, contract type, internet service, payment method, etc.).
* **API Output (`TriageResponse`):**
  * `route`: `"auto_reply"`, `"vip_escalation"`, or `"clarification_needed"`
  * `parsed`: Structured ticket category, urgency, refund/cancellation flag, and summary
  * `churn`: Predicted churn probability (`0.0–1.0`) and risk tier (`low`, `medium`, `high`)
  * `sources`: Deduplicated policy documents with similarity scores
  * `retention_offer` & `final_response`: Policy-compliant customer reply and grounding status
  * `trace`: Ordered list of executed LangGraph nodes

## Project Structure

```text
├── configs/
│   └── config.yaml           # Paths, ML hyperparameters, and RAG settings
├── data/
│   ├── knowledge_base/       # Markdown support and retention policies
│   ├── processed/            # Train/val/test parquet splits
│   └── raw/                  # Place raw Telco Churn CSV here
├── src/
│   ├── agent/                # LangGraph state, nodes, graph wiring, and Qwen client
│   ├── api/                  # FastAPI application and endpoints
│   ├── ml/                   # Data prep, PyTorch dataset/MLP, training, and inference
│   ├── rag/                  # ChromaDB ingestion and parent-child retriever
│   └── schemas/              # Shared Pydantic request/response contracts
└── pyproject.toml
```

## Quickstart

### 1. Install dependencies
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
2. Prepare data, train churn model, and build RAG index
Place the IBM Telco Customer Churn CSV inside data/raw/, then run:

Bash
python -m src.ml.prepare_data
python -m src.ml.train
python -m src.rag.ingest
```
### 3. Run the API server
```bash
uvicorn src.api.app:app --reload
```
Interactive Swagger documentation will be available at `http://127.0.0.1:8000/docs`.

### Example Request (`POST /triage`)
```json
{
  "ticket_id": "TCK-101",
  "text": "My fiber internet was down for 8 hours yesterday! I pay $95/month and I am thinking about canceling.",
  "customer": {
    "customer_id": "CUST-999",
    "tenure_months": 2,
    "monthly_charges": 95.0,
    "total_charges": 190.0,
    "contract_type": "Month-to-month",
    "internet_service": "Fiber optic",
    "payment_method": "Electronic check"
  }
}
