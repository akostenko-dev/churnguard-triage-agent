# ChurnGuard Triage Agent

A support-ticket triage agent for a fictional telecom company, NovaTel. It scores the customer's churn risk, reads the ticket, finds the relevant company policies and drafts a reply. Important or suspicious cases go to a human.

It combines a PyTorch churn model, retrieval over policy documents (RAG), a LangGraph workflow and a local Qwen3-4B model.

> Personal learning project. The company and its policies are invented; the churn data is the public IBM Telco dataset.

## How it works

```text
Ticket + customer profile
          │
          ▼
  1. predict_churn ───► ChurnMLP: risk from customer data
          │
          ▼
  2. parse_ticket ────► Qwen: category, urgency, intent to cancel, clarity
          │
          ├── high risk OR wants to cancel ──► 3a. high_risk_flow  (policies + retention.md)
          │
          └── otherwise ─────────────────────► 3b. standard_flow   (policies only)
                                                     │
                                                     ▼
  4. generate_reply ──► offer chosen by code, text by Qwen, then checked
          │
          ▼
   TriageResponse
```

The churn model only sees numbers, so a loyal customer who writes "I want to cancel" looks safe to it. Reading the ticket before choosing a branch catches that case.

### Routes

| Route | When |
|---|---|
| `clarification_needed` | The ticket does not name a specific problem or request |
| `vip_escalation` | Retention branch, customer pays $80 or more per month |
| `human_review` | The customer wants to cancel, or the draft failed a check |
| `auto_reply` | Everything else |

`human_review` with `grounded: false` means the draft itself failed a check. Do not send it without editing.

## Design decisions

* **Code picks the discount, not the LLM.** In an earlier version Qwen refused an offer to a four-year customer who qualified for one. `select_offer` now applies the retention rules, and Qwen only writes the text.
* **The LLM does not see internal data.** An early draft told a customer "your churn risk is high". The risk score and `retention.md` are no longer part of the prompt.
* **Drafts are checked in code.** Every percentage must come from the retrieved policies or the approved offer, and an approved offer must appear in the reply. Otherwise the ticket goes to `human_review`.
* **Input is validated strictly.** Unknown fields are rejected, and the fields that affect risk most are required, because silent defaults were changing predictions.
* **Parent-child retrieval.** Search runs over 400-character chunks for precision, but the LLM receives the full policy document.

## Churn model results

Test split, 1,057 customers:

| Model | ROC-AUC | PR-AUC | F1 (threshold 0.5) |
|---|---|---|---|
| Logistic regression | **0.845** | **0.659** | 0.621 |
| ChurnMLP (PyTorch) | 0.842 | 0.642 | **0.623** |

The neural network does not beat logistic regression here. For production I would choose the simpler model; the MLP is here for practice with PyTorch.

At the 0.70 threshold used for routing, the MLP has a precision of 0.62 and a recall of 0.61.

## Known limitations

* **`grounded` checks percentages, not meaning.** In manual runs Qwen misquoted a refund rule, promised an outage credit that the policy does not clearly grant, and claimed that a technical team had confirmed an outage. All of these passed the check.
* **Discounts written in words** ("fifty percent off", "a free year") are not detected.
* **The LLM has only been checked by hand** on a small number of tickets. There is no labelled evaluation set yet.
* **Churn scores are not calibrated.** The model predicts 41% churn on average, while 27% of customers actually leave. Treat the score as a ranking, not a probability.
* **Offer rules live in two places,** `retention.md` and `select_offer`, and must be changed together.
* **The API is a demo.** There is no authentication or request queue, and if Qwen fails to return valid JSON after three attempts, the request ends with a 500 error.

## Quickstart

Requires Python 3.11+ and about 8 GB of free memory for Qwen3-4B on Apple Silicon. On CPU it needs roughly twice as much. The model (about 8 GB) is downloaded on first run.

### 1. Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Prepare the data, train the model and build the index

Download the [IBM Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), create `data/raw/` if it does not exist and put the CSV there. Then run:

```bash
python -m src.ml.prepare_data
python -m src.ml.train
python -m src.rag.ingest
```

Run `src.rag.ingest` again after changing any policy file.

### 3. Run

Two demo tickets in the terminal:

```bash
python main.py
```

Or the API, with interactive docs at `http://127.0.0.1:8000/docs`:

```bash
uvicorn src.api.app:app
```

### 4. Test

```bash
pytest
```

The tests replace Qwen, the churn model and the search index with fakes, so they need no trained model or downloads and run in seconds.

## Example

`POST /triage`

```json
{
  "ticket_id": "TCK-101",
  "text": "I want to cancel my subscription and switch to a competitor.",
  "customer": {
    "customer_id": "CUST-001",
    "tenure_months": 48,
    "monthly_charges": 45.0,
    "total_charges": 2160.0,
    "contract_type": "Two year",
    "internet_service": "DSL",
    "payment_method": "Credit card (automatic)"
  }
}
```

Response from a real run (`sources` omitted, text shortened):

```json
{
  "ticket_id": "TCK-101",
  "route": "human_review",
  "parsed": {
    "category": "cancellation",
    "urgency": "high",
    "mentions_refund_or_cancel": true,
    "wants_to_cancel": true,
    "needs_clarification": false,
    "summary": "Customer wants to cancel subscription and switch to a competitor"
  },
  "churn": {
    "churn_prob": 0.1219,
    "risk_level": "low",
    "model_used": "ChurnMLP (PyTorch)"
  },
  "retention_offer": "25% discount for 6 months",
  "final_response": "We would like to offer you a 25% discount for 6 months as a gesture of goodwill. [...]",
  "grounded": true,
  "trace": ["predict_churn", "parse_ticket", "high_risk_flow", "generate_reply"]
}
```

The churn model rates this customer as low risk, but the ticket text sends them to the retention branch.

## Project structure

```text
├── configs/config.yaml       # Paths, hyperparameters, risk threshold, model names
├── data/
│   ├── knowledge_base/       # Company policies in Markdown
│   ├── raw/                  # Put the Telco CSV here
│   └── processed/            # Train/val/test splits (generated)
├── artifacts/                # Trained model, metrics and search index (generated)
├── src/
│   ├── schemas/              # Pydantic models for input, output and LLM answers
│   ├── ml/                   # Data preparation, training and inference
│   ├── rag/                  # Indexing and parent-child retrieval
│   ├── agent/                # LangGraph workflow, nodes and Qwen client
│   └── api/                  # FastAPI application
├── tests/                    # Tests with fake models
└── main.py                   # Terminal demo
```

## Tech stack

PyTorch, scikit-learn, pandas · LangGraph, Hugging Face Transformers (`Qwen/Qwen3-4B-Instruct-2507`) · ChromaDB, sentence-transformers (`paraphrase-multilingual-MiniLM-L12-v2`) · Pydantic v2, FastAPI · pytest
