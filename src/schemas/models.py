from enum import Enum
from typing import Any, Literal
from pydantic import BaseModel, Field


class TicketCategory(str, Enum):
    BILLING = "billing"
    CANCELLATION = "cancellation"
    TECHNICAL_BUG = "technical_bug"
    ACCOUNT_ACCESS = "account_access"
    GENERAL = "general"


class UrgencyLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class CustomerProfile(BaseModel):
    customer_id: str
    tenure_months: int = Field(ge=0)
    monthly_charges: float = Field(ge=0.0)
    total_charges: float = Field(ge=0.0)
    contract_type: Literal["Month-to-month", "One year", "Two year"]
    past_tickets_30d: int = Field(default=0, ge=0)

    # Remaining IBM Telco Churn features with sensible inference defaults
    gender: Literal["Male", "Female"] = "Male"
    senior_citizen: Literal[0, 1] = 0
    partner: Literal["Yes", "No"] = "No"
    dependents: Literal["Yes", "No"] = "No"
    phone_service: Literal["Yes", "No"] = "Yes"
    multiple_lines: Literal["Yes", "No", "No phone service"] = "No"
    internet_service: Literal["DSL", "Fiber optic", "No"] = "Fiber optic"
    online_security: Literal["Yes", "No", "No internet service"] = "No"
    online_backup: Literal["Yes", "No", "No internet service"] = "No"
    device_protection: Literal["Yes", "No", "No internet service"] = "No"
    tech_support: Literal["Yes", "No", "No internet service"] = "No"
    streaming_tv: Literal["Yes", "No", "No internet service"] = "No"
    streaming_movies: Literal["Yes", "No", "No internet service"] = "No"
    paperless_billing: Literal["Yes", "No"] = "Yes"
    payment_method: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ] = "Electronic check"

    # Return a dictionary matching the exact column names expected by preprocessor.joblib
    def to_model_dict(self) -> dict[str, Any]:
        return {
            "gender": self.gender,
            "SeniorCitizen": self.senior_citizen,
            "Partner": self.partner,
            "Dependents": self.dependents,
            "tenure": self.tenure_months,
            "PhoneService": self.phone_service,
            "MultipleLines": self.multiple_lines,
            "InternetService": self.internet_service,
            "OnlineSecurity": self.online_security,
            "OnlineBackup": self.online_backup,
            "DeviceProtection": self.device_protection,
            "TechSupport": self.tech_support,
            "StreamingTV": self.streaming_tv,
            "StreamingMovies": self.streaming_movies,
            "Contract": self.contract_type,
            "PaperlessBilling": self.paperless_billing,
            "PaymentMethod": self.payment_method,
            "MonthlyCharges": self.monthly_charges,
            "TotalCharges": self.total_charges,
        }


class TicketRequest(BaseModel):
    ticket_id: str
    text: str = Field(min_length=5)
    customer: CustomerProfile


class ParsedTicket(BaseModel):
    category: TicketCategory
    urgency: UrgencyLevel
    mentions_refund_or_cancel: bool
    summary: str


class ChurnScoreResult(BaseModel):
    churn_prob: float = Field(ge=0.0, le=1.0)
    risk_level: Literal["low", "medium", "high"]
    model_used: str


class RetrievedChunk(BaseModel):
    source: str
    text: str
    similarity: float
    matched_chunks: list[str] = Field(default_factory=list)


class TriageResponse(BaseModel):
    ticket_id: str
    route: Literal["auto_reply", "vip_escalation", "clarification_needed"]
    parsed: ParsedTicket
    churn: ChurnScoreResult
    sources: list[RetrievedChunk]
    retention_offer: str | None = None
    final_response: str
    grounded: bool
    trace: list[str]
