import pytest
from pydantic import ValidationError
from src.schemas.models import CustomerProfile

BASE = {
    "customer_id": "CUST-1",
    "tenure_months": 12,
    "monthly_charges": 50.0,
    "total_charges": 600.0,
    "contract_type": "Month-to-month",
    "internet_service": "DSL",
    "payment_method": "Mailed check",
}


# Without internet, add-ons must use the category the churn model saw in training
def test_no_internet_aligns_addons():
    customer = CustomerProfile(**{**BASE, "internet_service": "No"})

    assert customer.online_security == "No internet service"
    assert customer.streaming_tv == "No internet service"


# A typo in a field name must fail instead of silently falling back to a default
def test_unknown_field_is_rejected():
    with pytest.raises(ValidationError, match="internet_servise"):
        CustomerProfile(**BASE, internet_servise="DSL")


@pytest.mark.parametrize("field", ["internet_service", "payment_method"])
def test_risk_driving_fields_are_required(field):
    data = {key: value for key, value in BASE.items() if key != field}

    with pytest.raises(ValidationError, match=field):
        CustomerProfile(**data)
