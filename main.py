from src.agent.graph import SupportTriageAgent
from src.schemas.models import CustomerProfile, TicketRequest, TriageResponse


# Print a concise summary report of the ticket's execution through the graph
def print_summary(result: TriageResponse) -> None:
    docs = ", ".join(s.source for s in result.sources)
    path = " -> ".join(result.trace)

    print("\n" + "=" * 70)
    print(f"TICKET:    {result.ticket_id} | Route: {result.route.upper()}")
    print(f"PARSED:    [{result.parsed.category}] urgency={result.parsed.urgency} | {result.parsed.summary}")
    print(f"ML SCORE:  {result.churn.churn_prob:.2%} ({result.churn.risk_level.upper()}) [{result.churn.model_used}]")
    print(f"DOCUMENTS: {docs}")
    print(f"PATH:      {path}")
    print(f"OFFER:     {result.retention_offer or 'None (standard policy)'}")
    print("-" * 70)
    print(f"CUSTOMER RESPONSE:\n{result.final_response}")
    print("=" * 70)


def main() -> None:
    agent = SupportTriageAgent()

    # Case 1: High churn risk (routes to high_risk_flow -> vip_escalation + retention.md)
    risky_ticket = TicketRequest(
        ticket_id="TCK-101",
        text=(
            "My fiber internet was completely down for 8 hours yesterday! "
            "I pay $95/month and I am seriously thinking about canceling my subscription."
        ),
        customer=CustomerProfile(
            customer_id="CUST-999",
            tenure_months=2,
            monthly_charges=95.0,
            total_charges=190.0,
            contract_type="Month-to-month",
            internet_service="Fiber optic",
            payment_method="Electronic check",
        ),
    )

    # Case 2: Loyal customer with a technical issue (routes to standard_flow -> auto_reply)
    loyal_ticket = TicketRequest(
        ticket_id="TCK-102",
        text="Hi, my DSL connection drops every hour since this morning. Can someone check the line?",
        customer=CustomerProfile(
            customer_id="CUST-001",
            tenure_months=48,
            monthly_charges=45.0,
            total_charges=2160.0,
            contract_type="Two year",
            internet_service="DSL",
            payment_method="Credit card (automatic)",
        ),
    )

    for ticket in (risky_ticket, loyal_ticket):
        result = agent.run(ticket)
        print_summary(result)


if __name__ == "__main__":
    main()