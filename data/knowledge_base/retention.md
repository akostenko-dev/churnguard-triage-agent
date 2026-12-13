# Customer Retention Policy (High Churn Risk)

## 1. Trigger Criteria
- The retention workflow is triggered when the ML scoring model predicts a churn probability (`churn_prob`) of **0.70 or higher**, or when the customer explicitly states an intent to cancel or switch to a competitor.

## 2. Approved Retention Offers by Customer Segment
- **New Month-to-Month Customers (`Contract` = `Month-to-month`, `tenure` < 12 months):**
  - Offer a **20% discount for 3 months** upon upgrading to a `One year` contract.
  - Offer free `TechSupport` add-on activation for 2 months if the complaint involves connection quality or setup issues.
- **High-Value Customers (`MonthlyCharges` > $70 USD, `Fiber optic`):**
  - Offer a **15% loyalty discount for 6 months** without requiring a contract change.
  - Apply a one-time **$15 USD account credit** toward the next monthly invoice.
- **Long-Term Loyal Customers (`tenure` >= 24 months):**
  - Highest retention priority: authorized to offer up to a **25% discount for 6 months** plus a complimentary speed tier upgrade or 3 months of free `StreamingTV` / `StreamingMovies`.

## 3. Agent & AI Guardrails
- Discounts exceeding 25% are strictly prohibited without escalation to a Tier-2 Retention Specialist.
- A direct card refund and a 6-month promotional discount cannot be combined within the same support ticket.