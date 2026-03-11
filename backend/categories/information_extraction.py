"""Information extraction eval category — tests entity and fact extraction from text."""

import json

from categories.base import EvalCategory, EvalTask
from grammars import json_object
from models import TaskScore
from scorers import score_structured_output

SYSTEM_PROMPT = (
    "You are a helpful assistant that extracts structured data from text passages. "
    "Respond with valid JSON only."
)


class InformationExtractionCategory(EvalCategory):
    def __init__(self):
        self.name = "information_extraction"
        self.description = (
            "Tests the model's ability to read a text passage and extract "
            "specific entities, facts, and relationships as structured JSON."
        )

    def get_tasks(self) -> list[EvalTask]:
        return [
            # 1 — Simple: two entities from a headline
            EvalTask(
                name="company_ceo",
                prompt=(
                    "Extract the company name and CEO from the following news "
                    "snippet.\n\n"
                    '"Jensen Huang, CEO of NVIDIA, announced record quarterly '
                    'earnings during the investor call."'
                ),
                expected_output=json.dumps(
                    {"company": "NVIDIA", "ceo": "Jensen Huang"}
                ),
                system_prompt=SYSTEM_PROMPT,
                metadata={"fields": [("company", "string"), ("ceo", "string")]},
            ),
            # 2 — Date and event
            EvalTask(
                name="event_date",
                prompt=(
                    "Extract the event name and the date it occurs from the "
                    "following sentence.\n\n"
                    '"The annual PyCon US conference will be held on May 15, '
                    '2026 in Pittsburgh."'
                ),
                expected_output=json.dumps(
                    {"event": "PyCon US", "date": "May 15, 2026"}
                ),
                system_prompt=SYSTEM_PROMPT,
                metadata={"fields": [("event", "string"), ("date", "string")]},
            ),
            # 3 — Three fields from a product review
            EvalTask(
                name="product_specs",
                prompt=(
                    "Extract the product name, brand, and battery life in hours "
                    "(integer) from the review.\n\n"
                    '"I have been using the Samsung Galaxy Buds3 Pro for a week '
                    "now. The battery life is impressive at 7 hours on a single "
                    'charge with ANC enabled."'
                ),
                expected_output=json.dumps(
                    {
                        "product": "Galaxy Buds3 Pro",
                        "brand": "Samsung",
                        "battery_hours": 7,
                    }
                ),
                system_prompt=SYSTEM_PROMPT,
                metadata={
                    "fields": [
                        ("product", "string"),
                        ("brand", "string"),
                        ("battery_hours", "integer"),
                    ]
                },
            ),
            # 4 — Financial data extraction
            EvalTask(
                name="stock_movement",
                prompt=(
                    "Extract the company name, stock ticker, closing price in "
                    "dollars, and whether the stock went up.\n\n"
                    '"Shares of Apple (AAPL) closed at 198.50 dollars on Friday, '
                    'down 2.3 percent from the previous session."'
                ),
                expected_output=json.dumps(
                    {
                        "company": "Apple",
                        "ticker": "AAPL",
                        "closing_price": 198.50,
                        "went_up": False,
                    }
                ),
                system_prompt=SYSTEM_PROMPT,
                metadata={
                    "fields": [
                        ("company", "string"),
                        ("ticker", "string"),
                        ("closing_price", "number"),
                        ("went_up", "boolean"),
                    ]
                },
            ),
            # 5 — Scientific paper metadata
            EvalTask(
                name="paper_metadata",
                prompt=(
                    "Extract the paper title, first author's last name, "
                    "publication year (integer), and journal name from the "
                    "citation.\n\n"
                    '"Vaswani, A., Shazeer, N., Parmar, N. et al. "Attention Is '
                    "All You Need.\" Published in Advances in Neural Information "
                    'Processing Systems, 2017."'
                ),
                expected_output=json.dumps(
                    {
                        "title": "Attention Is All You Need",
                        "first_author": "Vaswani",
                        "year": 2017,
                        "journal": "Advances in Neural Information Processing Systems",
                    }
                ),
                system_prompt=SYSTEM_PROMPT,
                metadata={
                    "fields": [
                        ("title", "string"),
                        ("first_author", "string"),
                        ("year", "integer"),
                        ("journal", "string"),
                    ]
                },
            ),
            # 6 — Medical record snippet
            EvalTask(
                name="patient_vitals",
                prompt=(
                    "Extract the patient name, age (integer), systolic blood "
                    "pressure (integer), diastolic blood pressure (integer), "
                    "and diagnosis from the clinical note.\n\n"
                    '"Patient Maria Gonzalez, age 52, presents with blood '
                    "pressure of 145 over 92 mmHg. Assessment: stage 1 "
                    'hypertension."'
                ),
                expected_output=json.dumps(
                    {
                        "patient": "Maria Gonzalez",
                        "age": 52,
                        "systolic_bp": 145,
                        "diastolic_bp": 92,
                        "diagnosis": "stage 1 hypertension",
                    }
                ),
                system_prompt=SYSTEM_PROMPT,
                metadata={
                    "fields": [
                        ("patient", "string"),
                        ("age", "integer"),
                        ("systolic_bp", "integer"),
                        ("diastolic_bp", "integer"),
                        ("diagnosis", "string"),
                    ]
                },
            ),
            # 7 — Legal contract clause
            EvalTask(
                name="contract_terms",
                prompt=(
                    "Extract the parties involved (party_a and party_b), the "
                    "contract value in dollars, the start date, the duration in "
                    "months (integer), and whether there is an auto-renewal "
                    "clause.\n\n"
                    '"This Service Agreement between Acme Corp (Party A) and '
                    "GlobalTech Solutions (Party B) is valued at 150000 dollars. "
                    "The agreement commences on January 1, 2026 for a duration "
                    "of 24 months. This agreement does not include an "
                    'auto-renewal clause."'
                ),
                expected_output=json.dumps(
                    {
                        "party_a": "Acme Corp",
                        "party_b": "GlobalTech Solutions",
                        "value": 150000,
                        "start_date": "January 1, 2026",
                        "duration_months": 24,
                        "auto_renewal": False,
                    }
                ),
                system_prompt=SYSTEM_PROMPT,
                metadata={
                    "fields": [
                        ("party_a", "string"),
                        ("party_b", "string"),
                        ("value", "number"),
                        ("start_date", "string"),
                        ("duration_months", "integer"),
                        ("auto_renewal", "boolean"),
                    ]
                },
            ),
            # 8 — Shipping and logistics
            EvalTask(
                name="shipment_details",
                prompt=(
                    "Extract the tracking number, carrier, origin city, "
                    "destination city, weight in kilograms, estimated delivery "
                    "date, and whether signature is required.\n\n"
                    '"Shipment TRK-884291 via FedEx from Los Angeles to Miami, '
                    "weighing 12.5 kilograms. Estimated delivery: March 18, 2026. "
                    'Signature is required upon delivery."'
                ),
                expected_output=json.dumps(
                    {
                        "tracking_number": "TRK-884291",
                        "carrier": "FedEx",
                        "origin": "Los Angeles",
                        "destination": "Miami",
                        "weight_kg": 12.5,
                        "delivery_date": "March 18, 2026",
                        "signature_required": True,
                    }
                ),
                system_prompt=SYSTEM_PROMPT,
                metadata={
                    "fields": [
                        ("tracking_number", "string"),
                        ("carrier", "string"),
                        ("origin", "string"),
                        ("destination", "string"),
                        ("weight_kg", "number"),
                        ("delivery_date", "string"),
                        ("signature_required", "boolean"),
                    ]
                },
            ),
            # 9 — Technical infrastructure report
            EvalTask(
                name="incident_report",
                prompt=(
                    "Extract the incident ID, severity level, affected service, "
                    "start time, duration in minutes (integer), root cause, "
                    "number of users affected (integer), and whether the "
                    "incident is resolved.\n\n"
                    '"Incident INC-20260309-047: A severity 2 outage of the '
                    "payment-gateway service began at 14:32 UTC and lasted "
                    "47 minutes. Root cause was a misconfigured load balancer "
                    "rule. Approximately 8500 users were affected. Status: "
                    'resolved."'
                ),
                expected_output=json.dumps(
                    {
                        "incident_id": "INC-20260309-047",
                        "severity": 2,
                        "service": "payment-gateway",
                        "start_time": "14:32 UTC",
                        "duration_minutes": 47,
                        "root_cause": "misconfigured load balancer rule",
                        "users_affected": 8500,
                        "resolved": True,
                    }
                ),
                system_prompt=SYSTEM_PROMPT,
                metadata={
                    "fields": [
                        ("incident_id", "string"),
                        ("severity", "integer"),
                        ("service", "string"),
                        ("start_time", "string"),
                        ("duration_minutes", "integer"),
                        ("root_cause", "string"),
                        ("users_affected", "integer"),
                        ("resolved", "boolean"),
                    ]
                },
            ),
            # 10 — Dense paragraph, many fields
            EvalTask(
                name="research_grant",
                prompt=(
                    "Extract the following from the grant announcement: "
                    "principal investigator name, institution, grant amount in "
                    "dollars, funding agency, project title, duration in years "
                    "(integer), number of co-investigators (integer), field of "
                    "study, and whether the grant is renewable.\n\n"
                    '"The National Science Foundation has awarded a 2400000 '
                    "dollar grant to Dr. Elena Ramirez at MIT for the project "
                    '"Scalable Quantum Error Correction for Fault-Tolerant '
                    "Computing.\" The grant spans 4 years and involves 3 "
                    "co-investigators in the field of quantum computing. "
                    'This grant is renewable upon review."'
                ),
                expected_output=json.dumps(
                    {
                        "pi_name": "Dr. Elena Ramirez",
                        "institution": "MIT",
                        "amount": 2400000,
                        "agency": "National Science Foundation",
                        "project_title": "Scalable Quantum Error Correction for Fault-Tolerant Computing",
                        "duration_years": 4,
                        "co_investigators": 3,
                        "field": "quantum computing",
                        "renewable": True,
                    }
                ),
                system_prompt=SYSTEM_PROMPT,
                metadata={
                    "fields": [
                        ("pi_name", "string"),
                        ("institution", "string"),
                        ("amount", "number"),
                        ("agency", "string"),
                        ("project_title", "string"),
                        ("duration_years", "integer"),
                        ("co_investigators", "integer"),
                        ("field", "string"),
                        ("renewable", "boolean"),
                    ]
                },
            ),
        ]

    def gbnf_grammar(self, task: EvalTask) -> str:
        fields = task.metadata["fields"]
        return json_object(*fields)

    def score(self, task: EvalTask, response: str) -> TaskScore:
        expected = json.loads(task.expected_output)
        return score_structured_output(response, expected)
