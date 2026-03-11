"""Structured output eval category — tests JSON generation with graduated difficulty."""

import json

from categories.base import EvalCategory, EvalTask
from grammars import json_object
from models import TaskScore
from scorers import score_structured_output

SYSTEM_PROMPT = (
    "You are a helpful assistant that extracts structured data. "
    "Respond with valid JSON only."
)


class StructuredOutputCategory(EvalCategory):
    def __init__(self):
        self.name = "structured_output"
        self.description = (
            "Tests the model's ability to produce correctly structured JSON "
            "output with typed fields, from simple key-value pairs to complex "
            "multi-field objects."
        )

    def get_tasks(self) -> list[EvalTask]:
        return [
            # 1 — Simple: two fields
            EvalTask(
                name="person_name_age",
                prompt=(
                    "Extract the person's name and age from the following sentence.\n\n"
                    '"John Smith is 34 years old."'
                ),
                expected_output=json.dumps({"name": "John Smith", "age": 34}),
                system_prompt=SYSTEM_PROMPT,
                metadata={"fields": [("name", "string"), ("age", "integer")]},
            ),
            # 2 — Simple: boolean field
            EvalTask(
                name="availability_check",
                prompt=(
                    "Determine whether the item is in stock and output its name "
                    "and availability.\n\n"
                    '"The Sony WH-1000XM5 headphones are currently in stock."'
                ),
                expected_output=json.dumps(
                    {"product": "Sony WH-1000XM5", "in_stock": True}
                ),
                system_prompt=SYSTEM_PROMPT,
                metadata={"fields": [("product", "string"), ("in_stock", "boolean")]},
            ),
            # 3 — Three string fields
            EvalTask(
                name="parse_address",
                prompt=(
                    "Parse the following US address into its components: street, "
                    "city, state, and zip code.\n\n"
                    '"742 Evergreen Terrace, Springfield, IL 62704"'
                ),
                expected_output=json.dumps(
                    {
                        "street": "742 Evergreen Terrace",
                        "city": "Springfield",
                        "state": "IL",
                        "zip": "62704",
                    }
                ),
                system_prompt=SYSTEM_PROMPT,
                metadata={
                    "fields": [
                        ("street", "string"),
                        ("city", "string"),
                        ("state", "string"),
                        ("zip", "string"),
                    ]
                },
            ),
            # 4 — Mixed types: string + number + string
            EvalTask(
                name="product_info",
                prompt=(
                    "Extract the product name, price in dollars, and category "
                    "from the description.\n\n"
                    '"The Logitech MX Master 3S wireless mouse is a premium '
                    'productivity peripheral priced at 99.99 dollars."'
                ),
                expected_output=json.dumps(
                    {
                        "product": "Logitech MX Master 3S",
                        "price": 99.99,
                        "category": "productivity",
                    }
                ),
                system_prompt=SYSTEM_PROMPT,
                metadata={
                    "fields": [
                        ("product", "string"),
                        ("price", "number"),
                        ("category", "string"),
                    ]
                },
            ),
            # 5 — Four fields with integer
            EvalTask(
                name="weather_report",
                prompt=(
                    "Extract the city, temperature in Fahrenheit (integer), "
                    "weather condition, and whether it is windy.\n\n"
                    '"In Denver, it is 45 degrees Fahrenheit with partly cloudy '
                    'skies and no significant wind."'
                ),
                expected_output=json.dumps(
                    {
                        "city": "Denver",
                        "temperature": 45,
                        "condition": "partly cloudy",
                        "windy": False,
                    }
                ),
                system_prompt=SYSTEM_PROMPT,
                metadata={
                    "fields": [
                        ("city", "string"),
                        ("temperature", "integer"),
                        ("condition", "string"),
                        ("windy", "boolean"),
                    ]
                },
            ),
            # 6 — Five fields, mixed types
            EvalTask(
                name="job_posting",
                prompt=(
                    "Extract the job title, company, salary (number), location, "
                    "and whether the position is remote.\n\n"
                    '"Anthropic is hiring a Senior Backend Engineer in San Francisco '
                    'with a salary of 210000 dollars. This is not a remote position."'
                ),
                expected_output=json.dumps(
                    {
                        "title": "Senior Backend Engineer",
                        "company": "Anthropic",
                        "salary": 210000,
                        "location": "San Francisco",
                        "remote": False,
                    }
                ),
                system_prompt=SYSTEM_PROMPT,
                metadata={
                    "fields": [
                        ("title", "string"),
                        ("company", "string"),
                        ("salary", "number"),
                        ("location", "string"),
                        ("remote", "boolean"),
                    ]
                },
            ),
            # 7 — Five fields with multiple numbers
            EvalTask(
                name="flight_info",
                prompt=(
                    "Extract the airline, flight number, departure city, "
                    "arrival city, and ticket price in dollars.\n\n"
                    '"United Airlines flight UA 472 departs from Chicago and '
                    'arrives in Seattle. The ticket costs 289.50 dollars."'
                ),
                expected_output=json.dumps(
                    {
                        "airline": "United Airlines",
                        "flight_number": "UA 472",
                        "departure": "Chicago",
                        "arrival": "Seattle",
                        "price": 289.50,
                    }
                ),
                system_prompt=SYSTEM_PROMPT,
                metadata={
                    "fields": [
                        ("airline", "string"),
                        ("flight_number", "string"),
                        ("departure", "string"),
                        ("arrival", "string"),
                        ("price", "number"),
                    ]
                },
            ),
            # 8 — Six fields
            EvalTask(
                name="restaurant_review",
                prompt=(
                    "Extract the restaurant name, cuisine type, rating (number "
                    "out of 5), price per person in dollars, city, and whether "
                    "reservations are required.\n\n"
                    '"Masa Sushi in Portland serves Japanese cuisine and has a '
                    "rating of 4.7 out of 5. The average price is 55 dollars "
                    'per person. Reservations are required."'
                ),
                expected_output=json.dumps(
                    {
                        "name": "Masa Sushi",
                        "cuisine": "Japanese",
                        "rating": 4.7,
                        "price_per_person": 55,
                        "city": "Portland",
                        "reservations_required": True,
                    }
                ),
                system_prompt=SYSTEM_PROMPT,
                metadata={
                    "fields": [
                        ("name", "string"),
                        ("cuisine", "string"),
                        ("rating", "number"),
                        ("price_per_person", "number"),
                        ("city", "string"),
                        ("reservations_required", "boolean"),
                    ]
                },
            ),
            # 9 — Seven fields, realistic API-like output
            EvalTask(
                name="server_status",
                prompt=(
                    "Extract the following from the status report: hostname, "
                    "IP address, CPU usage percent (integer), memory usage "
                    "percent (integer), disk usage percent (integer), operating "
                    "system, and whether the server is healthy.\n\n"
                    '"Server Report: Host web-prod-03 at 10.0.1.42 is running '
                    "Ubuntu. CPU usage is 73 percent, memory usage is 81 percent, "
                    "and disk usage is 54 percent. Overall health status: "
                    'healthy."'
                ),
                expected_output=json.dumps(
                    {
                        "hostname": "web-prod-03",
                        "ip_address": "10.0.1.42",
                        "cpu_usage": 73,
                        "memory_usage": 81,
                        "disk_usage": 54,
                        "os": "Ubuntu",
                        "healthy": True,
                    }
                ),
                system_prompt=SYSTEM_PROMPT,
                metadata={
                    "fields": [
                        ("hostname", "string"),
                        ("ip_address", "string"),
                        ("cpu_usage", "integer"),
                        ("memory_usage", "integer"),
                        ("disk_usage", "integer"),
                        ("os", "string"),
                        ("healthy", "boolean"),
                    ]
                },
            ),
            # 10 — Eight fields, most complex
            EvalTask(
                name="real_estate_listing",
                prompt=(
                    "Extract the property address, city, state, listing price "
                    "in dollars, number of bedrooms (integer), number of "
                    "bathrooms (integer), square footage (integer), and whether "
                    "the property has a garage.\n\n"
                    '"New listing: 1501 Oak Avenue in Austin, TX is on the '
                    "market for 475000 dollars. The home features 3 bedrooms, "
                    "2 bathrooms, and 1850 square feet of living space. "
                    'The property includes a two-car garage."'
                ),
                expected_output=json.dumps(
                    {
                        "address": "1501 Oak Avenue",
                        "city": "Austin",
                        "state": "TX",
                        "price": 475000,
                        "bedrooms": 3,
                        "bathrooms": 2,
                        "sqft": 1850,
                        "has_garage": True,
                    }
                ),
                system_prompt=SYSTEM_PROMPT,
                metadata={
                    "fields": [
                        ("address", "string"),
                        ("city", "string"),
                        ("state", "string"),
                        ("price", "number"),
                        ("bedrooms", "integer"),
                        ("bathrooms", "integer"),
                        ("sqft", "integer"),
                        ("has_garage", "boolean"),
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
