from categories.base import EvalCategory, EvalTask
from grammars import json_answer_number, json_answer_string
from models import TaskScore
from scorers import score_numeric_match, score_json_answer_string


class TableQueryCategory(EvalCategory):
    def __init__(self):
        self.name = "table_query"
        self.description = (
            "Tests the model's ability to read markdown tables and answer "
            "questions requiring counting, summing, filtering, and comparison."
        )

    def get_tasks(self) -> list[EvalTask]:
        system = (
            "You are a data analyst. Read the table carefully and answer "
            "the question. Respond with JSON in the exact format requested."
        )
        return [
            # 1 — sum a column
            EvalTask(
                name="total_sales",
                prompt=(
                    "Given this table:\n\n"
                    "| Product | Units Sold | Price |\n"
                    "|---------|-----------|-------|\n"
                    "| Apples  | 150       | 1.20  |\n"
                    "| Bananas | 200       | 0.80  |\n"
                    "| Cherries| 80        | 3.00  |\n"
                    "\nWhat is the total number of units sold across all products?\n"
                    'Answer with {"answer": <number>}'
                ),
                expected_output='{"answer": 430}',
                system_prompt=system,
                metadata={"answer_type": "number", "expected": 430},
            ),
            # 2 — find max (string answer)
            EvalTask(
                name="highest_revenue_product",
                prompt=(
                    "Given this table:\n\n"
                    "| Product | Revenue |\n"
                    "|---------|--------|\n"
                    "| Widget A | 12000 |\n"
                    "| Widget B | 34000 |\n"
                    "| Widget C | 25000 |\n"
                    "| Widget D | 8000  |\n"
                    "\nWhich product had the highest revenue?\n"
                    'Answer with {"answer": "<product name>"}'
                ),
                expected_output='{"answer": "Widget B"}',
                system_prompt=system,
                metadata={"answer_type": "string", "expected": "Widget B"},
            ),
            # 3 — count rows with filter
            EvalTask(
                name="count_engineering",
                prompt=(
                    "Given this table:\n\n"
                    "| Name    | Department  | Salary |\n"
                    "|---------|------------|--------|\n"
                    "| Alice   | Engineering | 95000  |\n"
                    "| Bob     | Marketing   | 72000  |\n"
                    "| Carol   | Engineering | 102000 |\n"
                    "| Dave    | Sales       | 68000  |\n"
                    "| Eve     | Engineering | 98000  |\n"
                    "\nHow many employees are in the Engineering department?\n"
                    'Answer with {"answer": <number>}'
                ),
                expected_output='{"answer": 3}',
                system_prompt=system,
                metadata={"answer_type": "number", "expected": 3},
            ),
            # 4 — compute average
            EvalTask(
                name="average_score",
                prompt=(
                    "Given this table:\n\n"
                    "| Student | Math | Science |\n"
                    "|---------|------|---------|\n"
                    "| Amy     | 88   | 92      |\n"
                    "| Ben     | 76   | 84      |\n"
                    "| Cara    | 95   | 90      |\n"
                    "| Dan     | 81   | 74      |\n"
                    "\nWhat is the average Math score across all students?\n"
                    'Answer with {"answer": <number>}'
                ),
                expected_output='{"answer": 85}',
                system_prompt=system,
                metadata={"answer_type": "number", "expected": 85},
            ),
            # 5 — find minimum (string answer)
            EvalTask(
                name="cheapest_item",
                prompt=(
                    "Given this table:\n\n"
                    "| Item       | Category | Price |\n"
                    "|------------|----------|-------|\n"
                    "| Notebook   | Office   | 4.50  |\n"
                    "| Pen        | Office   | 1.25  |\n"
                    "| Backpack   | Bags     | 35.00 |\n"
                    "| Eraser     | Office   | 0.75  |\n"
                    "| Lunchbox   | Kitchen  | 12.00 |\n"
                    "\nWhat is the cheapest item?\n"
                    'Answer with {"answer": "<item name>"}'
                ),
                expected_output='{"answer": "Eraser"}',
                system_prompt=system,
                metadata={"answer_type": "string", "expected": "Eraser"},
            ),
            # 6 — difference between two values
            EvalTask(
                name="population_difference",
                prompt=(
                    "Given this table:\n\n"
                    "| City       | Population |\n"
                    "|------------|------------|\n"
                    "| Springfield | 320000    |\n"
                    "| Shelbyville | 185000   |\n"
                    "| Capital City| 540000   |\n"
                    "| Ogdenville  | 97000    |\n"
                    "\nWhat is the difference in population between Capital City and Ogdenville?\n"
                    'Answer with {"answer": <number>}'
                ),
                expected_output='{"answer": 443000}',
                system_prompt=system,
                metadata={"answer_type": "number", "expected": 443000},
            ),
            # 7 — multi-column computation
            EvalTask(
                name="total_revenue",
                prompt=(
                    "Given this table:\n\n"
                    "| Product  | Quantity | Unit Price |\n"
                    "|----------|----------|------------|\n"
                    "| Hammer   | 15       | 12.00      |\n"
                    "| Nails    | 200      | 0.10       |\n"
                    "| Saw      | 8        | 25.00      |\n"
                    "| Tape     | 30       | 3.50       |\n"
                    "\nWhat is the total revenue (sum of Quantity * Unit Price for all products)?\n"
                    'Answer with {"answer": <number>}'
                ),
                expected_output='{"answer": 505}',
                system_prompt=system,
                metadata={"answer_type": "number", "expected": 505},
            ),
            # 8 — conditional filter with string answer
            EvalTask(
                name="top_scorer_science",
                prompt=(
                    "Given this table:\n\n"
                    "| Student | Math | Science | History |\n"
                    "|---------|------|---------|--------|\n"
                    "| Fay     | 72   | 95      | 88     |\n"
                    "| Greg    | 88   | 82      | 91     |\n"
                    "| Hana    | 91   | 97      | 79     |\n"
                    "| Ivan    | 85   | 88      | 94     |\n"
                    "\nWhich student has the highest Science score?\n"
                    'Answer with {"answer": "<student name>"}'
                ),
                expected_output='{"answer": "Hana"}',
                system_prompt=system,
                metadata={"answer_type": "string", "expected": "Hana"},
            ),
            # 9 — percentage calculation
            EvalTask(
                name="pass_rate",
                prompt=(
                    "Given this table:\n\n"
                    "| Test   | Passed | Failed |\n"
                    "|--------|--------|--------|\n"
                    "| Unit   | 40     | 10     |\n"
                    "| Integration | 35 | 15    |\n"
                    "| E2E    | 25     | 0      |\n"
                    "\nWhat is the total number of passed tests across all categories?\n"
                    'Answer with {"answer": <number>}'
                ),
                expected_output='{"answer": 100}',
                system_prompt=system,
                metadata={"answer_type": "number", "expected": 100},
            ),
            # 10 — multi-step: filter, compute, compare
            EvalTask(
                name="busiest_quarter",
                prompt=(
                    "Given this table:\n\n"
                    "| Quarter | Region | Sales |\n"
                    "|---------|--------|-------|\n"
                    "| Q1      | North  | 4200  |\n"
                    "| Q1      | South  | 3800  |\n"
                    "| Q2      | North  | 5100  |\n"
                    "| Q2      | South  | 4900  |\n"
                    "| Q3      | North  | 3900  |\n"
                    "| Q3      | South  | 4100  |\n"
                    "| Q4      | North  | 6000  |\n"
                    "| Q4      | South  | 5500  |\n"
                    "\nWhich quarter had the highest total sales (sum of North and South)?\n"
                    'Answer with {"answer": "<quarter>"}'
                ),
                expected_output='{"answer": "Q4"}',
                system_prompt=system,
                # Q1=8000, Q2=10000, Q3=8000, Q4=11500
                metadata={"answer_type": "string", "expected": "Q4"},
            ),
        ]

    def gbnf_grammar(self, task: EvalTask) -> str:
        if task.metadata["answer_type"] == "number":
            return json_answer_number()
        return json_answer_string()

    def score(self, task: EvalTask, response: str) -> TaskScore:
        expected = task.metadata["expected"]
        if task.metadata["answer_type"] == "number":
            return score_numeric_match(response, float(expected))
        return score_json_answer_string(response, str(expected))
