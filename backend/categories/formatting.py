"""Formatting eval category — tests the model's ability to transform data between formats."""

import json

from categories.base import EvalCategory, EvalTask
from grammars import csv_output, json_flexible_object
from models import TaskScore
from scorers import score_json_semantic, score_csv_match

SYSTEM_PROMPT = (
    "You are a helpful assistant that transforms data between formats. "
    "Output only the transformed data with no additional explanation."
)


class FormattingCategory(EvalCategory):
    def __init__(self):
        self.name = "formatting"
        self.description = (
            "Tests the model's ability to accurately transform data between "
            "formats such as JSON and CSV, including restructuring, reordering, "
            "and reformatting content while preserving all values."
        )

    def get_tasks(self) -> list[EvalTask]:
        return [
            # 1 — JSON array of objects to CSV
            EvalTask(
                name="json_array_to_csv",
                prompt=(
                    "Convert the following JSON array to CSV format with a header row.\n\n"
                    '[{"name": "Alice", "age": "30", "city": "New York"}, '
                    '{"name": "Bob", "age": "25", "city": "Chicago"}, '
                    '{"name": "Carol", "age": "35", "city": "Denver"}]'
                ),
                expected_output="name,age,city\nAlice,30,New York\nBob,25,Chicago\nCarol,35,Denver",
                system_prompt=SYSTEM_PROMPT,
                metadata={"grammar_type": "csv"},
            ),
            # 2 — Key-value pairs to JSON object
            EvalTask(
                name="kv_pairs_to_json",
                prompt=(
                    "Convert the following key-value pairs into a JSON object.\n\n"
                    "first_name: John\n"
                    "last_name: Doe\n"
                    "email: john.doe@example.com\n"
                    "phone: 555-0123"
                ),
                expected_output='{"first_name": "John", "last_name": "Doe", "email": "john.doe@example.com", "phone": "555-0123"}',
                system_prompt=SYSTEM_PROMPT,
                metadata={"grammar_type": "json"},
            ),
            # 3 — Reformat dates in CSV
            EvalTask(
                name="reformat_date_csv",
                prompt=(
                    "Convert the following dates from MM/DD/YYYY format to CSV with "
                    "columns: original,year,month,day\n\n"
                    "03/15/2024\n"
                    "12/01/2023\n"
                    "07/22/2025"
                ),
                expected_output="original,year,month,day\n03/15/2024,2024,03,15\n12/01/2023,2023,12,01\n07/22/2025,2025,07,22",
                system_prompt=SYSTEM_PROMPT,
                metadata={"grammar_type": "csv"},
            ),
            # 4 — CSV to JSON object with nested structure
            EvalTask(
                name="csv_to_json_nested",
                prompt=(
                    "Convert the following CSV row into a JSON object. Group the address "
                    "fields (street, city, state) under an \"address\" key.\n\n"
                    "name,street,city,state,phone\n"
                    "Jane Smith,42 Oak Lane,Portland,OR,503-555-0198"
                ),
                expected_output='{"name": "Jane Smith", "address": {"street": "42 Oak Lane", "city": "Portland", "state": "OR"}, "phone": "503-555-0198"}',
                system_prompt=SYSTEM_PROMPT,
                metadata={"grammar_type": "json"},
            ),
            # 5 — Plain text table to CSV
            EvalTask(
                name="text_table_to_csv",
                prompt=(
                    "Convert the following text table to CSV format.\n\n"
                    "Product      | Price  | Stock\n"
                    "Widget A     | 12.99  | 150\n"
                    "Widget B     | 8.50   | 300\n"
                    "Widget C     | 24.00  | 75"
                ),
                expected_output="Product,Price,Stock\nWidget A,12.99,150\nWidget B,8.50,300\nWidget C,24.00,75",
                system_prompt=SYSTEM_PROMPT,
                metadata={"grammar_type": "csv"},
            ),
            # 6 — Flat JSON to grouped JSON
            EvalTask(
                name="flat_json_to_grouped",
                prompt=(
                    "Restructure the following flat JSON into a grouped JSON object "
                    "with \"personal\" (name, age) and \"contact\" (email, phone) sections.\n\n"
                    '{"name": "Maria Garcia", "age": 28, "email": "maria@example.com", "phone": "555-0456"}'
                ),
                expected_output='{"personal": {"name": "Maria Garcia", "age": 28}, "contact": {"email": "maria@example.com", "phone": "555-0456"}}',
                system_prompt=SYSTEM_PROMPT,
                metadata={"grammar_type": "json"},
            ),
            # 7 — Multi-row CSV to JSON array
            EvalTask(
                name="csv_to_json_array",
                prompt=(
                    "Convert the following CSV data into a JSON object with a \"records\" "
                    "key containing an array of objects.\n\n"
                    "id,item,quantity\n"
                    "1,Pencil,50\n"
                    "2,Notebook,30\n"
                    "3,Eraser,100"
                ),
                expected_output='{"records": [{"id": 1, "item": "Pencil", "quantity": 50}, {"id": 2, "item": "Notebook", "quantity": 30}, {"id": 3, "item": "Eraser", "quantity": 100}]}',
                system_prompt=SYSTEM_PROMPT,
                metadata={"grammar_type": "json"},
            ),
            # 8 — JSON with arrays to flattened CSV
            EvalTask(
                name="json_arrays_to_csv",
                prompt=(
                    "Convert the following JSON into CSV format. Expand the tags array "
                    "into a single comma-separated string in a \"tags\" column.\n\n"
                    '[{"title": "Post A", "author": "Kim", "tags": ["python", "data"]}, '
                    '{"title": "Post B", "author": "Lee", "tags": ["rust", "systems"]}]'
                ),
                expected_output='title,author,tags\nPost A,Kim,"python,data"\nPost B,Lee,"rust,systems"',
                system_prompt=SYSTEM_PROMPT,
                metadata={"grammar_type": "csv"},
            ),
            # 9 — Inventory summary to JSON with computed field
            EvalTask(
                name="inventory_to_json",
                prompt=(
                    "Convert the following inventory data to a JSON object with a "
                    "\"summary\" key containing total_items and an \"items\" array. "
                    "total_items should be the sum of all quantities.\n\n"
                    "Bolts: 200\n"
                    "Nuts: 350\n"
                    "Washers: 450"
                ),
                expected_output='{"summary": {"total_items": 1000}, "items": [{"name": "Bolts", "quantity": 200}, {"name": "Nuts", "quantity": 350}, {"name": "Washers", "quantity": 450}]}',
                system_prompt=SYSTEM_PROMPT,
                metadata={"grammar_type": "json"},
            ),
            # 10 — Complex: multi-row CSV with sorting to CSV
            EvalTask(
                name="sort_csv_by_column",
                prompt=(
                    "Sort the following CSV data by the score column in descending "
                    "order and output as CSV.\n\n"
                    "name,score,grade\n"
                    "Alice,78,C\n"
                    "Bob,92,A\n"
                    "Carol,85,B\n"
                    "Dave,95,A\n"
                    "Eve,88,B"
                ),
                expected_output="name,score,grade\nDave,95,A\nBob,92,A\nEve,88,B\nCarol,85,B\nAlice,78,C",
                system_prompt=SYSTEM_PROMPT,
                metadata={"grammar_type": "csv"},
            ),
        ]

    def gbnf_grammar(self, task: EvalTask) -> str:
        if task.metadata["grammar_type"] == "csv":
            return csv_output()
        return json_flexible_object()

    def score(self, task: EvalTask, response: str) -> TaskScore:
        if task.metadata["grammar_type"] == "json":
            return score_json_semantic(response, task.expected_output, normalize_types=True)
        return score_csv_match(response, task.expected_output)
