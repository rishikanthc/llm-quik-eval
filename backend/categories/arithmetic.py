from categories.base import EvalCategory, EvalTask
from grammars import json_answer_number
from models import TaskScore
from scorers import score_numeric_match


class ArithmeticCategory(EvalCategory):
    def __init__(self):
        self.name = "arithmetic"
        self.description = (
            "Tests the model's ability to perform arithmetic and "
            "mathematical calculations, from simple operations to "
            "multi-step problems."
        )

    def get_tasks(self) -> list[EvalTask]:
        system = (
            "You are a precise calculator. Compute the answer to the "
            "math problem and respond with the numeric result only."
        )
        return [
            EvalTask(
                name="simple_addition",
                prompt="What is 15 + 27?",
                expected_output='{"answer": 42}',
                system_prompt=system,
                metadata={"expected": 42},
            ),
            EvalTask(
                name="simple_division",
                prompt="What is 144 / 12?",
                expected_output='{"answer": 12}',
                system_prompt=system,
                metadata={"expected": 12},
            ),
            EvalTask(
                name="multiplication",
                prompt="What is 23 * 17?",
                expected_output='{"answer": 391}',
                system_prompt=system,
                metadata={"expected": 391},
            ),
            EvalTask(
                name="subtraction",
                prompt="What is 1000 - 387?",
                expected_output='{"answer": 613}',
                system_prompt=system,
                metadata={"expected": 613},
            ),
            EvalTask(
                name="two_step_add_multiply",
                prompt="What is (8 + 12) * 5?",
                expected_output='{"answer": 100}',
                system_prompt=system,
                metadata={"expected": 100},
            ),
            EvalTask(
                name="two_step_multiply_subtract",
                prompt="What is 25 * 4 - 30?",
                expected_output='{"answer": 70}',
                system_prompt=system,
                metadata={"expected": 70},
            ),
            EvalTask(
                name="large_multiplication",
                prompt="What is 125 * 64?",
                expected_output='{"answer": 8000}',
                system_prompt=system,
                metadata={"expected": 8000},
            ),
            EvalTask(
                name="chained_operations",
                prompt="What is 100 / 4 + 75 - 18?",
                expected_output='{"answer": 82}',
                system_prompt=system,
                metadata={"expected": 82},
            ),
            EvalTask(
                name="square_computation",
                prompt="What is 37 squared? (37 * 37)",
                expected_output='{"answer": 1369}',
                system_prompt=system,
                metadata={"expected": 1369},
            ),
            EvalTask(
                name="multi_step_complex",
                prompt="What is (250 + 150) / 8 * 3 - 25?",
                expected_output='{"answer": 125}',
                system_prompt=system,
                metadata={"expected": 125},
            ),
        ]

    def gbnf_grammar(self, task: EvalTask) -> str:
        return json_answer_number()

    def score(self, task: EvalTask, response: str) -> TaskScore:
        return score_numeric_match(response, task.metadata["expected"])
