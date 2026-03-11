from categories.base import EvalCategory, EvalTask
from grammars import json_word_list, json_lines_list
from models import TaskScore
from scorers import score_word_count, score_line_count


class InstructionFollowingCategory(EvalCategory):
    def __init__(self):
        self.name = "instruction_following"
        self.description = (
            "Tests whether the model can follow specific instructions "
            "about output format and content, such as producing an exact "
            "number of words or lines."
        )

    def get_tasks(self) -> list[EvalTask]:
        system = (
            "Follow the user's instructions precisely. "
            "Respond only with the requested items, nothing extra."
        )
        return [
            # --- word list tasks ---
            EvalTask(
                name="three_colors",
                prompt="List exactly 3 colors.",
                expected_output='{"words": ["red", "blue", "green"], "count": 3}',
                system_prompt=system,
                metadata={"type": "words", "expected_count": 3},
            ),
            EvalTask(
                name="five_animals",
                prompt="List exactly 5 animals.",
                expected_output='{"words": ["dog", "cat", "horse", "eagle", "salmon"], "count": 5}',
                system_prompt=system,
                metadata={"type": "words", "expected_count": 5},
            ),
            EvalTask(
                name="four_european_countries",
                prompt="List exactly 4 countries in Europe.",
                expected_output='{"words": ["France", "Germany", "Spain", "Italy"], "count": 4}',
                system_prompt=system,
                metadata={"type": "words", "expected_count": 4},
            ),
            EvalTask(
                name="two_planets",
                prompt="List exactly 2 planets in our solar system.",
                expected_output='{"words": ["Mars", "Jupiter"], "count": 2}',
                system_prompt=system,
                metadata={"type": "words", "expected_count": 2},
            ),
            EvalTask(
                name="seven_days",
                prompt="List exactly 7 days of the week.",
                expected_output='{"words": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"], "count": 7}',
                system_prompt=system,
                metadata={"type": "words", "expected_count": 7},
            ),
            EvalTask(
                name="six_fruits",
                prompt="List exactly 6 fruits.",
                expected_output='{"words": ["apple", "banana", "cherry", "grape", "mango", "peach"], "count": 6}',
                system_prompt=system,
                metadata={"type": "words", "expected_count": 6},
            ),
            # --- lines list tasks ---
            EvalTask(
                name="three_line_poem",
                prompt="Write a poem that is exactly 3 lines long.",
                expected_output='{"lines": ["Line one", "Line two", "Line three"], "count": 3}',
                system_prompt=system,
                metadata={"type": "lines", "expected_count": 3},
            ),
            EvalTask(
                name="four_fun_facts",
                prompt="Write exactly 4 fun facts, one per line.",
                expected_output='{"lines": ["Fact 1", "Fact 2", "Fact 3", "Fact 4"], "count": 4}',
                system_prompt=system,
                metadata={"type": "lines", "expected_count": 4},
            ),
            EvalTask(
                name="two_sentences_about_water",
                prompt="Write exactly 2 sentences about water, one per line.",
                expected_output='{"lines": ["Water is essential for life.", "Oceans cover most of Earth."], "count": 2}',
                system_prompt=system,
                metadata={"type": "lines", "expected_count": 2},
            ),
            EvalTask(
                name="five_step_instructions",
                prompt="Write exactly 5 steps for making a sandwich, one step per line.",
                expected_output='{"lines": ["Get bread.", "Add filling.", "Add condiments.", "Close sandwich.", "Serve."], "count": 5}',
                system_prompt=system,
                metadata={"type": "lines", "expected_count": 5},
            ),
        ]

    def gbnf_grammar(self, task: EvalTask) -> str:
        if task.metadata["type"] == "words":
            return json_word_list()
        return json_lines_list()

    def score(self, task: EvalTask, response: str) -> TaskScore:
        expected_count = task.metadata["expected_count"]
        if task.metadata["type"] == "words":
            return score_word_count(response, expected_count)
        return score_line_count(response, expected_count)
