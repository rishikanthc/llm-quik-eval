from categories.base import EvalCategory, EvalTask
from models import TaskScore
from scorers import score_code_execution


class CodeGenerationCategory(EvalCategory):
    def __init__(self):
        self.name = "code_generation"
        self.description = (
            "Tests the model's ability to write correct Python functions "
            "of increasing complexity, validated by running test assertions."
        )

    def get_tasks(self) -> list[EvalTask]:
        system = (
            "You are a Python programmer. Return only one fenced Markdown code block tagged "
            "as python. Do not include explanations, prose, or example usage. "
            "Only output the function definitions needed to solve the task."
        )
        return [
            # 1 — basic predicate
            EvalTask(
                name="is_even",
                prompt=(
                    "Write a Python function `is_even(n)` that returns True if n is even, "
                    "False otherwise."
                ),
                expected_output="Function that returns True for even numbers",
                system_prompt=system,
                metadata={
                    "test_code": "\n".join([
                        "assert is_even(0) is True",
                        "assert is_even(2) is True",
                        "assert is_even(3) is False",
                        "assert is_even(-4) is True",
                        "assert is_even(7) is False",
                    ])
                },
            ),
            # 2 — string manipulation
            EvalTask(
                name="reverse_string",
                prompt=(
                    "Write a Python function `reverse_string(s)` that takes a string "
                    "and returns it reversed."
                ),
                expected_output="Function that reverses a string",
                system_prompt=system,
                metadata={
                    "test_code": "\n".join([
                        'assert reverse_string("hello") == "olleh"',
                        'assert reverse_string("") == ""',
                        'assert reverse_string("a") == "a"',
                        'assert reverse_string("racecar") == "racecar"',
                    ])
                },
            ),
            # 3 — recursion / iteration
            EvalTask(
                name="fibonacci",
                prompt=(
                    "Write a Python function `fibonacci(n)` that returns the nth Fibonacci "
                    "number (0-indexed: fibonacci(0)=0, fibonacci(1)=1, fibonacci(2)=1, etc.)."
                ),
                expected_output="Function that computes nth Fibonacci number",
                system_prompt=system,
                metadata={
                    "test_code": "\n".join([
                        "assert fibonacci(0) == 0",
                        "assert fibonacci(1) == 1",
                        "assert fibonacci(2) == 1",
                        "assert fibonacci(10) == 55",
                        "assert fibonacci(15) == 610",
                    ])
                },
            ),
            # 4 — nested data structures
            EvalTask(
                name="flatten_list",
                prompt=(
                    "Write a Python function `flatten_list(lst)` that takes an arbitrarily "
                    "nested list of integers and returns a flat list of all integers in order."
                ),
                expected_output="Function that flattens nested lists",
                system_prompt=system,
                metadata={
                    "test_code": "\n".join([
                        "assert flatten_list([[1, 2], [3, [4, 5]]]) == [1, 2, 3, 4, 5]",
                        "assert flatten_list([]) == []",
                        "assert flatten_list([1, [2, [3, [4]]]]) == [1, 2, 3, 4]",
                        "assert flatten_list([[[[1]]]]) == [1]",
                    ])
                },
            ),
            # 5 — dictionary operations
            EvalTask(
                name="word_frequency",
                prompt=(
                    "Write a Python function `word_frequency(text)` that takes a string "
                    "and returns a dictionary mapping each lowercase word to its count. "
                    "Split on whitespace and strip punctuation (use only alphanumeric chars)."
                ),
                expected_output="Function that counts word frequencies",
                system_prompt=system,
                metadata={
                    "test_code": "\n".join([
                        'result = word_frequency("the cat and the dog")',
                        'assert result["the"] == 2',
                        'assert result["cat"] == 1',
                        'assert result["dog"] == 1',
                        'assert word_frequency("") == {}',
                        'result2 = word_frequency("Hello, hello HELLO")',
                        'assert result2["hello"] == 3',
                    ])
                },
            ),
            # 6 — sorting algorithm
            EvalTask(
                name="merge_sorted",
                prompt=(
                    "Write a Python function `merge_sorted(a, b)` that takes two sorted "
                    "lists of integers and returns a single sorted list containing all "
                    "elements from both."
                ),
                expected_output="Function that merges two sorted lists",
                system_prompt=system,
                metadata={
                    "test_code": "\n".join([
                        "assert merge_sorted([1, 3, 5], [2, 4, 6]) == [1, 2, 3, 4, 5, 6]",
                        "assert merge_sorted([], [1, 2]) == [1, 2]",
                        "assert merge_sorted([1, 2], []) == [1, 2]",
                        "assert merge_sorted([1, 1], [1, 1]) == [1, 1, 1, 1]",
                        "assert merge_sorted([-3, 0, 5], [-1, 4, 10]) == [-3, -1, 0, 4, 5, 10]",
                    ])
                },
            ),
            # 7 — matrix operations
            EvalTask(
                name="matrix_transpose",
                prompt=(
                    "Write a Python function `matrix_transpose(matrix)` that takes a 2D "
                    "list (list of lists) and returns its transpose. Rows become columns "
                    "and columns become rows."
                ),
                expected_output="Function that transposes a matrix",
                system_prompt=system,
                metadata={
                    "test_code": "\n".join([
                        "assert matrix_transpose([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]",
                        "assert matrix_transpose([[1]]) == [[1]]",
                        "assert matrix_transpose([[1, 2], [3, 4], [5, 6]]) == [[1, 3, 5], [2, 4, 6]]",
                    ])
                },
            ),
            # 8 — string parsing
            EvalTask(
                name="balanced_parens",
                prompt=(
                    "Write a Python function `balanced_parens(s)` that returns True if "
                    "the string has balanced parentheses (only considering '(' and ')'), "
                    "False otherwise."
                ),
                expected_output="Function that checks balanced parentheses",
                system_prompt=system,
                metadata={
                    "test_code": "\n".join([
                        'assert balanced_parens("()") is True',
                        'assert balanced_parens("(())") is True',
                        'assert balanced_parens("(()())") is True',
                        'assert balanced_parens("") is True',
                        'assert balanced_parens(")(") is False',
                        'assert balanced_parens("(()") is False',
                        'assert balanced_parens("())") is False',
                        'assert balanced_parens("hello (world)") is True',
                    ])
                },
            ),
            # 9 — graph / tree traversal
            EvalTask(
                name="depth_first_search",
                prompt=(
                    "Write a Python function `dfs_path(graph, start, end)` that takes an "
                    "adjacency list (dict mapping node to list of neighbors), a start node, "
                    "and an end node. Return a list representing a path from start to end "
                    "using depth-first search, or an empty list if no path exists."
                ),
                expected_output="Function that finds a DFS path in a graph",
                system_prompt=system,
                metadata={
                    "test_code": "\n".join([
                        "g = {'A': ['B', 'C'], 'B': ['D'], 'C': ['D'], 'D': []}",
                        "path = dfs_path(g, 'A', 'D')",
                        "assert path[0] == 'A'",
                        "assert path[-1] == 'D'",
                        "assert len(path) >= 2",
                        "# verify path is connected",
                        "for i in range(len(path) - 1):",
                        "    assert path[i + 1] in g[path[i]]",
                        "assert dfs_path(g, 'D', 'A') == []",
                        "assert dfs_path({'X': []}, 'X', 'X') == ['X']",
                    ])
                },
            ),
            # 10 — dynamic programming
            EvalTask(
                name="longest_common_subsequence",
                prompt=(
                    "Write a Python function `lcs_length(s1, s2)` that returns the length "
                    "of the longest common subsequence of two strings."
                ),
                expected_output="Function that computes LCS length",
                system_prompt=system,
                metadata={
                    "test_code": "\n".join([
                        'assert lcs_length("abcde", "ace") == 3',
                        'assert lcs_length("abc", "abc") == 3',
                        'assert lcs_length("abc", "def") == 0',
                        'assert lcs_length("", "abc") == 0',
                        'assert lcs_length("abcdef", "fbdamn") == 2',
                        'assert lcs_length("AGGTAB", "GXTXAYB") == 4',
                    ])
                },
            ),
        ]

    def gbnf_grammar(self, task: EvalTask) -> None:
        return None

    def score(self, task: EvalTask, response: str) -> TaskScore:
        return score_code_execution(response, task.metadata["test_code"])
