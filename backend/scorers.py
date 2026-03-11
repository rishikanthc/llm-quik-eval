"""Deterministic scoring functions for eval tasks."""
import json
import re
import subprocess
import tempfile
import os
from models import TaskScore
from config import settings


def score_json_validity(response: str) -> float:
    """Return 1.0 if response is valid JSON, 0.0 otherwise."""
    try:
        json.loads(response)
        return 1.0
    except (json.JSONDecodeError, TypeError):
        return 0.0


def score_field_correctness(response: str, expected: dict) -> float:
    """Score how many fields match expected values. Case-insensitive string comparison."""
    try:
        actual = json.loads(response)
    except (json.JSONDecodeError, TypeError):
        return 0.0
    if not isinstance(actual, dict) or not isinstance(expected, dict):
        return 0.0
    if not expected:
        return 1.0
    matches = 0
    for key, exp_val in expected.items():
        act_val = actual.get(key)
        if act_val is None:
            continue
        if isinstance(exp_val, str) and isinstance(act_val, str):
            if exp_val.strip().lower() == act_val.strip().lower():
                matches += 1
        elif act_val == exp_val:
            matches += 1
    return matches / len(expected)


def score_structured_output(response: str, expected: dict) -> TaskScore:
    """0.4 * JSON validity + 0.6 * field correctness."""
    validity = score_json_validity(response)
    correctness = score_field_correctness(response, expected)
    score = 0.4 * validity + 0.6 * correctness
    return TaskScore(score=score, details={"json_valid": validity, "field_correctness": correctness})


def score_exact_match(response: str, expected: str) -> TaskScore:
    """Case-insensitive trimmed exact match."""
    match = response.strip().lower() == expected.strip().lower()
    return TaskScore(score=1.0 if match else 0.0)


def score_numeric_match(response: str, expected_num: float) -> TaskScore:
    """Extract number from JSON {"answer": N}, check exact match."""
    try:
        parsed = json.loads(response)
        actual = float(parsed.get("answer", ""))
        match = abs(actual - expected_num) < 1e-6
        return TaskScore(score=1.0 if match else 0.0, details={"actual": actual, "expected": expected_num})
    except (json.JSONDecodeError, TypeError, ValueError):
        return TaskScore(score=0.0, details={"parse_error": True})


def score_json_answer_string(response: str, expected: str) -> TaskScore:
    """Extract answer string from JSON, case-insensitive match."""
    try:
        parsed = json.loads(response)
        actual = str(parsed.get("answer", "")).strip().lower()
        expected_clean = expected.strip().lower()
        match = actual == expected_clean
        return TaskScore(score=1.0 if match else 0.0, details={"actual": actual, "expected": expected_clean})
    except (json.JSONDecodeError, TypeError):
        return TaskScore(score=0.0, details={"parse_error": True})


def score_word_count(response: str, expected_count: int) -> TaskScore:
    """Check if word list has exactly the expected count."""
    try:
        parsed = json.loads(response)
        words = parsed.get("words", [])
        actual_count = len(words)
        match = actual_count == expected_count
        return TaskScore(score=1.0 if match else 0.0, details={"actual_count": actual_count, "expected_count": expected_count})
    except (json.JSONDecodeError, TypeError):
        return TaskScore(score=0.0, details={"parse_error": True})


def score_line_count(response: str, expected_count: int) -> TaskScore:
    """Check if lines list has exactly the expected count."""
    try:
        parsed = json.loads(response)
        lines = parsed.get("lines", [])
        actual_count = len(lines)
        match = actual_count == expected_count
        return TaskScore(score=1.0 if match else 0.0, details={"actual_count": actual_count, "expected_count": expected_count})
    except (json.JSONDecodeError, TypeError):
        return TaskScore(score=0.0, details={"parse_error": True})


def score_tool_selection(response: str, expected_tool: str, expected_args: dict) -> TaskScore:
    """0.5 * correct tool + 0.5 * correct arguments."""
    try:
        parsed = json.loads(response)
        actual_tool = parsed.get("tool", "")
        actual_args = parsed.get("arguments", {})
        tool_match = 1.0 if actual_tool.strip().lower() == expected_tool.strip().lower() else 0.0
        if not expected_args:
            args_match = 1.0
        else:
            matches = sum(
                1 for k, v in expected_args.items()
                if str(actual_args.get(k, "")).strip().lower() == str(v).strip().lower()
            )
            args_match = matches / len(expected_args)
        score = 0.5 * tool_match + 0.5 * args_match
        return TaskScore(score=score, details={"tool_match": tool_match, "args_match": args_match})
    except (json.JSONDecodeError, TypeError):
        return TaskScore(score=0.0, details={"parse_error": True})


def score_code_execution(response: str, test_code: str) -> TaskScore:
    """Extract code from JSON {"code": "..."}, run tests via subprocess."""
    try:
        parsed = json.loads(response)
        code = parsed.get("code", "")
    except (json.JSONDecodeError, TypeError):
        return TaskScore(score=0.0, details={"parse_error": True})

    code = code.replace("\\n", "\n").replace("\\t", "\t").replace('\\"', '"')

    full_code = code + "\n\n" + test_code
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(full_code)
        f.flush()
        try:
            result = subprocess.run(
                ["python3", f.name],
                capture_output=True, text=True,
                timeout=settings.code_exec_timeout,
            )
            passed = result.returncode == 0
            return TaskScore(
                score=1.0 if passed else 0.0,
                details={"stdout": result.stdout[:500], "stderr": result.stderr[:500], "returncode": result.returncode},
            )
        except subprocess.TimeoutExpired:
            return TaskScore(score=0.0, details={"timeout": True})
        finally:
            os.unlink(f.name)


def score_string_match(response: str, expected: str) -> TaskScore:
    """Normalized string comparison — strip whitespace, compare."""
    norm_resp = re.sub(r'\s+', ' ', response.strip())
    norm_exp = re.sub(r'\s+', ' ', expected.strip())
    match = norm_resp == norm_exp
    return TaskScore(score=1.0 if match else 0.0)
