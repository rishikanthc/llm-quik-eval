"""Deterministic scoring functions for eval tasks."""
import ast
import json
import re
import subprocess
import sys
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


def _extract_python_code(response: str) -> tuple[str, str]:
    """Extract Python code from markdown fences, legacy JSON, or raw text."""
    text = response.strip()

    fenced_blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced_blocks:
        return fenced_blocks[0].strip(), "markdown_fence"

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict) and isinstance(parsed.get("code"), str):
            return parsed["code"], "json_code_field"
    except (json.JSONDecodeError, TypeError):
        pass

    match = re.search(r"(?ms)^\s*(def |class |from |import ).*$", text)
    if match:
        return text[match.start():].strip(), "raw_python"

    return text, "raw_response"


def score_code_execution(response: str, test_code: str) -> TaskScore:
    """Extract code from markdown, raw Python, or legacy JSON and run tests."""
    code, extraction_source = _extract_python_code(response)
    if not code:
        return TaskScore(score=0.0, details={"parse_error": True, "extraction_source": extraction_source})

    try:
        ast.parse(code)
    except SyntaxError as exc:
        return TaskScore(
            score=0.0,
            details={
                "syntax_error": True,
                "message": str(exc),
                "line": exc.lineno,
                "offset": exc.offset,
                "extracted_code": code,
                "test_code": test_code,
                "extraction_source": extraction_source,
            },
        )

    full_code = code + "\n\n" + test_code
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(full_code)
        f.flush()
        try:
            result = subprocess.run(
                [sys.executable, f.name],
                capture_output=True, text=True,
                timeout=settings.code_exec_timeout,
            )
            passed = result.returncode == 0
            return TaskScore(
                score=1.0 if passed else 0.0,
                details={
                    "extracted_code": code,
                    "test_code": test_code,
                    "stdout": result.stdout[:500],
                    "stderr": result.stderr[:500],
                    "returncode": result.returncode,
                    "extraction_source": extraction_source,
                },
            )
        except subprocess.TimeoutExpired:
            return TaskScore(
                score=0.0,
                details={
                    "timeout": True,
                    "extracted_code": code,
                    "test_code": test_code,
                    "extraction_source": extraction_source,
                },
            )
        finally:
            os.unlink(f.name)


def score_string_match(response: str, expected: str) -> TaskScore:
    """Normalized string comparison — strip whitespace, compare."""
    norm_resp = re.sub(r'\s+', ' ', response.strip())
    norm_exp = re.sub(r'\s+', ' ', expected.strip())
    match = norm_resp == norm_exp
    return TaskScore(score=1.0 if match else 0.0)


def _normalize_json_types(obj):
    """Recursively normalize JSON types for comparison.
    Converts numeric strings to numbers where possible so that
    '1' and 1 are treated as equivalent (common with CSV-to-JSON).
    """
    if isinstance(obj, dict):
        return {k: _normalize_json_types(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_normalize_json_types(v) for v in obj]
    if isinstance(obj, str):
        # Try to parse as number for flexible comparison
        try:
            if "." in obj or "e" in obj.lower():
                return float(obj)
            return int(obj)
        except ValueError:
            return obj
    return obj


def score_json_semantic(response: str, expected: str, normalize_types: bool = False) -> TaskScore:
    """Parse both as JSON and compare structurally.
    Handles whitespace, formatting, key ordering differences.
    If normalize_types=True, numeric strings are coerced to numbers.
    """
    try:
        actual_obj = json.loads(response)
    except (json.JSONDecodeError, TypeError):
        return TaskScore(score=0.0, details={"parse_error": "response"})
    try:
        expected_obj = json.loads(expected)
    except (json.JSONDecodeError, TypeError):
        return TaskScore(score=0.0, details={"parse_error": "expected"})

    if normalize_types:
        actual_obj = _normalize_json_types(actual_obj)
        expected_obj = _normalize_json_types(expected_obj)

    match = actual_obj == expected_obj
    return TaskScore(score=1.0 if match else 0.0, details={"match": match})


def score_csv_match(response: str, expected: str) -> TaskScore:
    """Parse both as CSV and compare cell-by-cell.
    Handles quoting style differences (quoted vs unquoted cells).
    """
    import csv
    import io

    def parse_csv(text: str) -> list[list[str]]:
        reader = csv.reader(io.StringIO(text.strip()))
        return [row for row in reader]

    try:
        actual_rows = parse_csv(response)
        expected_rows = parse_csv(expected)
    except Exception:
        return TaskScore(score=0.0, details={"parse_error": True})

    if len(actual_rows) != len(expected_rows):
        return TaskScore(score=0.0, details={
            "row_count_mismatch": True,
            "actual_rows": len(actual_rows),
            "expected_rows": len(expected_rows),
        })

    total_cells = 0
    matching_cells = 0
    for a_row, e_row in zip(actual_rows, expected_rows):
        max_len = max(len(a_row), len(e_row))
        for i in range(max_len):
            total_cells += 1
            a_cell = a_row[i].strip() if i < len(a_row) else ""
            e_cell = e_row[i].strip() if i < len(e_row) else ""
            if a_cell == e_cell:
                matching_cells += 1

    score = matching_cells / total_cells if total_cells > 0 else 0.0
    return TaskScore(score=score, details={"matching_cells": matching_cells, "total_cells": total_cells})
