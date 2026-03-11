"""GBNF grammar builders for constrained decoding."""


def json_object(*fields: tuple[str, str]) -> str:
    """Build GBNF for a JSON object with typed fields.
    fields: list of (name, type) where type is 'string'|'number'|'integer'|'boolean'
    """
    type_rules = {
        "string": 'string',
        "number": 'number',
        "integer": 'integer',
        "boolean": 'boolean',
    }
    parts = []
    for i, (name, ftype) in enumerate(fields):
        rule = type_rules.get(ftype, "string")
        parts.append(f'"\\"" "{name}" "\\"" ws ":" ws {rule}')

    field_list = ' "," ws '.join(parts)
    return f"""\
root ::= "{{" ws {field_list} ws "}}"
ws ::= [ \\t\\n]*
string ::= "\\"" ([^"\\\\] | "\\\\" .)* "\\""
number ::= "-"? [0-9]+ ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
integer ::= "-"? [0-9]+
boolean ::= "true" | "false"
"""


def json_answer_number() -> str:
    """GBNF for {"answer": <number>}"""
    return json_object(("answer", "number"))


def json_answer_string() -> str:
    """GBNF for {"answer": "<string>"}"""
    return json_object(("answer", "string"))


def json_answer_integer() -> str:
    """GBNF for {"answer": <integer>}"""
    return json_object(("answer", "integer"))


def json_code() -> str:
    """GBNF for {"code": "<string>"}"""
    return json_object(("code", "string"))


def json_tool_call() -> str:
    """GBNF for {"tool": "<string>", "arguments": {<any key-value pairs>}}"""
    return """\
root ::= "{" ws "\\"tool\\"" ws ":" ws string ws "," ws "\\"arguments\\"" ws ":" ws object ws "}"
ws ::= [ \\t\\n]*
string ::= "\\"" ([^"\\\\] | "\\\\" .)* "\\""
number ::= "-"? [0-9]+ ("." [0-9]+)?
integer ::= "-"? [0-9]+
boolean ::= "true" | "false"
value ::= string | number | boolean | "null" | object | array
object ::= "{" ws (pair ("," ws pair)*)? ws "}"
pair ::= string ws ":" ws value
array ::= "[" ws (value ("," ws value)*)? ws "]"
"""


def json_word_list() -> str:
    """GBNF for {"words": ["word1", ...], "count": N}"""
    return """\
root ::= "{" ws "\\"words\\"" ws ":" ws array ws "," ws "\\"count\\"" ws ":" ws integer ws "}"
ws ::= [ \\t\\n]*
string ::= "\\"" ([^"\\\\] | "\\\\" .)* "\\""
integer ::= "-"? [0-9]+
array ::= "[" ws (string ("," ws string)*)? ws "]"
"""


def json_lines_list() -> str:
    """GBNF for {"lines": ["line1", ...], "count": N}"""
    return """\
root ::= "{" ws "\\"lines\\"" ws ":" ws array ws "," ws "\\"count\\"" ws ":" ws integer ws "}"
ws ::= [ \\t\\n]*
string ::= "\\"" ([^"\\\\] | "\\\\" .)* "\\""
integer ::= "-"? [0-9]+
array ::= "[" ws (string ("," ws string)*)? ws "]"
"""


def csv_output() -> str:
    """GBNF for CSV formatted output (rows of comma-separated values)."""
    return """\
root ::= row ("\\n" row)*
row ::= cell ("," cell)*
cell ::= "\\"" [^"\\n]* "\\"" | [^,\\n"]*
"""


def json_flexible_object() -> str:
    """GBNF for any valid JSON object."""
    return """\
root ::= object
ws ::= [ \\t\\n]*
string ::= "\\"" ([^"\\\\] | "\\\\" .)* "\\""
number ::= "-"? [0-9]+ ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
boolean ::= "true" | "false"
value ::= string | number | boolean | "null" | object | array
object ::= "{" ws (pair ("," ws pair)*)? ws "}"
pair ::= string ws ":" ws value
array ::= "[" ws (value ("," ws value)*)? ws "]"
"""
