from categories.structured_output import StructuredOutputCategory
from categories.information_extraction import InformationExtractionCategory
from categories.instruction_following import InstructionFollowingCategory
from categories.arithmetic import ArithmeticCategory
from categories.code_generation import CodeGenerationCategory
from categories.table_query import TableQueryCategory
from categories.retrieval import RetrievalCategory
from categories.tool_selection import ToolSelectionCategory
from categories.formatting import FormattingCategory

ALL_CATEGORIES = {
    "structured_output": StructuredOutputCategory(),
    "information_extraction": InformationExtractionCategory(),
    "instruction_following": InstructionFollowingCategory(),
    "arithmetic": ArithmeticCategory(),
    "code_generation": CodeGenerationCategory(),
    "table_query": TableQueryCategory(),
    "retrieval": RetrievalCategory(),
    "tool_selection": ToolSelectionCategory(),
    "formatting": FormattingCategory(),
}
