from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class EvalTask:
    name: str
    prompt: str
    expected_output: str
    system_prompt: str = ""
    metadata: dict = field(default_factory=dict)


class EvalCategory(ABC):
    name: str
    description: str

    @abstractmethod
    def get_tasks(self) -> list[EvalTask]: ...

    @abstractmethod
    def gbnf_grammar(self, task: EvalTask) -> Optional[str]: ...

    @abstractmethod
    def score(self, task: EvalTask, response: str) -> "TaskScore": ...
