from dataclasses import dataclass

from interfaces import ActionToken, TaskPlan
from language import DeterministicLanguageProvider, LanguageService
from task import ACTION_SEQUENCE


@dataclass(frozen=True)
class PreparedTask:
    plan: TaskPlan
    tokens: tuple[ActionToken, ...]
    language_provider: str

    @property
    def action_names(self) -> tuple[str, ...]:
        return tuple(token.action_name for token in self.tokens)


class TaskPlanner:
    def __init__(self, language_service=None, action_sequence=None) -> None:
        self.language_service = language_service or LanguageService(
            DeterministicLanguageProvider()
        )
        self.action_sequence = tuple(action_sequence or ACTION_SEQUENCE)

        if not self.action_sequence:
            raise ValueError("Action sequence cannot be empty")

    def prepare(self, command, available_object_labels=()) -> PreparedTask:
        result = self.language_service.interpret(
            command,
            available_object_labels=available_object_labels,
        )
        tokens = tuple(
            ActionToken(
                relation_index=relation_index,
                action_name=action_name,
                object_label=relation.object_label,
                support_label=relation.support_label,
            )
            for relation_index, relation in enumerate(
                result.plan.execution_relations
            )
            for action_name in self.action_sequence
        )
        return PreparedTask(result.plan, tokens, result.provider)

