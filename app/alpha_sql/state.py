from dataclasses import dataclass, field
from typing import Any                     #Stores the current state of the SQL-solving problem.(user question, database schema, current SQL and MCTS state)

from app.alpha_sql.actions import ActionType


@dataclass
class ReasoningStep:
    """
    Stores the output produced by one Alpha-SQL action.
    """

    action: ActionType
    action_name: str
    output: str


@dataclass
class ReasoningState:
    """
    Represents the current partial reasoning state
    inside one MCTS trajectory.
    """

    question: str
    database_schema: str

    retrieval_snapshot: Any = None
    semantic_contract: Any = None
    entities_grounded: bool = False

    rephrased_question: str | None = None
    selected_schema: str | None = None
    identified_values: str | None = None
    identified_functions: str | None = None

    generated_sql: str | None = None
    revised_sql: str | None = None

    execution_result: dict[str, Any] | None = None
    execution_error: str | None = None

    reasoning_history: list[ReasoningStep] = field(
        default_factory=list
    )

    used_actions: set[ActionType] = field(
        default_factory=set
    )

    is_terminal: bool = False

    def add_reasoning_step(
        self,
        action: ActionType,
        action_name: str,
        output: str,
    ) -> None:
        """
        Add an action result to the reasoning history.
        """

        self.reasoning_history.append(
            ReasoningStep(
                action=action,
                action_name=action_name,
                output=output,
            )
        )

        self.used_actions.add(action)

    def current_sql(self) -> str | None:
        """
        Return the latest available SQL query.
        """

        if self.revised_sql:
            return self.revised_sql

        return self.generated_sql