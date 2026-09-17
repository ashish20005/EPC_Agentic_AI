from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from app.alpha_sql.controller import RankedCandidate


InputFunction = Callable[[str], str]
OutputFunction = Callable[[str], Any]


@dataclass
class HumanSelectionResult:
    """
    Stores the result of the human approval stage.
    """

    approved: bool
    selected_candidate: RankedCandidate | None
    selected_rank: int | None
    message: str

    @property
    def final_sql(self) -> str | None:
        """
        Return the approved SQL query.
        """

        if self.selected_candidate is None:
            return None

        return self.selected_candidate.sql

    @property
    def execution_result(self):
        """
        Return the execution result of the
        approved candidate.
        """

        if self.selected_candidate is None:
            return None

        return self.selected_candidate.execution_result

    @property
    def execution_error(self) -> str | None:
        """
        Return the execution error of the
        approved candidate.
        """

        if self.selected_candidate is None:
            return None

        return self.selected_candidate.execution_error


def format_execution_result(
    execution_result: Any,
) -> str:
    """
    Convert an execution result into readable text.
    """

    if execution_result is None:
        return "No execution result."

    if isinstance(execution_result, list):
        if not execution_result:
            return "The query executed successfully but returned no rows."

        formatted_rows: list[str] = []

        for row_number, row in enumerate(
            execution_result,
            start=1,
        ):
            formatted_rows.append(
                f"Row {row_number}: {row}"
            )

        return "\n".join(formatted_rows)

    return str(execution_result)


def display_candidate(
    candidate: RankedCandidate,
    output_function: OutputFunction = print,
) -> None:
    """
    Display one ranked SQL candidate.
    """

    output_function("\n" + "=" * 70)
    output_function(
        f"CANDIDATE {candidate.rank}"
    )
    output_function("=" * 70)

    output_function(
        f"Reward: {candidate.reward:.3f}"
    )

    output_function(
        f"Occurrences: {candidate.occurrence_count}"
    )

    output_function(
        f"Reasoning path: {' → '.join(candidate.path)}"
    )

    output_function("\nSQL:")
    output_function(candidate.sql)

    output_function("\nExecution error:")

    if candidate.execution_error:
        output_function(candidate.execution_error)
    else:
        output_function("None")

    output_function("\nExecution result:")

    output_function(
        format_execution_result(
            candidate.execution_result
        )
    )


def display_top_candidates(
    ranked_candidates: list[RankedCandidate],
    maximum_candidates: int = 3,
    output_function: OutputFunction = print,
) -> list[RankedCandidate]:
    """
    Display the highest-ranked candidates.

    Returns the candidates that were displayed.
    """

    if maximum_candidates <= 0:
        raise ValueError(
            "maximum_candidates must be greater than zero."
        )

    displayed_candidates = ranked_candidates[
        :maximum_candidates
    ]

    if not displayed_candidates:
        output_function(
            "No SQL candidates are available for approval."
        )

        return []

    output_function("\n" + "#" * 70)
    output_function(
        "HUMAN-IN-THE-LOOP SQL APPROVAL"
    )
    output_function("#" * 70)

    output_function(
        "\nReview the SQL candidates generated "
        "after all MCTS rollouts."
    )

    for candidate in displayed_candidates:
        display_candidate(
            candidate=candidate,
            output_function=output_function,
        )

    return displayed_candidates


def request_candidate_selection(
    displayed_candidates: list[RankedCandidate],
    input_function: InputFunction = input,
    output_function: OutputFunction = print,
) -> HumanSelectionResult:
    """
    Ask the human to select one displayed candidate.

    Enter:
    1-N to approve a candidate
    0 to reject all candidates
    """

    if not displayed_candidates:
        return HumanSelectionResult(
            approved=False,
            selected_candidate=None,
            selected_rank=None,
            message=(
                "No candidates were available "
                "for human approval."
            ),
        )

    valid_candidate_numbers = {
        str(index)
        for index in range(
            1,
            len(displayed_candidates) + 1,
        )
    }

    while True:
        output_function("\n" + "-" * 70)

        output_function(
            "Select a candidate by entering its number."
        )

        output_function(
            "Enter 0 to reject all candidates."
        )

        choice = input_function(
            "Your selection: "
        ).strip()

        if choice == "0":
            return HumanSelectionResult(
                approved=False,
                selected_candidate=None,
                selected_rank=None,
                message=(
                    "The human reviewer rejected "
                    "all SQL candidates."
                ),
            )

        if choice not in valid_candidate_numbers:
            output_function(
                "Invalid selection. Enter a number "
                f"between 1 and "
                f"{len(displayed_candidates)}, "
                "or enter 0."
            )

            continue

        candidate_index = int(choice) - 1

        selected_candidate = displayed_candidates[
            candidate_index
        ]

        if selected_candidate.execution_error:
            output_function(
                "\nWarning: This candidate has "
                "an execution error."
            )

            confirmation = input_function(
                "Approve it anyway? (yes/no): "
            ).strip().lower()

            if confirmation not in {
                "yes",
                "y",
            }:
                output_function(
                    "Candidate was not approved. "
                    "Choose another candidate."
                )

                continue

        return HumanSelectionResult(
            approved=True,
            selected_candidate=selected_candidate,
            selected_rank=selected_candidate.rank,
            message=(
                "Candidate "
                f"{selected_candidate.rank} "
                "was approved."
            ),
        )


def perform_human_selection(
    ranked_candidates: list[RankedCandidate],
    maximum_candidates: int = 3,
    input_function: InputFunction = input,
    output_function: OutputFunction = print,
) -> HumanSelectionResult:
    """
    Display the top candidates and perform the
    one-time human approval stage.
    """

    displayed_candidates = display_top_candidates(
        ranked_candidates=ranked_candidates,
        maximum_candidates=maximum_candidates,
        output_function=output_function,
    )

    selection_result = request_candidate_selection(
        displayed_candidates=displayed_candidates,
        input_function=input_function,
        output_function=output_function,
    )

    output_function("\n" + "=" * 70)
    output_function("HUMAN SELECTION RESULT")
    output_function("=" * 70)

    output_function(selection_result.message)

    if selection_result.approved:
        output_function("\nApproved SQL:")
        output_function(
            selection_result.final_sql or ""
        )

        output_function("\nApproved execution result:")

        output_function(
            format_execution_result(
                selection_result.execution_result
            )
        )

    return selection_result