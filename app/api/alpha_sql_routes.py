from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

from app.api.alpha_sql_schemas import (
    AlphaSQLSearchRequest,
    AlphaSQLSearchResponse,
    AlphaSQLSelectionRequest,
    AlphaSQLSelectionResponse,
)
from app.api.alpha_sql_service import (
    run_alpha_sql_search,
    select_alpha_sql_candidate,
)


router = APIRouter(
    prefix="/alpha-sql",
    tags=["Alpha-SQL"],
)


@router.post(
    "/search",
    response_model=AlphaSQLSearchResponse,
    status_code=status.HTTP_200_OK,
)
def start_alpha_sql_search(
    request: AlphaSQLSearchRequest,
) -> AlphaSQLSearchResponse:
    """
    Run 12 MCTS rollouts and return the
    top three SQL candidates.
    """

    try:
        return run_alpha_sql_search(
            question=request.question,
        )

    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        ) from error

    except Exception as error:
        raise HTTPException(
            status_code=(
                status.HTTP_500_INTERNAL_SERVER_ERROR
            ),
            detail=(
                "Alpha-SQL search failed: "
                f"{error}"
            ),
        ) from error


@router.post(
    "/select",
    response_model=AlphaSQLSelectionResponse,
    status_code=status.HTTP_200_OK,
)
def approve_alpha_sql_candidate(
    request: AlphaSQLSelectionRequest,
) -> AlphaSQLSelectionResponse:
    """
    Approve one candidate or reject all candidates.
    """

    try:
        return select_alpha_sql_candidate(
            search_id=request.search_id,
            candidate_rank=request.candidate_rank,
        )

    except LookupError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(error),
        ) from error

    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        ) from error

    except Exception as error:
        raise HTTPException(
            status_code=(
                status.HTTP_500_INTERNAL_SERVER_ERROR
            ),
            detail=(
                "Candidate selection failed: "
                f"{error}"
            ),
        ) from error