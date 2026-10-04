from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.alpha_sql_schemas import (
    AlphaSQLSearchRequest,
    AlphaSQLSearchResponse,
    AlphaSQLSelectionRequest,
    AlphaSQLSelectionResponse,
)
from app.container import get_alpha_sql_service
from app.services.alpha_sql_service import AlphaSqlService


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
    service: AlphaSqlService = Depends(get_alpha_sql_service),
) -> AlphaSQLSearchResponse:
    """
    Run 12 MCTS rollouts and return the
    top three SQL candidates.
    """

    try:
        return service.search(
            question=request.question,
        )

    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        ) from error

    except Exception as error:
        raise HTTPException(
            status_code=(status.HTTP_500_INTERNAL_SERVER_ERROR),
            detail=(f"Alpha-SQL search failed: {error}"),
        ) from error


@router.post(
    "/select",
    response_model=AlphaSQLSelectionResponse,
    status_code=status.HTTP_200_OK,
)
def approve_alpha_sql_candidate(
    request: AlphaSQLSelectionRequest,
    service: AlphaSqlService = Depends(get_alpha_sql_service),
) -> AlphaSQLSelectionResponse:
    """
    Approve one candidate or reject all candidates.
    """

    try:
        return service.select(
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
            status_code=(status.HTTP_500_INTERNAL_SERVER_ERROR),
            detail=(f"Candidate selection failed: {error}"),
        ) from error
