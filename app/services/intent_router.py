import re
from enum import Enum


class MessageIntent(str, Enum):
    GENERAL_CHAT = "general_chat"
    DATABASE_QUERY = "database_query"
    CLASSIFICATION = "classification"


DATABASE_KEYWORDS = {
    "project",
    "projects",
    "budget",
    "budgets",
    "approved budget",
    "actual cost",
    "expense",
    "expenses",
    "vendor",
    "vendors",
    "supplier",
    "suppliers",
    "material",
    "materials",
    "activity",
    "activities",
    "milestone",
    "milestones",
    "purchase order",
    "purchase orders",
    "delivery",
    "deliveries",
    "incident",
    "incidents",
    "drawing",
    "drawings",
    "schedule",
    "delayed",
    "overdue",
    "active projects",
    "completed projects",
    "pending projects",
    "database",
    "table",
    "tables",
    "record",
    "records",
}


DATABASE_REQUEST_PATTERNS = {
    "show",
    "list",
    "find",
    "display",
    "retrieve",
    "fetch",
    "count",
    "calculate",
    "compare",
    "which",
    "how many",
    "how much",
    "what is the total",
    "give me all",
    "get all",
}


CLASSIFICATION_PATTERNS = {
    "classify",
    "classification",
    "categorize",
    "categorise",
    "category",
    "risk level",
    "high risk",
    "medium risk",
    "low risk",
}


def normalize_routing_message(message: str) -> str:
    """
    Normalize a message before intent detection.
    """

    normalized = message.lower().strip()

    normalized = re.sub(
        r"[^\w\s'-]",
        " ",
        normalized,
    )

    normalized = re.sub(
        r"\s+",
        " ",
        normalized,
    )

    return normalized.strip()


def contains_phrase(
    message: str,
    phrases: set[str],
) -> bool:
    """
    Check whether any complete phrase occurs in the message.
    """

    return any(
        phrase in message
        for phrase in phrases
    )


def is_classification_request(
    message: str,
) -> bool:
    """
    Detect requests intended for the classification workflow.
    """

    normalized = normalize_routing_message(message)

    return contains_phrase(
        normalized,
        CLASSIFICATION_PATTERNS,
    )


def is_database_query(
    message: str,
) -> bool:
    """
    Detect questions that require actual EPC database records.
    """

    normalized = normalize_routing_message(message)

    has_database_keyword = contains_phrase(
        normalized,
        DATABASE_KEYWORDS,
    )

    has_database_action = contains_phrase(
        normalized,
        DATABASE_REQUEST_PATTERNS,
    )

    explicit_database_reference = contains_phrase(
        normalized,
        {
            "database",
            "from the database",
            "in the database",
            "database table",
            "stored records",
        },
    )

    if explicit_database_reference:
        return True

    if has_database_keyword and has_database_action:
        return True

    database_question_starts = (
        "which project",
        "which projects",
        "which vendor",
        "which vendors",
        "which material",
        "which materials",
        "how many projects",
        "how many vendors",
        "how many materials",
        "what projects",
        "what vendors",
        "what materials",
    )

    return normalized.startswith(
        database_question_starts
    )


def classify_message(
    message: str,
) -> MessageIntent:
    """
    Classify a message into one of the project's three intents.

    Database and classification requests are identified first.
    All remaining messages are sent to the general LLM.
    """

    if not message or not message.strip():
        return MessageIntent.GENERAL_CHAT

    if is_classification_request(message):
        return MessageIntent.CLASSIFICATION

    if is_database_query(message):
        return MessageIntent.DATABASE_QUERY

    return MessageIntent.GENERAL_CHAT