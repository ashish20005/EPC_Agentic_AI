"""
Errors raised by the LLM transport. Kept in their own module so adapters and
parsers can raise them without importing the HTTP client.
"""


class LLMConnectionError(Exception):
    """
    Raised when the configured remote LLM API cannot be reached
    or returns an invalid response.
    """


class LLMDeadlineExceeded(LLMConnectionError):
    """
    Raised when the active Alpha-SQL search has exhausted
    its backend time budget.
    """
