"""Semantic validation rules grouped by concern (projection, filters, joins, ...).

Each module holds the detect_* / validate_* functions for one concern; they are
called by app.alpha_sql.validation.validator and quality.
"""
