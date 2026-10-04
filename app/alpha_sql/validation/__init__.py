"""Semantic validation of generated SQL (split from semantic_validator.py, step 4.3).

Layers: sql_structure / sql_relations / schema -> result_columns -> rules/* ->
quality -> validator. Callers import from the submodules directly.
"""
