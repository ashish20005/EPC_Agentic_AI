"""
One handler per Alpha-SQL action (A1-A7), plus the registry that maps an
ActionType to its handler. execute_action (executor.py) dispatches through
handlers.registry.ACTION_HANDLERS.
"""
