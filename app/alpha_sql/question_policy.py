"""Clarify unmapped key/date terms instead of silently choosing unrelated fields."""
import re
from app.database.project_profile import projection_registry


def field_clarifications(question, schema):
    q = question.casefold().replace('_', ' ')
    known = {a.replace('_', ' ') for aliases, _ in projection_registry(schema) for a in aliases}
    issues = []
    covered = [(m.start(), m.end()) for label in known for m in re.finditer(r'\b' + re.escape(label) + r'\b', q)]
    for match in re.finditer(r"\b([a-z]+)\s+(key|id)\b", q):
        if any(a <= match.start() and b >= match.end() for a, b in covered):
            continue
        label = match.group(0)
        # Skip grammatical words that can precede an omitted field noun in a
        # natural-language request (for example, "show me key and status").
        # They are not evidence that "me key" is a database field.
        if label not in known and match[1] not in {'the', 'its', 'their', 'each', 'all', 'me', 'and'}:
            issues.append(f'Please clarify "{label}": use the exact field, such as project key, document key or WBS task key.')
    for match in re.finditer(r"\b([a-z]+)\s+(?:start|finish|end)\s+date\b", q):
        if match.group(0) not in known and match[1] not in {'the', 'its', 'their', 'and'}:
            issues.append(f'Please clarify "{match.group(0)}": specify planned, forecast, actual or contractual dates and their table.')
    return list(dict.fromkeys(issues))
