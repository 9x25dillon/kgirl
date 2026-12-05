from collections.abc import Mapping


def conservation(action: object, field: str, expected: object) -> bool:
    return isinstance(action, Mapping) and action.get(field) == expected


def ordering(action: object, left: str, right: str) -> bool:
    if not isinstance(action, Mapping):
        return False
    a, b = action.get(left), action.get(right)
    return isinstance(a, (int, float)) and isinstance(b, (int, float)) and a <= b


def temporal(action: object, field: str, previous: float) -> bool:
    return isinstance(action, Mapping) and isinstance(action.get(field), (int, float)) and action[field] >= previous
