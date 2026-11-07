"""
schema.py — validator صغير لـ JSON Schema (بدل مكتبة jsonschema).

بيغطي اللي محتاجينه: type / required / enum / properties / items / maxLength / min/max items.
بنستخدمه في حاجتين: (1) التحقق من args بتاعة الأدوات قبل التنفيذ
(2) التحقق من الـ structured output اللي راجع من الموديل.
"""
from __future__ import annotations

from typing import Any


class SchemaError(ValueError):
    pass


_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool,
          "array": list, "object": dict}


def validate(value: Any, schema: dict, path: str = "$") -> None:
    t = schema.get("type")
    if t:
        ok = isinstance(value, _TYPES[t])
        if t in ("integer", "number") and isinstance(value, bool):
            ok = False
        if not ok:
            raise SchemaError(f"{path}: expected {t}, got {type(value).__name__}")
    if "enum" in schema and value not in schema["enum"]:
        raise SchemaError(f"{path}: must be one of {schema['enum']}, got {value!r}")
    if t == "string" and "maxLength" in schema and len(value) > schema["maxLength"]:
        raise SchemaError(f"{path}: longer than {schema['maxLength']} chars")
    if t in ("integer", "number"):
        if "minimum" in schema and value < schema["minimum"]:
            raise SchemaError(f"{path}: below minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            raise SchemaError(f"{path}: above maximum {schema['maximum']}")
    if t == "object":
        for r in schema.get("required", []):
            if r not in value:
                raise SchemaError(f"{path}.{r}: required field missing")
        props = schema.get("properties", {})
        for k, v in value.items():
            if k in props:
                validate(v, props[k], f"{path}.{k}")
            elif schema.get("additionalProperties") is False:
                raise SchemaError(f"{path}.{k}: unexpected field")
    if t == "array":
        if "minItems" in schema and len(value) < schema["minItems"]:
            raise SchemaError(f"{path}: needs at least {schema['minItems']} items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            raise SchemaError(f"{path}: at most {schema['maxItems']} items")
        if "items" in schema:
            for i, v in enumerate(value):
                validate(v, schema["items"], f"{path}[{i}]")
