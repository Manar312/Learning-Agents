"""
structured.py — طلب JSON من الموديل بشكل موثوق (parse + validate + repair loop).

المشكلة: الموديل ساعات يرجّع JSON جوه ```fences``` أو بكلام قبله، أو ينسى field.
الحل (بيتكرر في كل pattern بيعتمد على قرار من الموديل: Router / Planner / Evaluator):
  1) استخراج أول JSON من النص  2) تحقق بالـ schema
  3) لو فشل: نرجّع للموديل رسالة الخطأ بالظبط ونطلب إصلاح (max_repairs مرات).
"""
from __future__ import annotations

import dataclasses
import json
import re

from .errors import StructuredOutputError
from .llm.base import LLMClient
from .observability import log
from .schema import SchemaError, validate
from .types import LLMRequest

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def extract_json(text: str):
    m = _FENCE.search(text)
    if m:
        text = m.group(1)
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch in "{[":
            try:
                obj, _ = dec.raw_decode(text[i:])
                return obj
            except json.JSONDecodeError:
                continue
    raise ValueError("no JSON found in model output")


def structured_call(llm: LLMClient, req: LLMRequest, schema: dict | None = None, max_repairs: int = 2):
    cur = req
    last_err = ""
    for attempt in range(max_repairs + 1):
        resp = llm.complete(cur)
        try:
            data = extract_json(resp.text)
            if schema:
                validate(data, schema)
            return data
        except (ValueError, SchemaError) as e:
            last_err = str(e)
            log.warning("structured output invalid: %s", last_err)
            cur = dataclasses.replace(cur, messages=cur.messages + [
                {"role": "assistant", "content": resp.text or "(empty)"},
                {"role": "user", "content": f"Your reply was invalid: {last_err}. "
                                            "Reply again with ONLY the corrected JSON, no prose."}])
    raise StructuredOutputError(f"{req.purpose}: {last_err}")
