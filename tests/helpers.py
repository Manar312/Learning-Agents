import json
from agentlab.demo_mock import build_demo_llm
from agentlab.llm import MockLLM, build_client
from agentlab.observability import reset_observability


def fresh(llm=None, **kw):
    reset_observability()
    return build_client(llm or build_demo_llm(), cache=False, **kw)


def j(**d):
    return json.dumps(d)
