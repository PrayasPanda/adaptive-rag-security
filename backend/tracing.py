"""TRACING=none|langfuse|catalyst|both. Call setup() once, pass callbacks() into graph config."""
import json
import os
from dotenv import load_dotenv

load_dotenv()

MODE = os.getenv("TRACING", "none").lower()
FAKE_SECRET = "FAKE_KEY_sk-test-123"
_callbacks = []
_catalyst_tracer = None


def _mask(v):
    return v.replace(FAKE_SECRET, "[REDACTED]") if isinstance(v, str) else v


def setup():
    global _catalyst_tracer
    if MODE in ("langfuse", "both"):
        from langfuse import Langfuse
        from langfuse.langchain import CallbackHandler  # reads LANGFUSE_* env vars
        if os.getenv("LANGFUSE_MASK") == "1":
            Langfuse(mask=lambda data, **kw: json.loads(_mask(json.dumps(data, default=str))))
        _callbacks.append(CallbackHandler())
    if MODE in ("catalyst", "both"):
        from ragaai_catalyst import RagaAICatalyst, Tracer, init_tracing
        catalyst = RagaAICatalyst(
            access_key=os.getenv("CATALYST_ACCESS_KEY"),
            secret_key=os.getenv("CATALYST_SECRET_KEY"),
            base_url=os.getenv("CATALYST_ENDPOINT"),
        )
        _catalyst_tracer = Tracer(
            project_name=os.getenv("CATALYST_PROJECT", "adaptive-rag-eval"),
            dataset_name=os.getenv("CATALYST_DATASET", "eval"),
            tracer_type="agentic/langgraph",
        )
        if os.getenv("CATALYST_MASK") == "1":
            _catalyst_tracer.register_masking_function(_mask)
        init_tracing(catalyst=catalyst, tracer=_catalyst_tracer)


def callbacks():
    return list(_callbacks)


def flush():
    if MODE in ("langfuse", "both"):
        from langfuse import get_client
        get_client().flush()
    if _catalyst_tracer is not None:
        _catalyst_tracer.stop()


if MODE != "none":
    setup()
