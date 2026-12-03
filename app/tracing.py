"""Tracing of the agents in LangSmith.

LangChain and LangGraph send a trace of every run by themselves when LANGSMITH_TRACING=true and LANGSMITH_API_KEY is
set (and LANGSMITH_ENDPOINT / LANGSMITH_PROJECT, if needed). Here: safe defaults and the names, tags and metadata that
make a trace easy to find. Without the key nothing is sent.

By default the texts (lectures, questions, answers) are NOT sent: only the shape of the run, the timings and the
tokens. TRACE_CONTENT=true turns the texts on, for a local or a test stand.
"""

import os

from langchain_core.runnables import RunnableConfig

from app import config

# What Terraform puts into the secret before the real key is there (terraform/base/tracing.tf)
PLACEHOLDER_KEY = "unset"


def configure_tracing() -> None:
    """Switches tracing off when there is no real key (it could only fail). Hides inputs and outputs of the traces
    unless TRACE_CONTENT is on. An explicit LANGSMITH_HIDE_* wins."""
    if os.environ.get("LANGSMITH_API_KEY", "").strip() in ("", PLACEHOLDER_KEY):
        os.environ["LANGSMITH_TRACING"] = "false"
    if not config.TRACE_CONTENT:
        os.environ.setdefault("LANGSMITH_HIDE_INPUTS", "true")
        os.environ.setdefault("LANGSMITH_HIDE_OUTPUTS", "true")


def trace_config(name: str, config_for_calls: RunnableConfig | None = None, **metadata: str | int) -> RunnableConfig:
    """The name, the tags and the metadata of a run for LangSmith, added to the config of the call. Only ids and
    numbers go here, never text of the user."""
    base = dict(config_for_calls or {})
    return {
        **base,
        "run_name": name,
        "tags": [*base.get("tags", []), name, config.APP_ENV],
        "metadata": {**base.get("metadata", {}), **metadata, "environment": config.APP_ENV},
    }
