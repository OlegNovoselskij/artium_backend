from langchain_core.callbacks import BaseCallbackHandler


class UsageCounter(BaseCallbackHandler):
    """Adds up the tokens of every call of the model made inside one run of the graph."""

    def __init__(self) -> None:
        self.input_tokens = 0
        self.output_tokens = 0

    def on_llm_end(self, response, **kwargs) -> None:
        usage = getattr(response.generations[0][0].message, "usage_metadata", None) or {}
        self.input_tokens += usage.get("input_tokens", 0)
        self.output_tokens += usage.get("output_tokens", 0)
