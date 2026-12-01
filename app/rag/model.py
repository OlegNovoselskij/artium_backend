"""The chat model that writes the answers. The only place of app/rag that knows the provider."""

from langchain_openai import ChatOpenAI

from app import config

TIMEOUT_SECONDS = 40  # a person is waiting for the answer
SDK_RETRIES = 1
# includes the hidden "thinking" tokens of a reasoning model; limits the price of one answer
MAX_OUTPUT_TOKENS = 2000


def create_chat_model(api_key: str, **overrides) -> ChatOpenAI:
    options = {
        "model": config.ANSWER_MODEL,
        "api_key": api_key,
        "use_responses_api": True,
        "store": False,  # don't keep the question, the lecture text and the answer for later retrieval
        "reasoning": {"effort": config.ANSWER_REASONING_EFFORT},
        "max_tokens": MAX_OUTPUT_TOKENS,
        "timeout": TIMEOUT_SECONDS,
        "max_retries": SDK_RETRIES,
        "http_socket_options": (),  # the default network settings of the OpenAI SDK, with the proxy variables
    }
    return ChatOpenAI(**(options | overrides))
