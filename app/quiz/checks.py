"""What the code checks about a written question. The model's opinion comes after it and costs a call."""

from pydantic import ValidationError

from app.schemas.generation import DraftQuestion

MIN_QUOTE = 15
MAX_QUOTE = 400
MIN_OPTIONS = 3
MAX_OPTIONS = 5


def _normalized(text: str) -> str:
    return " ".join(text.split()).casefold()


def problems(question: dict, source_text: str) -> list[str]:
    """What is wrong with the question, in words the author can act on. Empty: the code has no objection.

    The quote is the proof that the right answer comes from the text, and the only thing here that a model cannot
    be trusted with: it either is in the chunk or it is not."""
    found = []
    quote = question["quote"].strip()
    if not MIN_QUOTE <= len(quote) <= MAX_QUOTE:
        found.append(f"the quote must be from {MIN_QUOTE} to {MAX_QUOTE} characters")
    elif _normalized(quote) not in _normalized(source_text):
        found.append("the quote is not in the source text: copy a passage of the source exactly")
    if not MIN_OPTIONS <= len(question["options"]) <= MAX_OPTIONS:
        found.append(f"there must be from {MIN_OPTIONS} to {MAX_OPTIONS} options")
    try:
        # the same rules as for a question a teacher writes by hand, so an approval can't fail on them
        DraftQuestion.model_validate({**question, "question_type": "single_choice"})
    except ValidationError as error:
        # only our own messages: the input of the model is not repeated
        found.extend(dict.fromkeys(str(item["msg"]).removeprefix("Value error, ") for item in error.errors()))
    return found
