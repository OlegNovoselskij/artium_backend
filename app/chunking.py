"""Splits the text of a lesson material into chunks for search.

The structure comes first: a chunk never crosses a section (a PDF page or the text under a DOCX heading).
A section that is too long is split further, on the largest boundary that works."""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.schemas.extracted_document import ExtractedDocument

# Raise it when the result of splitting changes: saved chunks then have to be built again
CHUNKER_VERSION = 1
# Starting values, not yet measured on search quality
CHUNK_TOKENS = 800
OVERLAP_TOKENS = 100
# The tokenizer of the OpenAI text-embedding-3 models
ENCODING = "cl100k_base"

SENTENCE_END = r"(?<=[.!?…])\s+"
# From the best place to cut to the worst one (all are regular expressions)
SEPARATORS = ["\n\n", "\n", SENTENCE_END, " ", ""]
# In the text of a PDF a new line is only the edge of the page, often in the middle of a sentence
PDF_SEPARATORS = ["\n\n", SENTENCE_END, "\n", " ", ""]


def embedding_text(content: str, headings: Sequence[str]) -> str:
    """What the embedding model gets: the headings tell what a chunk from the middle of a section is about."""
    if not headings:
        return content
    return " > ".join(headings) + "\n\n" + content


@dataclass(frozen=True)
class Chunk:
    index: int
    content: str
    token_count: int
    page: int | None
    headings: tuple[str, ...]

    @property
    def embedding_text(self) -> str:
        return embedding_text(self.content, self.headings)


@lru_cache(maxsize=1)
def _encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding(ENCODING)


def count_tokens(text: str) -> int:
    # A lecture may mention "<|endoftext|>": count it as ordinary text instead of raising an error
    return len(_encoding().encode(text, disallowed_special=()))


def chunk_document(document: ExtractedDocument) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_TOKENS,
        chunk_overlap=OVERLAP_TOKENS,
        length_function=count_tokens,
        separators=PDF_SEPARATORS if document.format == "pdf" else SEPARATORS,
        is_separator_regex=True,
    )
    chunks: list[Chunk] = []
    for section in document.sections:
        # some PDF files give the NUL character, and PostgreSQL cannot store it in text
        for content in splitter.split_text(section.text.replace("\x00", "")):
            chunks.append(
                Chunk(
                    index=len(chunks),
                    content=content,
                    token_count=count_tokens(content),
                    page=section.page,
                    headings=tuple(section.headings),
                )
            )
    return chunks
