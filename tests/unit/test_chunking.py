import pytest
from pydantic import ValidationError

from app.chunking import CHUNK_TOKENS, OVERLAP_TOKENS, chunk_document, count_tokens
from app.schemas.extracted_document import ExtractedDocument


def document(*sections, file_format="docx"):
    return ExtractedDocument(
        version=1,
        format=file_format,
        sections=[{"page": page, "headings": headings, "text": text} for page, headings, text in sections],
    )


def sentences(count, topic="Індекс"):
    return [f"{topic} номер {number} пришвидшує пошук рядків у таблиці." for number in range(count)]


def wrapped(text, width=60):
    """Breaks lines like the text of a PDF page: in the middle of sentences."""
    lines, line = [], ""
    for word in text.split(" "):
        if line and len(line) + len(word) >= width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    return "\n".join([*lines, line])


def test_short_sections_become_one_chunk_each_with_their_source():
    chunks = chunk_document(
        document((None, ["Бази", "Індекси"], "Перший розділ."), (None, ["Бази", "Транзакції"], "Другий розділ."))
    )
    assert [(c.index, c.content, c.headings, c.page) for c in chunks] == [
        (0, "Перший розділ.", ("Бази", "Індекси"), None),
        (1, "Другий розділ.", ("Бази", "Транзакції"), None),
    ]
    assert chunks[0].token_count == count_tokens("Перший розділ.")


def test_a_chunk_never_crosses_a_page():
    first, second = " ".join(sentences(60, "Перша")), " ".join(sentences(60, "Друга"))
    chunks = chunk_document(document((1, [], first), (2, [], second), file_format="pdf"))
    assert [c.index for c in chunks] == list(range(len(chunks)))
    for chunk in chunks:
        assert ("Перша" in chunk.content) == (chunk.page == 1)
        assert ("Друга" in chunk.content) == (chunk.page == 2)


def test_long_pdf_page_is_cut_between_sentences():
    source = sentences(120)
    chunks = chunk_document(document((1, [], wrapped(" ".join(source))), file_format="pdf"))
    assert len(chunks) > 1
    assert all(c.token_count <= CHUNK_TOKENS for c in chunks)
    for chunk in chunks:
        assert chunk.content.startswith("Індекс номер")
        assert chunk.content.endswith("таблиці.")
    joined = [c.content.replace("\n", " ") for c in chunks]
    assert all(any(sentence in text for text in joined) for sentence in source)


def test_neighbour_chunks_of_a_long_section_overlap():
    chunks = chunk_document(document((None, [], "\n".join(sentences(120)))))
    first, second = chunks[0].content.split("\n"), chunks[1].content.split("\n")
    shared = [line for line in first if line in second]
    assert shared
    assert first[-len(shared) :] == second[: len(shared)]
    assert count_tokens("\n".join(shared)) <= OVERLAP_TOKENS


def test_docx_paragraphs_that_fit_are_not_cut():
    paragraphs = [" ".join(sentences(8, f"Абзац{number}")) for number in range(6)]
    chunks = chunk_document(document((None, [], "\n".join(paragraphs))))
    assert len(chunks) > 1
    assert all(line in paragraphs for chunk in chunks for line in chunk.content.split("\n"))


def test_text_without_any_boundary_is_still_cut():
    chunks = chunk_document(document((None, [], "а" * 6000), file_format="txt"))
    assert len(chunks) > 1
    assert all(c.token_count <= CHUNK_TOKENS for c in chunks)


def test_empty_sections_give_no_chunks():
    assert chunk_document(document((1, [], "   \n "), file_format="pdf")) == []


def test_headings_are_added_to_the_text_for_embedding_only():
    chunk = chunk_document(document((None, ["Бази", "B-tree"], "Дерево збалансоване.")))[0]
    assert chunk.content == "Дерево збалансоване."
    assert chunk.embedding_text == "Бази > B-tree\n\nДерево збалансоване."
    assert chunk_document(document((None, [], "Без заголовка.")))[0].embedding_text == "Без заголовка."


def test_special_token_in_a_lecture_is_ordinary_text():
    assert chunk_document(document((None, [], "Токен <|endoftext|> закінчує документ.")))[0].token_count > 5


@pytest.mark.parametrize("broken", [{"version": 2}, {"format": "pptx"}, {"sections": [{"text": "x"}]}])
def test_unknown_file_format_is_rejected(broken):
    data = {"version": 1, "format": "txt", "sections": [], **broken}
    with pytest.raises(ValidationError):
        ExtractedDocument.model_validate(data)


def test_extra_fields_of_the_lambda_are_ignored():
    data = {"version": 1, "format": "txt", "sections": [], "source_key": "courses/1/x.txt", "etag": "abc"}
    assert (
        ExtractedDocument.model_validate_json(ExtractedDocument.model_validate(data).model_dump_json()).sections == []
    )
