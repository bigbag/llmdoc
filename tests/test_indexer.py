"""Test the ranges that search and excerpts share."""

import pytest

from llmdoc.indexer import chunk_ranges


@pytest.mark.parametrize("text", ["", " \t\n\n"])
def test_blank_text_has_no_chunks(text):
    assert list(chunk_ranges(text)) == []


def test_ranges():
    prefix = "  Начало.\n\n\n  Заголовок  \n\n"
    text = prefix + "".join(f"{i:03}字" for i in range(237)) + "末尾"
    offset = len(prefix)
    first, *ranges = chunk_ranges(text)
    assert text[slice(*first)] == "Начало.\n\n\n  Заголовок"
    assert [(start - offset, end - offset) for start, end in ranges] == [(0, 500), (400, 900), (800, 950)]


def test_repeated_sentence_boundaries():
    text = " ".join(char * 348 + "." for char in "abcd")
    ranges = list(chunk_ranges(text))
    assert ranges == [(0, 349), (249, 699), (599, 1049), (949, 1399)]


def test_blank_windows_inside_a_paragraph():
    text = "A" + " " * 1000 + "B"
    assert [text[start:end].strip() for start, end in chunk_ranges(text)] == ["A", "B"]
