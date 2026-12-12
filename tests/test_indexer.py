"""Test the ranges that search and excerpts share."""

import pytest

from llmdoc.indexer import chunk_ranges


@pytest.mark.parametrize("text", ["", " \t\n\n"])
def test_blank_text_has_no_chunks(text):
    assert list(chunk_ranges(text)) == []


def test_ranges():
    text = "  Начало.\n\n\n  Заголовок  \n\n" + "字" * 950
    ranges = list(chunk_ranges(text))
    start, end = ranges[0]
    assert text[start:end] == "Начало.\n\n\n  Заголовок"
    ends = [end for _, end in ranges]
    assert ends.count(len(text)) == 1
    assert all(0 < end - start <= 500 for start, end in ranges)
    assert [text[start:end] for start, end in ranges[1:]] == ["字" * 500, "字" * 500, "字" * 150]


def test_sentence_boundary():
    text = "a" * 375 + ". " + "b" * 210
    first, second = chunk_ranges(text)
    assert text[slice(*first)] == "a" * 375 + "."
    assert text[slice(*second)].endswith("b" * 210)
    assert 0 < first[1] - second[0] <= 100
