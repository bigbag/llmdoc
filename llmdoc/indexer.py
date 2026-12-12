"""Find searchable ranges in the original document."""

import re
from collections.abc import Iterator
from itertools import chain

CHUNK_SIZE = 500
OVERLAP = 100
PARAGRAPH = re.compile(r"\n\s*\n")
SENTENCE = re.compile(r"[.!?](?=\s)")
NONSPACE = re.compile(r"\S")


def chunk_ranges(text: str) -> Iterator[tuple[int, int]]:
    start = end = 0
    breaks = (match.start() for match in PARAGRAPH.finditer(text))
    for stop in chain(breaks, (len(text),)):
        left = end
        while left < stop and text[left].isspace():
            left += 1
        while stop > left and text[stop - 1].isspace():
            stop -= 1
        if left == stop:
            continue
        if start < end and stop - start > CHUNK_SIZE:
            yield start, end
            start = end
        if start == end:
            start = left
        end = stop
        if end - start > CHUNK_SIZE:
            while end - start > CHUNK_SIZE:
                cut = start + CHUNK_SIZE
                for match in SENTENCE.finditer(text, start + OVERLAP, cut + 1):
                    cut = match.end()
                if NONSPACE.search(text, start, cut):
                    yield start, cut
                start = cut - OVERLAP
            yield start, end
            start = end
    if start < end:
        yield start, end
