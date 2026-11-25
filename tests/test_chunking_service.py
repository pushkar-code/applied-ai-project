"""Automated tests for page-aware text chunking."""

import unittest

from app.services.chunking_service import chunk_document
from app.services.document_service import ExtractedDocument, ExtractedPage


def make_document(*pages: str) -> ExtractedDocument:
    extracted_pages = [
        ExtractedPage(page_number=index, text=text)
        for index, text in enumerate(pages, start=1)
    ]
    return ExtractedDocument(
        filename="paper.pdf",
        total_pages=len(extracted_pages),
        total_characters=sum(len(page.text) for page in extracted_pages),
        pages=extracted_pages,
    )


class ChunkDocumentTests(unittest.TestCase):
    def test_text_shorter_than_chunk_size_returns_one_chunk(self) -> None:
        document = make_document("A short passage.")

        chunks = chunk_document(document, chunk_size=100, overlap=10)

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].text, "A short passage.")
        self.assertEqual((chunks[0].start_char, chunks[0].end_char), (0, 16))

    def test_long_text_is_split_at_configured_size(self) -> None:
        text = "x" * 25

        chunks = chunk_document(make_document(text), chunk_size=10, overlap=3)

        self.assertEqual([len(chunk.text) for chunk in chunks], [10, 10, 10, 4])
        self.assertTrue(all(len(chunk.text) <= 10 for chunk in chunks))

    def test_consecutive_chunks_overlap(self) -> None:
        chunks = chunk_document(make_document("x" * 25), chunk_size=10, overlap=3)

        for previous, current in zip(chunks, chunks[1:]):
            self.assertEqual(previous.text[-3:], current.text[:3])
            self.assertEqual(current.start_char, previous.end_char - 3)

    def test_empty_and_whitespace_only_pages_are_skipped(self) -> None:
        chunks = chunk_document(make_document("", " \n\t ", "content"), chunk_size=20, overlap=5)

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].page_number, 3)
        self.assertEqual(chunks[0].chunk_index, 0)

    def test_pages_keep_separate_metadata_and_sequential_indices(self) -> None:
        document = make_document("first page text", "second page text")

        chunks = chunk_document(document, chunk_size=8, overlap=2)

        self.assertEqual([chunk.chunk_index for chunk in chunks], list(range(len(chunks))))
        self.assertTrue(all(chunk.filename == "paper.pdf" for chunk in chunks))
        first_page_chunk_count = sum(chunk.page_number == 1 for chunk in chunks)
        self.assertGreater(first_page_chunk_count, 0)
        self.assertGreater(len(chunks) - first_page_chunk_count, 0)
        self.assertTrue(
            all(chunk.page_number == 1 for chunk in chunks[:first_page_chunk_count])
        )
        self.assertTrue(
            all(chunk.page_number == 2 for chunk in chunks[first_page_chunk_count:])
        )

    def test_invalid_chunk_size_and_overlap_are_rejected(self) -> None:
        document = make_document("some text")
        invalid_configs = [
            (0, 0),
            (-1, 0),
            (10, -1),
            (10, 10),
            (10, 11),
        ]

        for chunk_size, overlap in invalid_configs:
            with self.subTest(chunk_size=chunk_size, overlap=overlap):
                with self.assertRaises(ValueError):
                    chunk_document(document, chunk_size, overlap)

    def test_whitespace_boundaries_preserve_all_page_characters(self) -> None:
        text = "One sentence here. Another sentence follows. A final sentence ends here."
        chunks = chunk_document(make_document(text), chunk_size=24, overlap=5)

        self.assertTrue(chunks)
        self.assertEqual(chunks[0].start_char, 0)
        self.assertEqual(chunks[-1].end_char, len(text))
        self.assertTrue(any(chunk.text.endswith(" ") for chunk in chunks[:-1]))
        for chunk in chunks:
            self.assertEqual(text[chunk.start_char : chunk.end_char], chunk.text)
        for previous, current in zip(chunks, chunks[1:]):
            self.assertLessEqual(current.start_char, previous.end_char)

    def test_large_overlap_still_makes_progress(self) -> None:
        chunks = chunk_document(make_document("word " * 100), chunk_size=10, overlap=9)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(
            all(
                current.start_char > previous.start_char
                for previous, current in zip(chunks, chunks[1:])
            )
        )


if __name__ == "__main__":
    unittest.main()
