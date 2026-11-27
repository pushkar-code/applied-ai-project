"""Tests for conservative heading and bibliography detection."""

import unittest

from app.services.chunking_service import chunk_document
from app.services.document_service import ExtractedDocument, ExtractedPage
from app.services.section_service import detect_document_sections


def document(*pages: str) -> ExtractedDocument:
    values = [ExtractedPage(index, text) for index, text in enumerate(pages, start=1)]
    return ExtractedDocument(
        filename="paper.pdf",
        total_pages=len(values),
        total_characters=sum(len(page.text) for page in values),
        pages=values,
    )


class SectionDetectionTests(unittest.TestCase):
    def test_detects_numbered_sections_and_subsections(self):
        paper = document(
            "1 Introduction\nIntro body\n2 Related works\nPrior work\n"
            "3 Materials and methods\nMethods body\n3.2 Preprocessing\nPrep body\n"
            "4 Results and discussion\nResults body\n5 Discussion\n6 Conclusion\n"
        )
        headings = detect_document_sections(paper)

        self.assertEqual(
            [heading.section_name for heading in headings],
            [
                "Introduction",
                "Related works",
                "Materials and methods",
                "Preprocessing",
                "Results and discussion",
                "Discussion",
                "Conclusion",
            ],
        )

    def test_article_declarations_are_distinct_sections(self):
        paper = document(
            "5 Discussion\nStudy discussion.\nConclusion\nFindings.\n"
            "Data availability statement\nData note.\nAuthor contributions\nNames.\n"
            "Funding\nNo funding.\nConflict of interest\nNo conflict.\n"
            "Publisher’s note\nPublisher text.\n"
        )

        headings = detect_document_sections(paper)

        self.assertEqual(
            [heading.section_name for heading in headings if heading.section_name not in {"Front matter"}],
            [
                "Discussion",
                "Conclusion",
                "Data availability statement",
                "Author contributions",
                "Funding",
                "Conflict of interest",
                "Publisher’s note",
            ],
        )

    def test_references_table_column_is_not_detected_as_a_section(self):
        paper = document(
            "TABLE 2 Comparison of papers\nReferences\nDL Model(s)\nDataset\n"
            "Evaluation protocol\nKey performance metrics\nDoe et al. (2023)\n"
            "1 Introduction\nMain text continues.\n"
        )

        headings = detect_document_sections(paper)

        self.assertNotIn("References", [heading.section_name for heading in headings])
        self.assertIn("Introduction", [heading.section_name for heading in headings])

    def test_detects_actual_bibliography_using_following_citation_entries(self):
        bibliography = "\n".join(
            f"Author{i}, A. (20{20 + i}). Study title. doi:10.1234/example.{i}"
            for i in range(8)
        )
        paper = document("6 Conclusion\nConclusion text.\n", f"References\n{bibliography}")

        headings = detect_document_sections(paper)

        references = [heading for heading in headings if heading.section_name == "References"]
        self.assertEqual(len(references), 1)
        self.assertEqual(references[0].page_number, 2)
        self.assertEqual(references[0].start_char, 0)

    def test_chunks_keep_offsets_and_receive_sections_across_pages(self):
        paper = document(
            "2 Related work\n" + ("Prior work content. " * 20),
            "3 Methods\n" + ("Method content. " * 20),
        )

        chunks = chunk_document(paper, chunk_size=80, overlap=10)

        self.assertTrue(all(chunk.filename == "paper.pdf" for chunk in chunks))
        self.assertTrue(all(chunk.start_char >= 0 for chunk in chunks))
        self.assertTrue(all(chunk.end_char > chunk.start_char for chunk in chunks))
        self.assertEqual({chunk.section_name for chunk in chunks if chunk.page_number == 1}, {"Related work"})
        self.assertEqual({chunk.section_name for chunk in chunks if chunk.page_number == 2}, {"Methods"})

    def test_structured_abstract_is_labeled_and_title_material_is_separate(self):
        paper = document(
            "Article title and publisher details\n"
            "Introduction: Background text.\n"
            "Methods: Study methods.\n"
            "Results: Summary results.\n"
            "1 Introduction\nMain article text.\n"
        )

        chunks = chunk_document(paper, chunk_size=30, overlap=5)

        self.assertEqual(chunks[0].section_name, "Front matter")
        self.assertIn("Abstract", {chunk.section_name for chunk in chunks})
        self.assertIn("Introduction", {chunk.section_name for chunk in chunks})

    def test_conclusion_chunk_ends_before_publication_declarations(self):
        conclusion = "Conclusion\n" + ("Study findings and clinical implications.\n" * 8)
        declarations = (
            "Data availability statement\nData note.\n"
            "Author contributions\nAuthor list.\nFunding\nFunding note."
        )
        paper = document(conclusion + declarations)

        chunks = chunk_document(paper, chunk_size=1000, overlap=100)

        conclusion_chunks = [chunk for chunk in chunks if chunk.section_name == "Conclusion"]
        metadata_chunks = [chunk for chunk in chunks if chunk.section_name == "Data availability statement"]
        self.assertTrue(conclusion_chunks)
        self.assertTrue(metadata_chunks)
        self.assertTrue(all("Author contributions" not in chunk.text for chunk in conclusion_chunks))

    def test_table_caption_and_column_labels_stay_together_at_chunk_boundary(self):
        prefix = "p " * 160 + "\n"
        table = (
            "TABLE 1. Classification performance\nModel\nAccuracy (%)\n"
            "Sensitivity (%)\nSpecificity (%)\nDenseNet201\n98.4\n"
        )
        paper = document(prefix + table + ("following evidence " * 50))

        chunks = chunk_document(paper, chunk_size=400, overlap=60)

        table_chunk = next(chunk for chunk in chunks if "TABLE 1." in chunk.text)
        for label in ("Accuracy (%)", "Sensitivity (%)", "Specificity (%)"):
            self.assertIn(label, table_chunk.text)


if __name__ == "__main__":
    unittest.main()
