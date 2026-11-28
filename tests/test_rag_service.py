"""Tests for document-grounded question answering orchestration."""

import unittest
from unittest.mock import patch

from app.providers.errors import RetryableProviderError
from app.services.rag_service import (
    UNVERIFIED_ANSWER,
    _validate_page_citations,
    answer_document_question,
)
from app.services.vector_store import RetrievalResult


DOCUMENT_ID = "a" * 64


def result(
    *,
    chunk_index=4,
    page_number=7,
    text="The proposed model achieved 99.85% accuracy in the test experiment.",
    section_name="Results",
    candidate_count=3,
    document_id=DOCUMENT_ID,
    filename="paper.pdf",
):
    return RetrievalResult(
        text=text,
        filename=filename,
        page_number=page_number,
        chunk_index=chunk_index,
        document_id=document_id,
        distance=0.22,
        section_name=section_name,
        reranking_score=1.4,
        candidate_count=candidate_count,
    )


class FakeEmbedder:
    def __init__(self):
        self.queries = []
        self.closed = False

    def embed_query(self, query):
        self.queries.append(query)
        return [0.0] * 1024

    def close(self):
        self.closed = True


class FakeStore:
    def __init__(self, results):
        self.results = results
        self.search_kwargs = None

    def search(self, embedding, **kwargs):
        self.search_kwargs = kwargs
        return self.results


class RAGServiceTests(unittest.TestCase):
    def setUp(self):
        self.embedder = FakeEmbedder()
        self.store = FakeStore([result()])

    def test_successful_grounded_answer_generation(self):
        captured = {}

        def generate(prompt):
            captured["prompt"] = prompt
            return {"answer": "The model reached 99.85% accuracy [Page 7].", "provider": "Gemini", "model": "test-model"}

        response = answer_document_question(
            "What accuracy was achieved?",
            DOCUMENT_ID,
            embedding_service=self.embedder,
            vector_store=self.store,
            response_generator=generate,
        )

        self.assertEqual(response["answer"], "The model reached 99.85% accuracy [Page 7].")
        self.assertIn("99.85%", captured["prompt"])
        self.assertIn("[SOURCE chunk=4 page=7 section='Results']", captured["prompt"])
        self.assertEqual(response["sources"][0]["page_number"], 7)
        self.assertEqual(response["sources"][0]["chunk_id"], f"{DOCUMENT_ID}:4")
        self.assertEqual(response["sources"][0]["filename"], "paper.pdf")
        self.assertEqual(response["sources"][0]["document_id"], DOCUMENT_ID)
        self.assertEqual(
            response["retrieval_metadata"],
            {"candidates_retrieved": 3, "selected_after_reranking": 1},
        )

    def test_rag_stages_log_elapsed_time_and_safe_outcomes(self):
        with self.assertLogs("app.services.rag_service", level="INFO") as captured:
            answer_document_question(
                "What accuracy was achieved?",
                DOCUMENT_ID,
                embedding_service=self.embedder,
                vector_store=self.store,
                response_generator=lambda prompt: {"answer": "Result [Page 7]."},
            )

        diagnostics = "\n".join(captured.output)
        for stage in ("query_embedding", "vector_search", "llm_generation"):
            self.assertIn(f"RAG stage={stage} outcome=start", diagnostics)
            self.assertIn(f"RAG stage={stage} elapsed_seconds=", diagnostics)
            self.assertIn("outcome=success", diagnostics)
        self.assertNotIn("What accuracy was achieved?", diagnostics)
        self.assertNotIn("Result [Page 7]", diagnostics)

    def test_page_references_are_requested_and_source_page_is_returned(self):
        response = answer_document_question(
            "What did the experiment show?",
            DOCUMENT_ID,
            embedding_service=self.embedder,
            vector_store=self.store,
            response_generator=lambda prompt: {
                "answer": "It reported 99.85% accuracy (p. 7).",
                "provider": "Groq",
                "model": "groq-test",
            },
        )
        self.assertIn("[Page 7]", response["answer"])
        self.assertEqual(response["sources"][0]["page_number"], 7)

    def test_insufficient_context_is_explicit(self):
        response = answer_document_question(
            "What was the hospital enrollment?",
            DOCUMENT_ID,
            embedding_service=self.embedder,
            vector_store=self.store,
            response_generator=lambda prompt: {
                "answer": "The retrieved excerpts do not provide hospital enrollment details [Page 7].",
                "provider": "Gemini",
                "model": "test-model",
            },
        )
        self.assertIn("do not provide", response["answer"])

    def test_no_retrieved_chunks_skips_llm_and_returns_insufficient_context(self):
        store = FakeStore([])

        def should_not_generate(_prompt):
            self.fail("LLM must not be called without retrieved evidence")

        response = answer_document_question(
            "What was found?",
            DOCUMENT_ID,
            embedding_service=self.embedder,
            vector_store=store,
            response_generator=should_not_generate,
        )

        self.assertIn("not contain enough information", response["answer"])
        self.assertEqual(response["sources"], [])
        self.assertEqual(response["retrieval_metadata"]["candidates_retrieved"], 0)

    def test_numeric_values_and_model_context_are_in_grounding_prompt(self):
        store = FakeStore(
            [result(text="DenseNet201 achieved 99.85% accuracy in Table 6.", page_number=17)]
        )
        captured = {}

        def generate(prompt):
            captured["prompt"] = prompt
            return {"answer": "DenseNet201 achieved 99.85% [Page 17]."}

        response = answer_document_question(
            "What were the results?",
            DOCUMENT_ID,
            embedding_service=self.embedder,
            vector_store=store,
            response_generator=generate,
        )
        self.assertIn("Preserve every reported numerical value exactly", captured["prompt"])
        self.assertIn("99.85%", captured["prompt"])
        self.assertIn("DenseNet201", captured["prompt"])
        self.assertIn("99.85%", response["answer"])
        self.assertIn("DenseNet201", response["answer"])

    def test_literature_review_is_distinguished_from_current_findings(self):
        captured = {}

        def generate(prompt):
            captured["prompt"] = prompt
            return {"answer": "This paper reports its own result [p. 7]."}

        answer_document_question(
            "What were this paper's findings?",
            DOCUMENT_ID,
            embedding_service=self.embedder,
            vector_store=self.store,
            response_generator=generate,
        )
        self.assertIn("Separate the paper's own experimental findings", captured["prompt"])

    def test_markdown_prompt_and_sample_questions_keep_grounding_rules(self):
        questions = (
            "What were the study findings?",
            "Which deep learning architectures were used?",
            "Which dataset was used?",
            "What preprocessing techniques were applied?",
        )
        markdown_answer = (
            "## Study findings\n\n"
            "| Model | Accuracy |\n|---|---:|\n| DenseNet201 | 99.85% |\n\n"
            "The result is reported for DenseNet201 [Page 7].\n\n"
            "**Summary:** The excerpt reports the result above [Page 7]."
        )
        table_lines = [line for line in markdown_answer.splitlines() if line.startswith("|")]
        self.assertGreaterEqual(len(table_lines), 3)
        self.assertRegex(table_lines[1], r"^\|\s*:?-{3,}")

        for question in questions:
            captured = {}

            def generate(prompt):
                captured["prompt"] = prompt
                return {"answer": markdown_answer}

            response = answer_document_question(
                question,
                DOCUMENT_ID,
                embedding_service=self.embedder,
                vector_store=self.store,
                response_generator=generate,
            )
            self.assertIn(question, captured["prompt"])
            self.assertIn("Return clean Markdown", captured["prompt"])
            self.assertIn("Claim that one model outperforms another only when", captured["prompt"])
            self.assertIn(
                "label the comparison as contextual and not direct",
                captured["prompt"],
            )
            self.assertIn("explicitly establish that contribution", captured["prompt"])
            self.assertIn("Do not combine distinct accuracy values", captured["prompt"])
            self.assertIn("summary no stronger than the evidence", captured["prompt"])
            self.assertIn("[Page 7]", response["answer"])

    def test_page_citations_must_match_returned_sources(self):
        response = answer_document_question(
            "What was the result?",
            DOCUMENT_ID,
            embedding_service=self.embedder,
            vector_store=self.store,
            response_generator=lambda prompt: {
                "answer": "The study achieved 99.85% accuracy [Page 99]."
            },
        )
        self.assertEqual(response["answer"], UNVERIFIED_ANSWER)
        self.assertEqual(response["sources"][0]["page_number"], 7)

    def test_supported_citation_whitespace_formats(self):
        citations = (
            "[Page 17]",
            "[Page\u202f17]",
            "[Page\u00a017]",
            "[p. 17]",
            "(p. 17)",
        )
        for citation in citations:
            with self.subTest(citation=repr(citation)):
                self.assertEqual(
                    _validate_page_citations(f"Supported claim {citation}.", {17}),
                    "Supported claim [Page 17].",
                )

    def test_citation_to_unavailable_page_is_rejected(self):
        self.assertEqual(
            _validate_page_citations("Claim [Page\u202f18].", {17}),
            UNVERIFIED_ANSWER,
        )

    def test_uncited_generated_answer_fails_closed(self):
        response = answer_document_question(
            "What was the result?",
            DOCUMENT_ID,
            embedding_service=self.embedder,
            vector_store=self.store,
            response_generator=lambda prompt: {"answer": "The model achieved 99.85% accuracy."},
        )
        self.assertEqual(response["answer"], UNVERIFIED_ANSWER)

    def test_groq_retryable_failure_uses_gemini_fallback(self):
        store = FakeStore([result()])
        with (
            patch(
                "app.providers.groq_provider.generate_response",
                side_effect=RetryableProviderError("temporary"),
            ),
            patch(
                "app.providers.gemini.generate_response",
                return_value={"answer": "Grounded answer [Page 7].", "provider": "Gemini", "model": "gemini-model"},
            ) as gemini,
        ):
            response = answer_document_question(
                "What is the result?",
                DOCUMENT_ID,
                embedding_service=self.embedder,
                vector_store=store,
            )
        self.assertEqual(response["provider"], "Gemini")
        gemini.assert_called_once()

    def test_document_id_is_passed_as_chroma_filter(self):
        answer_document_question(
            "What is the result?",
            DOCUMENT_ID,
            embedding_service=self.embedder,
            vector_store=self.store,
            response_generator=lambda prompt: {"answer": "Result [Page 7]."},
        )
        self.assertEqual(self.store.search_kwargs["document_id"], DOCUMENT_ID)

    def test_multiple_document_ids_are_passed_and_canonical_citations_validate(self):
        second_id = "b" * 64
        store = FakeStore([
            result(document_id=DOCUMENT_ID, filename="first-paper.pdf", page_number=7),
            result(document_id=second_id, filename="second-paper.pdf", page_number=7),
        ])
        captured = {}

        def generate(prompt):
            captured["prompt"] = prompt
            return {
                "answer": (
                    "The first paper reports a result [ID aaaaaaaa, Page 7]. "
                    "The second paper reports a result [ID bbbbbbbb, Page 7]."
                )
            }

        response = answer_document_question(
            "Compare the papers.",
            document_ids=[DOCUMENT_ID, second_id],
            embedding_service=self.embedder,
            vector_store=store,
            response_generator=generate,
        )

        self.assertEqual(store.search_kwargs["document_ids"], [DOCUMENT_ID, second_id])
        self.assertIsNone(store.search_kwargs["document_id"])
        self.assertIn("filename='first-paper.pdf' document_id=aaaaaaaa", captured["prompt"])
        self.assertIn("filename='second-paper.pdf' document_id=bbbbbbbb", captured["prompt"])
        self.assertIn("format [ID abcdef12, Page 17]", captured["prompt"])
        self.assertEqual(response["answer"].count("ID "), 2)
        self.assertNotEqual(response["answer"], UNVERIFIED_ANSWER)
        self.assertEqual(response["sources"][1]["filename"], "second-paper.pdf")
        self.assertEqual(response["sources"][1]["document_id"], second_id)

    def test_multi_document_citation_formats_and_unicode_whitespace_validate(self):
        second_id = "b" * 64
        store = FakeStore([
            result(document_id=DOCUMENT_ID, page_number=7),
            result(document_id=second_id, filename="other.pdf", page_number=8),
        ])
        citations = (
            "[ID aaaaaaaa, Page 7]",
            "【ID aaaaaaaa, Page 7】",
            "[aaaaaaaa, Page 7]",
            "【aaaaaaaa, Page 7】",
            "[ID\u202faaaaaaaa,\u202fPage\u202f7]",
            "【\u202faaaaaaaa,\u202fPage\u202f7】",
        )

        for citation in citations:
            with self.subTest(citation=repr(citation)), self.assertLogs(
                "app.services.rag_service", level="WARNING"
            ):
                response = answer_document_question(
                    "Compare the papers.",
                    document_ids=[DOCUMENT_ID, second_id],
                    embedding_service=self.embedder,
                    vector_store=store,
                    response_generator=lambda prompt, citation=citation: {
                        "answer": f"Supported statement {citation}."
                    },
                )

            self.assertEqual(response["answer"], f"Supported statement {citation}.")

    def test_multi_document_citations_cannot_borrow_another_documents_page(self):
        second_id = "b" * 64
        store = FakeStore([
            result(document_id=DOCUMENT_ID, filename="first-paper.pdf", page_number=7),
            result(document_id=second_id, filename="second-paper.pdf", page_number=8),
        ])
        response = answer_document_question(
            "Compare the papers.",
            document_ids=[DOCUMENT_ID, second_id],
            embedding_service=self.embedder,
            vector_store=store,
            response_generator=lambda prompt: {
                "answer": "The second paper reports a result [ID bbbbbbbb, Page 7]."
            },
        )

        self.assertEqual(response["answer"], UNVERIFIED_ANSWER)

    def test_same_page_across_documents_is_disambiguated_by_document_id(self):
        second_id = "b" * 64
        store = FakeStore([
            result(document_id=DOCUMENT_ID, filename="paper.pdf", page_number=7),
            result(document_id=second_id, filename="paper.pdf", page_number=7),
        ])
        response = answer_document_question(
            "Compare the papers.",
            document_ids=[DOCUMENT_ID, second_id],
            embedding_service=self.embedder,
            vector_store=store,
            response_generator=lambda prompt: {
                "answer": (
                    "First source [ID aaaaaaaa, Page 7]; "
                    "second source [ID bbbbbbbb, Page 7]."
                )
            },
        )

        self.assertEqual(response["answer"].count("ID "), 2)

    def test_multi_document_citation_rejects_wrong_identifier_for_same_filename_page(self):
        second_id = "b" * 64
        store = FakeStore([
            result(document_id=DOCUMENT_ID, filename="paper.pdf", page_number=7),
            result(document_id=second_id, filename="paper.pdf", page_number=7),
        ])
        response = answer_document_question(
            "Compare the papers.",
            document_ids=[DOCUMENT_ID, second_id],
            embedding_service=self.embedder,
            vector_store=store,
            response_generator=lambda prompt: {
                "answer": "Claim [ID cccccccc, Page 7]."
            },
        )

        self.assertEqual(response["answer"], UNVERIFIED_ANSWER)

    def test_multi_document_citation_rejects_malformed_format(self):
        second_id = "b" * 64
        store = FakeStore([
            result(document_id=DOCUMENT_ID, page_number=7),
            result(document_id=second_id, filename="other.pdf", page_number=8),
        ])
        response = answer_document_question(
            "Compare the papers.",
            document_ids=[DOCUMENT_ID, second_id],
            embedding_service=self.embedder,
            vector_store=store,
            response_generator=lambda prompt: {
                "answer": "Claim [ID aaaaaaaa Page 7]."
            },
        )

        self.assertEqual(response["answer"], UNVERIFIED_ANSWER)

    def test_multi_document_citation_failure_logs_safe_diagnostics(self):
        second_id = "b" * 64
        store = FakeStore([
            result(document_id=DOCUMENT_ID, filename="paper.pdf", page_number=7),
            result(document_id=second_id, filename="other.pdf", page_number=8),
        ])
        generated_answer = "Sensitive answer text [ID cccccccc, Page 7]."

        with self.assertLogs("app.services.rag_service", level="WARNING") as captured:
            response = answer_document_question(
                "Compare the papers.",
                document_ids=[DOCUMENT_ID, second_id],
                embedding_service=self.embedder,
                vector_store=store,
                response_generator=lambda prompt: {"answer": generated_answer},
            )

        self.assertEqual(response["answer"], UNVERIFIED_ANSWER)
        diagnostic = "\n".join(captured.output)
        self.assertIn("citation_regex_matched=True", diagnostic)
        self.assertIn("('cccccccc', 7)", diagnostic)
        self.assertIn("('aaaaaaaa', 7)", diagnostic)
        self.assertIn("reason=One or more citations do not match a retrieved document ID and page.", diagnostic)
        self.assertNotIn(generated_answer, diagnostic)

    def test_multi_document_logs_only_citation_like_fragments(self):
        second_id = "b" * 64
        store = FakeStore([
            result(document_id=DOCUMENT_ID, filename="paper.pdf", page_number=7),
            result(document_id=second_id, filename="other.pdf", page_number=8),
        ])
        generated_answer = "Finding details [Page 7] with unrelated trailing prose."

        with self.assertLogs("app.services.rag_service", level="WARNING") as captured:
            response = answer_document_question(
                "Compare the papers.",
                document_ids=[DOCUMENT_ID, second_id],
                embedding_service=self.embedder,
                vector_store=store,
                response_generator=lambda prompt: {"answer": generated_answer},
            )

        self.assertEqual(response["answer"], UNVERIFIED_ANSWER)
        diagnostic = "\n".join(captured.output)
        self.assertIn("expected_format=[ID abcdef12, Page 17]", diagnostic)
        self.assertIn("square_bracketed=['[Page 7]']", diagnostic)
        self.assertNotIn("Finding details", diagnostic)
        self.assertNotIn("unrelated trailing prose", diagnostic)

    def test_missing_document_id_remains_supported_for_general_questions(self):
        response = answer_document_question(
            "What is deep learning?",
            None,
            embedding_service=self.embedder,
            vector_store=self.store,
            response_generator=lambda prompt: {"answer": "General answer."},
        )
        self.assertIsNone(self.store.search_kwargs["document_id"])


if __name__ == "__main__":
    unittest.main()
