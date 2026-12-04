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

    def _capture_prompt(self, *, conversation_history=None):
        captured = {}
        store = FakeStore([
            result(
                text="Previous studies used Inception-V3 and ResNet-50 for classification.",
                section_name="Literature Review",
            )
        ])

        def generate(prompt):
            captured["prompt"] = prompt
            return {"answer": "The excerpt discusses previous studies [Page 7]."}

        answer_document_question(
            "How are CNN methods used here?",
            DOCUMENT_ID,
            conversation_history=conversation_history,
            embedding_service=self.embedder,
            vector_store=store,
            response_generator=generate,
        )
        return captured["prompt"]

    def test_literature_review_methods_are_marked_as_prior_work(self):
        prompt = self._capture_prompt()

        self.assertIn("section='Literature Review'", prompt)
        self.assertIn("Previous studies used Inception-V3 and ResNet-50", prompt)
        self.assertIn(
            "When retrieved evidence comes only from the Literature Review, identify the described approaches as methods reported in previous studies",
            prompt,
        )
        self.assertIn("do not present them as methods used by the current paper's authors", prompt)

    def test_prompt_separates_current_methodology_from_previous_studies(self):
        prompt = self._capture_prompt()

        self.assertIn(
            "Distinguish the current paper's own proposed methodology, implemented methods, experiments, and results",
            prompt,
        )
        self.assertIn("from approaches described in its Literature Review", prompt)
        self.assertIn(
            "unless the excerpts explicitly establish that the current authors adopted or implemented them in this paper",
            prompt,
        )

    def test_prompt_requires_uncertainty_when_implementation_is_not_established(self):
        prompt = self._capture_prompt()

        self.assertIn(
            "the available excerpts are insufficient to confirm it", prompt
        )
        self.assertIn(
            "Do not infer implementation from background discussion, citations, or a method's appearance in the Literature Review",
            prompt,
        )

    def test_methodology_guidance_preserves_conversation_history_rules(self):
        prompt = self._capture_prompt(
            conversation_history=[
                {"role": "user", "content": "Summarize the study."},
                {"role": "assistant", "content": "It evaluates a classifier."},
            ]
        )

        self.assertIn("Conversation history (oldest to newest; context only, not evidence)", prompt)
        self.assertIn(
            "Use these messages only to understand follow-up wording and references in the current question",
            prompt,
        )
        self.assertIn("Do not use conversation history as factual evidence", prompt)

    def test_follow_up_prioritizes_the_previously_discussed_paper(self):
        prompt = self._capture_prompt(
            conversation_history=[
                {"role": "user", "content": "Let's discuss Paper A."},
                {"role": "assistant", "content": "Paper A is the study in paper.pdf."},
            ]
        )

        self.assertIn(
            "use conversation history only to identify which paper or document is being discussed",
            prompt,
        )
        self.assertIn(
            "prioritize retrieved excerpts from that document", prompt
        )

    def test_prompt_prevents_mixing_papers_and_supports_explicit_comparison(self):
        prompt = self._capture_prompt()

        self.assertIn("Do not silently combine claims from different papers", prompt)
        self.assertIn(
            "If multiple retrieved documents are plausible referents for an ambiguous follow-up, ask the user which paper they mean",
            prompt,
        )
        self.assertIn(
            "If the user explicitly requests a cross-paper comparison, use evidence from all relevant documents",
            prompt,
        )
        self.assertIn("clearly identify each paper's claims and citations", prompt)

    def test_prompt_separates_explicit_evidence_from_inference_and_gaps(self):
        prompt = self._capture_prompt()

        self.assertIn(
            "Separate the answer into what the retrieved excerpts explicitly state, any reasonable interpretation, and what they do not establish",
            prompt,
        )
        self.assertIn(
            "never phrase an inference as a documented fact", prompt
        )

    def test_prompt_requires_unspecified_integration_details_when_not_in_evidence(self):
        prompt = self._capture_prompt()

        self.assertIn(
            "Do not invent connections between models or components, data flow, architecture integration, or experimental procedures",
            prompt,
        )
        self.assertIn(
            "explicitly state that the integration details are unspecified", prompt
        )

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

    def test_follow_up_history_is_prompt_context_separate_from_pdf_evidence(self):
        history = [
            {"role": "user", "content": "Summarize the study."},
            {"role": "assistant", "content": "The study evaluates a model."},
        ]
        captured = {}

        def generate(prompt):
            captured["prompt"] = prompt
            return {"answer": "The excerpt reports these limits [Page 7]."}

        response = answer_document_question(
            "What are its limitations?",
            DOCUMENT_ID,
            conversation_history=history,
            embedding_service=self.embedder,
            vector_store=self.store,
            response_generator=generate,
        )

        prompt = captured["prompt"]
        self.assertIn("What are its limitations?", prompt)
        self.assertIn("Conversation history (oldest to newest; context only, not evidence)", prompt)
        self.assertIn("Use these messages only to understand follow-up wording and references", prompt)
        self.assertIn("[user] Summarize the study.\n[assistant] The study evaluates a model.", prompt)
        self.assertIn("Retrieved excerpts:\n[SOURCE chunk=4 page=7 section='Results']", prompt)
        self.assertIn("The proposed model achieved 99.85% accuracy", prompt)
        self.assertEqual(response["answer"], "The excerpt reports these limits [Page 7].")

    def test_history_is_rendered_in_the_order_received(self):
        captured = {}

        def generate(prompt):
            captured["prompt"] = prompt
            return {"answer": "Supported answer [Page 7]."}

        answer_document_question(
            "Follow up",
            DOCUMENT_ID,
            conversation_history=[
                {"role": "user", "content": "First message."},
                {"role": "assistant", "content": "Second message."},
                {"role": "user", "content": "Third message."},
            ],
            embedding_service=self.embedder,
            vector_store=self.store,
            response_generator=generate,
        )

        prompt = captured["prompt"]
        self.assertLess(prompt.index("First message."), prompt.index("Second message."))
        self.assertLess(prompt.index("Second message."), prompt.index("Third message."))
        self.assertLess(prompt.index("Third message."), prompt.index("Retrieved excerpts:"))

    def test_no_history_preserves_prompt_without_history_section(self):
        captured = {}

        def generate(prompt):
            captured["prompt"] = prompt
            return {"answer": "Supported answer [Page 7]."}

        answer_document_question(
            "What was found?",
            DOCUMENT_ID,
            embedding_service=self.embedder,
            vector_store=self.store,
            response_generator=generate,
        )

        prompt = captured["prompt"]
        self.assertNotIn("Conversation history", prompt)
        self.assertIn("Question:\nWhat was found?\n\nRetrieved excerpts:", prompt)

    def test_history_does_not_bypass_page_citation_validation(self):
        response = answer_document_question(
            "What are its limitations?",
            DOCUMENT_ID,
            conversation_history=[
                {"role": "assistant", "content": "The paper studies a model."}
            ],
            embedding_service=self.embedder,
            vector_store=self.store,
            response_generator=lambda prompt: {
                "answer": "The paper reports a limitation [Page 99]."
            },
        )

        self.assertEqual(response["answer"], UNVERIFIED_ANSWER)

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
