"""Tests for question-aware lexical reranking over semantic candidates."""

import unittest
from types import SimpleNamespace

from app.services.reranking_service import rerank_candidates


class CandidateRerankingTests(unittest.TestCase):
    def test_direct_text_evidence_outranks_a_loose_semantic_match(self):
        candidates = [
            SimpleNamespace(
                text="The lesion-wise evaluation used samples from the testing process.",
                section_name="Results and discussion",
            ),
            SimpleNamespace(
                text="The study uses the HAM10000 dataset for training and evaluation.",
                section_name="Dataset description",
            ),
            SimpleNamespace(
                text="This passage discusses neural network evaluation outcomes.",
                section_name="Discussion",
            ),
        ]

        ranked = rerank_candidates("Which dataset was used?", candidates)

        self.assertEqual(ranked[0].candidate_index, 1)
        self.assertGreater(ranked[0].score, ranked[1].score)

    def test_section_name_contributes_as_context(self):
        candidates = [
            SimpleNamespace(text="This section describes image handling.", section_name="Discussion"),
            SimpleNamespace(text="Details of image handling are explained.", section_name="Preprocessing"),
        ]

        ranked = rerank_candidates("What preprocessing was applied?", candidates)

        self.assertEqual(ranked[0].candidate_index, 1)

    def test_empty_candidates_return_empty_ranking(self):
        self.assertEqual(rerank_candidates("question", []), [])

    def test_no_lexical_terms_preserves_candidate_order_with_zero_scores(self):
        candidates = [
            SimpleNamespace(text="", section_name=None),
            SimpleNamespace(text="", section_name=None),
        ]

        ranked = rerank_candidates("what is it", candidates)

        self.assertEqual([item.candidate_index for item in ranked], [0, 1])
        self.assertEqual([item.score for item in ranked], [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
