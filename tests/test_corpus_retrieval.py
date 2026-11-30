import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from trial_mvp.retrieval import retrieve_corpus_evidence, profile_to_retrieval_query


class CorpusRetrievalTests(unittest.TestCase):
    def test_retrieves_across_distinct_trials_with_source_citations(self):
        rows = [
            {"chunk_id": "NCT1-C1", "nct_id": "NCT1", "trial_title": "Diabetes study",
             "trial_url": "https://clinicaltrials.gov/study/NCT1", "source_field": "eligibility_criteria",
             "text": "Adults aged 18 to 65 with type 2 diabetes. Excludes pregnancy."},
            {"chunk_id": "NCT2-C1", "nct_id": "NCT2", "trial_title": "Hypertension study",
             "trial_url": "https://clinicaltrials.gov/study/NCT2", "source_field": "eligibility_criteria",
             "text": "Adults with hypertension and chronic kidney disease."},
            {"chunk_id": "NCT3-C1", "nct_id": "NCT3", "trial_title": "Depression study",
             "trial_url": "https://clinicaltrials.gov/study/NCT3", "source_field": "eligibility_criteria",
             "text": "Adults with major depressive disorder."},
        ]
        with tempfile.TemporaryDirectory() as raw_folder:
            folder = str(Path(raw_folder).resolve())
            path = Path(folder) / "rag_chunks.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
            mocked = [{"citation": {"nct_id": "NCT1", "url": "https://clinicaltrials.gov/study/NCT1", "title": "Diabetes study", "field": "eligibility_criteria"},
                       "quote": rows[0]["text"], "grounded": True, "retrieval_score": 0.88}]
            with patch("trial_mvp.retrieval.query_vector_index", return_value=mocked) as query_mock:
                results = retrieve_corpus_evidence("type 2 diabetes pregnancy", folder, top_k=2, chunks_per_trial=1)
                query_mock.assert_called_once_with("type 2 diabetes pregnancy", top_k=2, chunks_per_trial=1, chroma_path=Path(folder) / "chroma_db")
        self.assertTrue(results)
        self.assertEqual(results[0]["citation"]["nct_id"], "NCT1")
        self.assertIn("clinicaltrials.gov/study/NCT1", results[0]["citation"]["url"])
        self.assertTrue(results[0]["grounded"])

    def test_profile_query_includes_condition_and_flags(self):
        query = profile_to_retrieval_query({"age": 55, "sex": "FEMALE", "conditions": ["type 2 diabetes"], "kidney_disease": True})
        self.assertIn("55", query)
        self.assertIn("type 2 diabetes", query)
        self.assertIn("kidney disease", query)


if __name__ == "__main__":
    unittest.main()
