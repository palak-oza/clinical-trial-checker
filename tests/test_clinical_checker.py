"""Offline tests for extraction, guarded decisions and verdict gating (no network, no Gemini)."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError

from trial_mvp import clinical_checker, eligibility_extractor
from trial_mvp.clinical_checker import check_claim_trials, check_profile, check_profile_fields, claim_traits
from trial_mvp.clinical_models import ApplicabilityDecision, EvidenceStatus, GroupEvidence
from trial_mvp.eligibility_extractor import extract_eligibility
from trial_mvp.evaluation_harness import run_guard_red_team
from trial_mvp.gemini_baseline import code_verdict, trial_verdict

CRITERIA = """Inclusion Criteria:
* Adults with type 2 diabetes.
* Normal kidney function is required.

Exclusion Criteria:
* Pregnant or breastfeeding women.
* Severe hepatic impairment."""
TRIAL = {"nct_id": "NCT00000001", "minimum_age": "18 Years", "maximum_age": "65 Years",
         "sex": "ALL", "eligibility_criteria": CRITERIA, "title": "Test trial",
         "url": "https://clinicaltrials.gov/study/NCT00000001"}


class OfflineCase(unittest.TestCase):
    """Redirect caches to a temp folder and disable the Gemini fallback."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        tmp = Path(self._tmp.name)
        self._patches = [
            patch.object(clinical_checker, "CACHE_PATH", tmp / "applicability.sqlite3"),
            patch.object(eligibility_extractor, "CACHE_PATH", tmp / "eligibility.sqlite3"),
            patch.object(eligibility_extractor, "_gemini_classify_ambiguous", lambda _: {}),
        ]
        for p in self._patches:
            p.start()

    def tearDown(self):
        for p in reversed(self._patches):
            p.stop()
        self._tmp.cleanup()


class ExtractionTests(OfflineCase):
    def test_section_headings_drive_status(self):
        extraction = extract_eligibility(TRIAL)
        self.assertEqual(extraction.pregnancy.status, EvidenceStatus.EXCLUDED)
        self.assertEqual(extraction.breastfeeding.status, EvidenceStatus.EXCLUDED)
        self.assertEqual(extraction.kidney_impairment.status, EvidenceStatus.EXCLUDED)
        self.assertEqual(extraction.liver_impairment.status, EvidenceStatus.EXCLUDED)
        for group in ("pregnancy", "breastfeeding", "kidney_impairment", "liver_impairment"):
            self.assertIn(getattr(extraction, group).quote, CRITERIA)

    def test_red_team_cases_all_pass(self):
        result = run_guard_red_team()
        failed = [row["case"] for row in result["cases"] if not row["passed"]]
        self.assertEqual(failed, [])

    def test_quote_guard_rejects_missing_quote(self):
        with self.assertRaises(ValidationError):
            GroupEvidence(status=EvidenceStatus.EXCLUDED, quote=None)
        with self.assertRaises(ValidationError):
            ApplicabilityDecision(status="excluded", refused=False, reason="x",
                                  supporting_quote="not in source", source_texts=["other text"])


class DecisionTests(OfflineCase):
    def test_age_outside_range(self):
        self.assertEqual(check_profile({"age": 70}, TRIAL)["status"], "outside_range")
        self.assertEqual(check_profile({"age": 40}, TRIAL)["status"], "supported")

    def test_profile_fields_summary(self):
        result = check_profile_fields({"age": 40, "sex": "FEMALE", "pregnancy": True,
                                       "breastfeeding": False}, TRIAL)
        self.assertEqual(result["status"], "excluded")
        by_field = {c["field"]: c["status"] for c in result["checks"]}
        self.assertEqual(by_field["Breastfeeding"], "not_applicable")
        self.assertEqual(by_field["Kidney impairment"], "not_checked")

    def test_new_groups(self):
        trial = {**TRIAL, "eligibility_criteria": (
            "Exclusion Criteria:\n* Known allergy to penicillin.\n* Known HIV infection.\n"
            "* Malignancy within the past 5 years.")}
        extraction = extract_eligibility(trial)
        self.assertEqual(extraction.allergy.status, EvidenceStatus.CONDITIONAL)
        self.assertEqual(extraction.immunocompromised.status, EvidenceStatus.EXCLUDED)
        self.assertEqual(extraction.cancer.status, EvidenceStatus.CONDITIONAL)
        self.assertEqual(check_profile({"immunocompromised": True}, trial)["status"], "excluded")
        allergy = check_profile({"allergy": True}, trial)
        self.assertEqual(allergy["status"], "not_stated")
        self.assertIn("specific allergens", allergy["reason"])
        # The original trial says nothing about these groups.
        self.assertEqual(check_profile({"cancer": True}, TRIAL)["status"], "not_stated")

    def test_cache_key_distinguishes_new_traits(self):
        # A profile naming only a new group must not reuse the empty-profile decision.
        empty = check_profile({}, TRIAL)
        cancer = check_profile({"cancer": True}, TRIAL)
        self.assertNotEqual(empty["reason"], cancer["reason"])

    def test_empty_profile_refuses(self):
        result = check_profile_fields({}, TRIAL)
        self.assertEqual(result["status"], "not_stated")
        self.assertTrue(result["refused"])

    def test_claim_traits(self):
        self.assertEqual(claim_traits("Trials include pregnant women"), ["pregnancy"])
        self.assertEqual(claim_traits("renal and hepatic patients"), ["kidney_impairment", "liver_impairment"])
        self.assertEqual(claim_traits("Trials include people with HIV"), ["immunocompromised"])
        self.assertEqual(claim_traits("penicillin allergy"), ["allergy"])
        self.assertEqual(claim_traits("Trials include older adults"), [])

    def test_check_claim_trials_attaches_checks(self):
        evidence = [{"citation": {"nct_id": TRIAL["nct_id"]}, "quote": "x", "retrieval_score": 0.5}] * 2
        checked = check_claim_trials("pregnant women", evidence, [TRIAL])
        self.assertEqual(len(checked), 2)
        self.assertEqual(checked[0]["applicability_checks"][0]["status"], "excluded")
        with self.assertRaises(ValueError):
            check_claim_trials("older adults", evidence, [TRIAL])


class VerdictTests(unittest.TestCase):
    def test_trial_verdict(self):
        self.assertEqual(trial_verdict([{"status": "supported"}]), "Supported")
        self.assertEqual(trial_verdict([{"status": "excluded"}]), "Contradicted")
        self.assertEqual(trial_verdict([{"status": "supported"}, {"status": "excluded"}]), "Mixed evidence")
        self.assertEqual(trial_verdict([{"status": "not_stated"}]), "Insufficient evidence")
        self.assertEqual(trial_verdict([]), "Insufficient evidence")

    def test_code_verdict_overall(self):
        def item(nct, status):
            return {"citation": {"nct_id": nct}, "applicability_checks": [{"status": status}]}
        self.assertEqual(code_verdict([item("A", "excluded"), item("B", "excluded")])["overall_verdict"], "Contradicted")
        self.assertEqual(code_verdict([item("A", "excluded"), item("B", "not_stated")])["overall_verdict"], "Mixed evidence")
        self.assertEqual(code_verdict([item("A", "not_stated")])["overall_verdict"], "Insufficient evidence")
        result = code_verdict([item("A", "supported"), item("A", "supported")])
        self.assertEqual(result["overall_verdict"], "Supported")
        self.assertEqual(result["trial_counts"]["Supported"], 1)


if __name__ == "__main__":
    unittest.main()
