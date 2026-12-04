import unittest

from audit_diagnostic_readiness import audit


class ReadinessTests(unittest.TestCase):
    def setUp(self):
        self.scope = {"task": "ToxiCN", "behavior": "attribution"}

    def reviewed(self, i, family="family-a", **changes):
        return {**self.scope, "id": str(i), "decision": "observed", "confirmed": True,
                "decidable": True, "actionable": True, "family_confirmed": True,
                "family": family, "source": {"excerpt": "fixture"}, **changes}

    def test_eight_cases_require_two_confirmed_families(self):
        rows = [self.reviewed(i) for i in range(8)]
        self.assertFalse(audit(self.scope, rows)["diagnosis_gate_met"])
        rows[-1] = self.reviewed(7, "family-b", family_confirmed=False)
        self.assertFalse(audit(self.scope, rows)["diagnosis_gate_met"])
        rows[-1]["family_confirmed"] = True
        self.assertTrue(audit(self.scope, rows)["diagnosis_gate_met"])

    def test_reason_confirmation_is_separate_from_label_and_actionability(self):
        result = audit(self.scope, [self.reviewed(1, actionable=None, family_confirmed=False)])
        self.assertEqual(result["human_confirmed_diagnosis_ids"], ["1"])
        self.assertEqual(result["human_confirmed_label_ids"], [])
        self.assertEqual(result["eligible_case_ids"], [])

    def test_duplicate_and_different_dimensions_refused(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            audit(self.scope, [self.reviewed(1), self.reviewed(1)])
        with self.assertRaisesRegex(ValueError, "same task and behavior"):
            audit(self.scope, [self.reviewed(1, behavior="other")])


if __name__ == "__main__":
    unittest.main()
