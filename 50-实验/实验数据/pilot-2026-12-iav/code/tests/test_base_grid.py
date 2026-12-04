import json
import unittest

from hai.schemas import Annotation, Item
from run_base_grid import original_request_hashes, verify_model


class BaseGridProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.model = "original-model"
        self.item = Item("item-1", "socialtc", "test input", "test", ())
        self.scope = ["annotate", "socialtc", "G", self.item.id, 0, "base"]
        self.digest = sorted(original_request_hashes(self.model, self.item, "guide", self.scope))[0]
        self.record = Annotation(self.item.id, "A", "G", 0, "base", "label", None, None, True, self.digest)

    def test_model_and_repeat_must_match_the_request_ledger(self):
        entry = {"model": self.model, "cache_scope": json.dumps([*self.scope, 0])}
        ledger = {self.digest: entry}
        verify_model(self.record, self.model, ledger)
        with self.assertRaisesRegex(ValueError, "does not bind"):
            verify_model(self.record, "trial-model", ledger)
        wrong_repeat = [*self.scope[:4], 1, *self.scope[5:], 0]
        entry["cache_scope"] = json.dumps(wrong_repeat)
        with self.assertRaisesRegex(ValueError, "invalid request scope"):
            verify_model(self.record, self.model, ledger)

    def test_old_missing_scope_requires_the_original_canonical_request_hash(self):
        ledger = {self.digest: {"model": self.model}}
        verify_model(self.record, self.model, ledger, legacy_source=(self.item, "guide"))
        with self.assertRaisesRegex(ValueError, "missing the annotation scope"):
            verify_model(self.record, self.model, ledger, legacy_source=(self.item, "different guide"))
