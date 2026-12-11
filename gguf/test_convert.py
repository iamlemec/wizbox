"""Check the exported linear head against PyTorch arithmetic."""
import json
from types import SimpleNamespace
import unittest

import torch

from convert import linear_head_payload


class LinearHeadTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = SimpleNamespace(cls_token_id=1, sep_token_id=2)
        self.state = {"head.weight": torch.tensor([[0.25, -0.75, 1.25]]), "head.bias": torch.tensor([0.125])}

    def test_json_preserves_fp32_weights_and_logits(self):
        head = json.loads(json.dumps(linear_head_payload({"max_length": 512}, self.state, self.tokenizer, {})))
        embedding = [2.0, -3.0, 0.125]
        actual = sum(a * b for a, b in zip(head["weights"], embedding)) + head["bias"]
        expected = torch.nn.functional.linear(torch.tensor(embedding), self.state["head.weight"], self.state["head.bias"]).item()
        self.assertEqual(actual, expected)
        self.assertEqual(head["special_tokens"], {"cls": 1, "sep": 2})
        self.assertFalse(head["normalize_embeddings"])


if __name__ == "__main__":
    unittest.main()
