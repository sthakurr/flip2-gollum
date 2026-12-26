"""CPU regression tests for the DeepGP token featurizer, without model downloads."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from gollum.bo.config import apply_cli_overrides, validate_configuration
from gollum.featurization.deep import LLMFeaturizer, token_mutation_pool
from gollum.featurization.references import reference_for
from gollum.featurization.text import get_tokens


class ToyTokenizer:
    def convert_tokens_to_ids(self, letters):
        return [ord(a) for a in letters]

    def __call__(self, texts, return_tensors):
        return {"input_ids": torch.tensor([[1, *self.convert_tokens_to_ids(t), 2] for t in texts])}


class ToyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))

    def forward(self, sequence_tokens=None, sequence_id=None, input_ids=None, attention_mask=None):
        ids = input_ids if input_ids is not None else sequence_tokens
        states = self.scale * ids.float().unsqueeze(-1)
        return SimpleNamespace(embeddings=states, last_hidden_state=states)


def batch(*texts):
    ids = ToyTokenizer()(texts, return_tensors="pt")["input_ids"]
    ids = torch.nn.functional.pad(ids, (0, 3))
    return torch.cat([ids, (ids != 0).long()], dim=-1).double()


def model(name="esmc", pooling="mutation"):
    with patch("gollum.featurization.deep.get_model_and_tokenizer",
               return_value=(ToyEncoder(), ToyTokenizer())), patch.object(LLMFeaturizer, "to"):
        return LLMFeaturizer(model_name=name, input_dim=1, trainable=False,
                             pooling_method=pooling, reference_sequence="ACDE").eval()


class TestReferencePooling(unittest.TestCase):
    def test_mask_excludes_contextual_changes_at_unchanged_sites(self):
        ref = torch.tensor([[[8.], [5.], [3.]]], requires_grad=True)
        x = torch.tensor([[[7.], [9.], [30.]]], requires_grad=True)
        out = token_mutation_pool(x, ref, torch.tensor([[6, 1, 2]]), torch.tensor([[5, 3, 2]]))
        self.assertEqual(out.item(), 3)
        out.sum().backward()
        torch.testing.assert_close(x.grad, torch.tensor([[[1.], [1.], [0.]]]))
        torch.testing.assert_close(ref.grad, -x.grad)

    def test_reference_is_fixed_across_batches_and_acquisition(self):
        for name in ("esmc", "esm2"):
            m = model(name)
            x = batch("ACDE", "CCDE", "CCDF")
            expected = torch.tensor([[0.], [2.], [3.]], dtype=torch.double)
            torch.testing.assert_close(m.get_embeddings(x, batch_size=1), expected)
            torch.testing.assert_close(m(x[2:]), expected[2:])
            design = torch.stack([x[[1, 2]], x[[1, 0]]])
            torch.testing.assert_close(m(design), expected[torch.tensor([[1, 2], [1, 0]])])

    def test_refresh_reference_with_weights(self):
        m = model()
        m.trainable = True
        m.llm.requires_grad_(True)
        x = batch("CCDE", "CCDF")
        m.get_embeddings(x, batch_size=1).sum().backward()
        self.assertEqual(m.llm.scale.grad.item(), 5)
        with torch.no_grad():
            m.llm.scale.fill_(2)
        self.assertEqual(m(x[:1]).item(), 4)

    def test_alignment_and_other_pooling(self):
        m = model()
        with self.assertRaisesRegex(ValueError, "aligned"):
            m(batch("ACD"))
        self.assertEqual(model(pooling="cls")(batch("ACDE")).item(), 1)

    def test_long_assay_is_not_truncated(self):
        from esm.tokenization import get_esmc_model_tokenizers

        tok = get_esmc_model_tokenizers()
        seq = "A" * 518
        packed = get_tokens([seq, seq[:300]], model_name="esmc_600m", batch_size=1, device="cpu")
        self.assertEqual(packed.shape, (2, 1040))
        self.assertEqual(packed[0, 519], tok.eos_token_id)
        self.assertEqual(packed[:, 520:].sum(1).tolist(), [520, 302])

    def test_config_after_override(self):
        cfg = {"data": {"init_args": {"data_path": "other/train.csv",
                       "featurizer": {"init_args": {"representation": "get_tokens"}}}},
               "surrogate_model": {"class_path": "gollum.surrogate_models.gp.DeepGP",
                   "init_args": {"finetuning_model": {"class_path": "gollum.featurization.deep.LLMFeaturizer",
                                  "init_args": {"pooling_method": "mutation"}}}},
               "data_path": "data/flip2/trpB/four_site_combinatorial.csv"}
        validate_configuration(apply_cli_overrides(cfg))
        opts = cfg["surrogate_model"]["init_args"]["finetuning_model"]["init_args"]
        self.assertEqual(opts["reference_sequence"], reference_for("trpB/two_to_many_train.csv"))
        self.assertEqual(reference_for("trpB/four_site_active150_250.csv"), opts["reference_sequence"][149:250])
        with self.assertRaisesRegex(ValueError, "reference_sequence"):
            reference_for("unknown/train.csv")
