"""CPU contract checks for FTM attachment, supervised loss, and serialization."""

import json
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

try:
    import torch
    from torch import nn
except ImportError:
    torch = None
    nn = None

if torch is not None:
    from scripts.research.metrics.supervised_action import action_logits, masked_action_cross_entropy
    from scripts.research.models.ftm import AttachedFTM, FeatureTokenModulation, trainable_parameters
    from scripts.research.models.ftm_checkpoint import load_adapter, save_adapter
    from scripts.research.models.supervised_oft import native_inputs


ROOT = Path(__file__).resolve().parents[2]


if torch is not None:
    class Vision(nn.Module):
        def forward(self, features):
            return features

        def get_num_patches(self):
            return 256

        def get_num_images_in_input(self):
            return 1


    class Policy(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = type("Config", (), {"use_fused_vision_backbone": True})()
            self.vision_backbone = Vision()
            self.projector = nn.Linear(2176, 4, bias=False)
            self.language_model = nn.Linear(4, 1, bias=False)

        def forward(self, features):
            return self.language_model(self.projector(self.vision_backbone(features))).sum()

        def default_forward(self, features):
            return self.forward(features)

        @torch.no_grad()
        def predict_action_batch(self, features):
            return self.forward(features)


class FTMTrainingTests(unittest.TestCase):
    def test_pinned_upstream_action_source_is_unchanged(self):
        evidence = next((ROOT / "outputs/research/R0").glob("r0-1-*/structure.json"))
        record = json.loads(evidence.read_text())
        source = ROOT / "upstream/RLinf" / record["action_source"]
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), record["action_source_sha256"])

    @unittest.skipUnless(torch is not None, "PyTorch is unavailable in the local CPU environment")
    def test_zero_identity_attachment_removal_and_gradients(self):
        model = Policy()
        features = torch.ones(2, 256, 2176)
        original = model(features).detach().clone()
        original_flags = [(parameter, parameter.requires_grad) for parameter in model.parameters()]
        original_modes = [(part, part.training) for part in model.modules()]
        with AttachedFTM(model) as attached:
            self.assertTrue(torch.equal(attached.module(features), features))
            self.assertTrue(torch.equal(model(features), original))
            self.assertEqual(len(trainable_parameters(model)), 2)
            optimizer = torch.optim.SGD(trainable_parameters(model), lr=0.1)
            self.assertEqual({id(p) for group in optimizer.param_groups for p in group["params"]},
                             {id(attached.module.gamma), id(attached.module.beta)})
            model(features).backward()
            self.assertIsNotNone(attached.module.gamma.grad)
            self.assertIsNotNone(attached.module.beta.grad)
            self.assertTrue(any(attached.module.gamma.grad.flatten() != 0))
            self.assertTrue(all(parameter.grad is None for parameter in model.projector.parameters()))
            attached.module.beta.data.fill_(1)
            self.assertFalse(torch.equal(model(features), original))
        self.assertFalse(hasattr(model, "ftm"))
        self.assertFalse(model.vision_backbone._forward_hooks)
        self.assertTrue(torch.equal(model(features), original))
        self.assertTrue(all(parameter.requires_grad == flag for parameter, flag in original_flags))
        self.assertTrue(all(part.training == flag for part, flag in original_modes))

    @unittest.skipUnless(torch is not None, "PyTorch is unavailable in the local CPU environment")
    def test_inference_and_training_entry_points_share_attachment(self):
        model = Policy()
        features = torch.ones(1, 256, 2176)
        original = model.default_forward(features).detach().clone()
        with AttachedFTM(model) as attached:
            attached.module.beta.data.fill_(1)
            training = model.default_forward(features)
            inference = model.predict_action_batch(features)
            self.assertFalse(torch.equal(training, original))
            self.assertTrue(torch.equal(training.detach(), inference))
        self.assertTrue(torch.equal(model.predict_action_batch(features), original))

    @unittest.skipUnless(torch is not None, "PyTorch is unavailable in the local CPU environment")
    def test_native_logit_slice_and_masked_cross_entropy(self):
        full = torch.zeros(1, 440, 32064)
        full[:, 383, 31744] = 5
        full[:, 384, 31744] = -5
        full[:, 439, 31744] = 100  # The native action slice excludes this position.
        selected = action_logits(type("Output", (), {"logits": full})(), prompt_length=128)
        self.assertEqual(tuple(selected.shape), (1, 56, 256))
        self.assertEqual(float(selected[0, 0, 0]), 5)
        self.assertEqual(float(selected[0, 1, 0]), -5)
        targets = torch.full((1, 56), 31744, dtype=torch.long)
        valid = torch.zeros(1, 56, dtype=torch.bool)
        valid[0, 0] = True
        loss = masked_action_cross_entropy(selected, targets, valid)
        expected = torch.nn.functional.cross_entropy(selected[:, :1].transpose(1, 2), targets[:, :1] - 31744)
        torch.testing.assert_close(loss, expected)
        selected.detach()[0, 1:, 0] = 1000
        self.assertTrue(torch.equal(masked_action_cross_entropy(selected, targets, valid), loss))
        with self.assertRaises(ValueError):
            masked_action_cross_entropy(selected, targets, torch.zeros_like(valid))

    @unittest.skipUnless(torch is not None, "PyTorch is unavailable in the local CPU environment")
    def test_training_uses_native_prompt_and_processor(self):
        model = Policy()
        model.max_prompt_length = 128

        class Processor:
            def __call__(self, **kwargs):
                self.arguments = kwargs
                return {"input_ids": torch.ones(1, 128, dtype=torch.long),
                        "attention_mask": torch.ones(1, 128, dtype=torch.bool),
                        "pixel_values": torch.zeros(1, 1, 6, 224, 224)}

        model.input_processor = Processor()
        inputs = native_inputs(model, torch.zeros(1, 256, 256, 3, dtype=torch.uint8),
                               torch.zeros(1, 8), ["Open the drawer"])
        self.assertEqual(model.input_processor.arguments["text"],
                         ["In: What action should the robot take to open the drawer?\nOut: "])
        self.assertEqual(tuple(model.input_processor.arguments["images"]["images"].shape),
                         (1, 1, 3, 256, 256))
        self.assertEqual(tuple(inputs["pixel_values"].shape), (1, 6, 224, 224))

    @unittest.skipUnless(torch is not None, "PyTorch is unavailable in the local CPU environment")
    def test_adapter_only_checkpoint(self):
        module = FeatureTokenModulation()
        module.beta.data[0] = 0.25
        checkpoint = {"repo_id": "RLinf/example", "revision": "pin", "path": "/checkpoint"}
        dataset = {"dataset_name": "libero_goal_no_noops", "source_revision": "revision",
                   "source_files_sha256": "source", "audit_sha256": "audit",
                   "timing_sha256": "timing", "split_sha256": "split", "camera": "nominal"}
        with TemporaryDirectory() as temp:
            path = Path(temp) / "adapter"
            metadata = save_adapter(path, module, checkpoint=checkpoint, dataset=dataset,
                                    stats={"mask": [True] * 6 + [False]}, training={"updates": 1})
            self.assertEqual(set(p.name for p in path.iterdir()), {"adapter.pt", "metadata.json"})
            self.assertEqual(metadata["architecture"]["width"], 2176)
            restored, _ = load_adapter(path, expected_checkpoint=checkpoint)
            self.assertTrue(torch.equal(restored.beta, module.beta))
            with self.assertRaises(ValueError):
                load_adapter(path, expected_checkpoint=dict(checkpoint, revision="other"))


if __name__ == "__main__":
    unittest.main()
