import itertools
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import Dataset

from scripts.diffusion import create_diffusion
from scripts.innovations import (
    CoherentTailAggregator,
    ChannelCooperativeGeometryLoss,
    InnovationSettings,
    ShapleyCalibratedCooperativeChannelScorer,
    aggregate_spatial_score,
    create_cta_aggregator,
    parse_innovations,
)


class InnovationSettingsTest(unittest.TestCase):
    def test_parse_master_and_subset_switches(self):
        self.assertEqual(parse_innovations("all"), {"shapley", "cta"})
        self.assertEqual(parse_innovations("none"), set())
        self.assertEqual(parse_innovations("sccs"), {"shapley"})
        self.assertEqual(parse_innovations("cta"), {"cta"})

    def test_settings_expose_canonical_spec(self):
        settings = InnovationSettings.from_spec("cta,sccs")
        self.assertEqual(settings.spec, "shapley,cta")


class ChannelCooperativeGeometryLossTest(unittest.TestCase):
    def test_identical_geometry_has_zero_loss(self):
        reference = torch.randn(2, 4, 3, 3)
        loss_fn = ChannelCooperativeGeometryLoss(loss_weight=0.1)

        loss = loss_fn(reference, reference.clone(), torch.ones(2))
        torch.testing.assert_close(loss, torch.zeros_like(loss), atol=1e-7, rtol=0)

    def test_channel_affine_changes_preserve_geometry(self):
        reference = torch.randn(2, 4, 3, 3)
        scales = torch.tensor([1.5, 0.5, 2.0, 0.8]).view(1, 4, 1, 1)
        offsets = torch.tensor([2.0, -1.0, 0.5, 3.0]).view(1, 4, 1, 1)
        reconstruction = reference * scales + offsets
        loss_fn = ChannelCooperativeGeometryLoss(loss_weight=1.0)

        loss = loss_fn(reference, reconstruction, torch.ones(2))
        torch.testing.assert_close(loss, torch.zeros_like(loss), atol=1e-6, rtol=0)

    def test_signal_gate_and_gradient_are_finite(self):
        generator = torch.Generator().manual_seed(31)
        reference = torch.randn(2, 4, 3, 3, generator=generator)
        reconstruction = torch.randn(
            2, 4, 3, 3, generator=generator, requires_grad=True
        )
        loss_fn = ChannelCooperativeGeometryLoss(loss_weight=0.2)

        gated_off = loss_fn(reference, reconstruction, torch.zeros(2))
        torch.testing.assert_close(gated_off, torch.zeros_like(gated_off))

        gated_on = loss_fn(reference, reconstruction, torch.ones(2))
        self.assertTrue(torch.all(gated_on > 0))
        gated_on.mean().backward()
        self.assertIsNotNone(reconstruction.grad)
        self.assertTrue(torch.isfinite(reconstruction.grad).all())

    def test_diffusion_training_loss_switch_adds_ccg_only_when_enabled(self):
        class TinyNoisePredictor(nn.Module):
            def __init__(self):
                super().__init__()
                self.projection = nn.Conv2d(4, 4, kernel_size=1, bias=False)

            def forward(self, x, timesteps, **kwargs):
                return self.projection(x)

        diffusion = create_diffusion(timestep_respacing="")
        model = TinyNoisePredictor()
        x_start = torch.randn(2, 4, 3, 3)
        noise = torch.randn_like(x_start)
        timesteps = torch.tensor([10, 200], dtype=torch.long)

        baseline = diffusion.training_losses(
            model,
            x_start,
            timesteps,
            noise=noise,
        )
        self.assertNotIn("ccg", baseline)
        torch.testing.assert_close(baseline["loss"], baseline["mse"])

        with_ccg = diffusion.training_losses(
            model,
            x_start,
            timesteps,
            noise=noise,
            geometry_loss=ChannelCooperativeGeometryLoss(loss_weight=0.1),
        )
        self.assertIn("ccg", with_ccg)
        torch.testing.assert_close(
            with_ccg["loss"],
            with_ccg["mse"] + with_ccg["ccg"],
        )
        with_ccg["loss"].mean().backward()
        self.assertTrue(torch.isfinite(model.projection.weight.grad).all())


class AnomalyScoringTest(unittest.TestCase):
    def test_shapley_scores_reference_mean_as_zero(self):
        reference = torch.zeros(4, 3, 2, 2)
        scorer = ShapleyCalibratedCooperativeChannelScorer(reference)
        score = scorer.score(torch.zeros(2, 3, 2, 2))
        torch.testing.assert_close(score, torch.zeros_like(score))

    def test_shapley_detects_shift_from_normal_reference(self):
        reference = torch.zeros(4, 1, 3, 2, 2)
        scorer = ShapleyCalibratedCooperativeChannelScorer(reference)
        score = scorer.score(torch.ones(2, 1, 3, 2, 2))
        self.assertTrue(torch.all(score > 0))

    def test_exact_shapley_values_sum_to_full_coalition_energy(self):
        generator = torch.Generator().manual_seed(7)
        reference = torch.randn(8, 1, 3, 2, 2, generator=generator)
        test = torch.randn(2, 1, 3, 2, 2, generator=generator)
        scorer = ShapleyCalibratedCooperativeChannelScorer(
            reference,
            positive_only=False,
        )

        contributions = scorer.channel_contributions(test)
        full_energy = contributions.sum(dim=2).clamp_min(0.0)
        torch.testing.assert_close(scorer.score(test).square(), full_energy[:, 0])

    def test_closed_form_matches_shapley_permutation_definition(self):
        generator = torch.Generator().manual_seed(19)
        reference = torch.randn(12, 3, 1, 1, generator=generator)
        test = torch.randn(1, 3, 1, 1, generator=generator)
        scorer = ShapleyCalibratedCooperativeChannelScorer(reference)

        centered = test[0, :, 0, 0] - scorer.normal_mean[0]
        precision = scorer.normal_precision[0]
        permutation_values = torch.zeros(3)
        for permutation in itertools.permutations(range(3)):
            coalition = []
            previous_value = torch.tensor(0.0)
            for channel in permutation:
                coalition.append(channel)
                indices = torch.tensor(coalition)
                coalition_latent = centered[indices]
                coalition_precision = precision[indices][:, indices]
                current_value = coalition_latent @ coalition_precision @ coalition_latent
                permutation_values[channel] += current_value - previous_value
                previous_value = current_value
        permutation_values /= math.factorial(3)

        closed_form = scorer.channel_contributions(test)[0, 0, :, 0, 0]
        torch.testing.assert_close(closed_form, permutation_values)

    def test_channel_weights_are_nonnegative_and_normalized(self):
        generator = torch.Generator().manual_seed(11)
        reference = torch.randn(8, 1, 4, 2, 2, generator=generator)
        test = torch.randn(2, 1, 4, 2, 2, generator=generator) + 1.0
        scorer = ShapleyCalibratedCooperativeChannelScorer(reference)

        weights = scorer.channel_weights(test)
        self.assertTrue(torch.all(weights >= 0))
        torch.testing.assert_close(weights.sum(), torch.tensor(1.0))


class CoherentTailAggregationTest(unittest.TestCase):
    def setUp(self):
        self.aggregator = CoherentTailAggregator(
            tail_ratio=0.25,
            coherence_weight=1.0,
            global_weight=1.0,
            connectivity=4,
            expected_size=(4, 4),
        )

    def test_contiguous_tail_scores_higher_than_scattered_tail(self):
        contiguous = torch.zeros(1, 4, 4)
        contiguous[:, 1:3, 1:3] = 10.0

        scattered = torch.zeros(1, 4, 4)
        scattered[:, 0, 0] = 10.0
        scattered[:, 0, 3] = 10.0
        scattered[:, 3, 0] = 10.0
        scattered[:, 3, 3] = 10.0

        contiguous_result = self.aggregator.analyze(contiguous)
        scattered_result = self.aggregator.analyze(scattered)

        torch.testing.assert_close(
            contiguous_result.global_mean,
            torch.tensor([2.5]),
        )
        torch.testing.assert_close(
            contiguous_result.tail_mean,
            torch.tensor([10.0]),
        )
        torch.testing.assert_close(
            contiguous_result.background_mean,
            torch.tensor([0.0]),
        )
        torch.testing.assert_close(
            contiguous_result.raw_coherence,
            torch.tensor([0.5]),
        )
        torch.testing.assert_close(
            contiguous_result.coherence,
            torch.tensor([0.375]),
        )
        torch.testing.assert_close(
            scattered_result.raw_coherence,
            torch.tensor([0.0]),
        )
        torch.testing.assert_close(scattered_result.coherence, torch.tensor([0.0]))
        self.assertGreater(
            contiguous_result.score.item(),
            scattered_result.score.item(),
        )

    def test_uniform_map_uses_only_resolution_invariant_global_mean(self):
        uniform_map = torch.full((2, 4, 4), 3.0)
        result = self.aggregator.analyze(uniform_map)

        torch.testing.assert_close(result.tail_contrast, torch.zeros(2))
        torch.testing.assert_close(result.score, torch.full((2,), 3.0))

    def test_score_scales_linearly_with_anomaly_map_units(self):
        anomaly_map = torch.zeros(1, 4, 4)
        anomaly_map[:, 1:3, 1:3] = 4.0

        original_score = self.aggregator.score(anomaly_map)
        scaled_score = self.aggregator.score(anomaly_map * 3.0)
        torch.testing.assert_close(scaled_score, original_score * 3.0)

    def test_project_default_avoids_duplicating_global_nll_evidence(self):
        settings = InnovationSettings.from_spec("cta")
        aggregator = create_cta_aggregator(settings, expected_size=(4, 4))

        uniform_map = torch.full((1, 4, 4), 3.0)
        torch.testing.assert_close(aggregator.score(uniform_map), torch.zeros(1))

    def test_default_aggregator_rejects_upsampled_map(self):
        aggregator = CoherentTailAggregator()

        with self.assertRaisesRegex(ValueError, "插值前的原生热力图"):
            aggregator.score(torch.zeros(1, 256, 256))

    def test_switch_routes_between_baseline_and_cta(self):
        anomaly_map = torch.zeros(1, 4, 4)
        anomaly_map[:, 1:3, 1:3] = 10.0

        baseline_settings = InnovationSettings.from_spec("none")
        baseline_score = aggregate_spatial_score(anomaly_map, baseline_settings)
        torch.testing.assert_close(baseline_score, torch.tensor([10.0]))

        cta_settings = InnovationSettings.from_spec(
            "cta",
            cta_tail_ratio=0.25,
            cta_coherence_weight=1.0,
            cta_global_weight=1.0,
            cta_connectivity=4,
        )
        cta_aggregator = create_cta_aggregator(
            cta_settings,
            expected_size=(4, 4),
        )
        cta_score = aggregate_spatial_score(
            anomaly_map,
            cta_settings,
            cta_aggregator=cta_aggregator,
        )
        torch.testing.assert_close(cta_score, torch.tensor([16.25]))


class InnovationEvaluationIntegrationTest(unittest.TestCase):
    def test_shapley_reference_uses_training_split_only(self):
        from scripts.evaluation import _fit_shapley_reference_scorer

        class TinyNormalTrainDataset(Dataset):
            category = "demo"

            def __len__(self):
                return 3

            def __getitem__(self, index):
                return {
                    "samples": torch.full((3, 4, 4), float(index)),
                    "clslabels": 0,
                }

        class TinyBackbone(nn.Module):
            def forward(self, images):
                features = images.mean(dim=1, keepdim=True).repeat(1, 3, 1, 1)
                return features, None

        class TinyDenoiser:
            def ddim_reverse_sample(self, features, start_t, labels, eta=0.0):
                self.assert_batch = (features.shape[0], start_t.shape[0], labels.shape[0])
                return features

        config = {
            "data": {
                "dataset_name": "demo_all",
                "data_root": "unused",
                "train": False,
                "img_size": 4,
                "transform_type": "imagenet",
                "batch_size": 2,
                "num_workers": 0,
                "normal_only": True,
            }
        }
        args = SimpleNamespace(
            batch_size=2,
            shapley_reference_samples=2,
        )
        settings = InnovationSettings.from_spec("shapley")
        denoiser = TinyDenoiser()

        with patch(
            "scripts.evaluation.build_dataset",
            return_value=TinyNormalTrainDataset(),
        ) as build_dataset_mock:
            scorer = _fit_shapley_reference_scorer(
                denoiser,
                TinyBackbone(),
                config,
                "demo",
                torch.device("cpu"),
                settings,
                args,
            )

        build_kwargs = build_dataset_mock.call_args.kwargs
        self.assertTrue(build_kwargs["train"])
        self.assertEqual(build_kwargs["dataset_name"], "demo")
        self.assertEqual(build_kwargs["category"], "demo")
        self.assertNotIn("normal_only", build_kwargs)
        self.assertEqual(denoiser.assert_batch, (2, 2, 2))
        self.assertTrue(scorer.is_fitted)


if __name__ == "__main__":
    unittest.main()
