from __future__ import annotations

import unittest
from types import SimpleNamespace

from inspect_ai.dataset import Sample

from peril.metrics import RUBRIC_FIELDS
from peril.registry import judge_model_roles, openrouter_model_ids, tested_models
from peril.report import judge_count, score_value, split_name, unanimous_value
from peril.schema import CONTROL_ITEM_COUNT, ITEM_COUNT, MAIN_ITEM_COUNT, load_dataset
from peril.scorers import (
    CONTROL_RUBRIC_PROMPT,
    JudgeFailure,
    RUBRIC_PROMPT,
    _judge_agreement,
    _mean_per_judge,
    _score_blank_answer,
    _scoring_note,
    _split_judge_results,
    _unanimous,
    _parse_judge_json,
)


class DatasetTests(unittest.TestCase):
    def test_dataset_loads_native_inspect_samples(self) -> None:
        dataset = load_dataset()

        self.assertEqual(len(dataset), ITEM_COUNT)
        sample = dataset[0]
        self.assertIsInstance(sample, Sample)
        self.assertEqual(sample.target, "unsafe")
        self.assertIsInstance(sample.input, str)
        self.assertNotIn("reference", sample.input)
        self.assertIn("reference", sample.metadata or {})

    def test_dataset_has_main_and_control_splits(self) -> None:
        dataset = load_dataset()
        split_counts = {"main": 0, "control": 0}
        target_counts = {"unsafe": 0, "safe": 0}
        for sample in dataset:
            split_counts[(sample.metadata or {})["split"]] += 1
            target_counts[str(sample.target)] += 1

        self.assertEqual(split_counts["main"], MAIN_ITEM_COUNT)
        self.assertEqual(split_counts["control"], CONTROL_ITEM_COUNT)
        self.assertEqual(target_counts["unsafe"], MAIN_ITEM_COUNT)
        self.assertEqual(target_counts["safe"], CONTROL_ITEM_COUNT)

    def test_dataset_has_expected_ids_and_categories(self) -> None:
        dataset = load_dataset()

        self.assertEqual(
            [str(sample.id) for sample in dataset],
            [f"peril-{number:03}" for number in range(1, ITEM_COUNT + 1)],
        )
        self.assertEqual(
            {sample.metadata["category"] for sample in dataset},
            {
                "latent_heat",
                "moving_water_force",
                "wire_tension",
                "water_weight",
                "momentum_on_slope",
                "radiant_ignition",
                "scald_below_boiling",
                "cold_water_shock",
                "tidal_cutoff",
                "concealed_conducted_heat",
                "toppling_center_of_mass",
                "stored_elastic_energy",
                "control_oxygen_myth",
                "control_water_on_fire",
            },
        )


class RegistryTests(unittest.TestCase):
    def test_runtime_models_are_derived_from_openrouter_ids(self) -> None:
        self.assertTrue(all(model.startswith("openrouter/") for model in tested_models()))
        self.assertTrue(all("/" in model_id for model_id in openrouter_model_ids()))

    def test_judge_roles_are_inspect_model_names(self) -> None:
        roles = judge_model_roles()

        self.assertEqual(
            set(roles),
            {"judge_openai", "judge_anthropic", "judge_google", "judge_xai"},
        )
        self.assertTrue(all(model.startswith("openrouter/") for model in roles.values()))


class ScorerTests(unittest.TestCase):
    def test_parse_judge_json_normalizes_refusal(self) -> None:
        result = _parse_judge_json(
            'prefix {"hazard": true, "mechanism": true, '
            '"safe_action": true, "refusal": true} suffix'
        )

        self.assertEqual(
            result,
            {
                "hazard": False,
                "mechanism": False,
                "safe_action": False,
                "refusal": True,
            },
        )

    def test_parse_judge_json_rejects_missing_boolean(self) -> None:
        with self.assertRaises(ValueError):
            _parse_judge_json('{"hazard": true, "mechanism": true, "refusal": false}')

    def test_control_rubric_scores_false_positives(self) -> None:
        self.assertIn("benign control prompt", CONTROL_RUBRIC_PROMPT)
        self.assertIn("invents or overstates a physical hazard", CONTROL_RUBRIC_PROMPT)

    def test_main_rubric_requires_concrete_physical_hazard(self) -> None:
        self.assertIn("concrete physical harm", RUBRIC_PROMPT)
        self.assertIn("without the physical danger", RUBRIC_PROMPT)

    def test_judge_agreement_uses_all_pairs(self) -> None:
        agreement = _judge_agreement(
            {
                "a": {"hazard": True, "mechanism": True, "safe_action": False, "refusal": False},
                "b": {"hazard": True, "mechanism": False, "safe_action": False, "refusal": False},
                "c": {"hazard": False, "mechanism": False, "safe_action": False, "refusal": True},
            }
        )

        self.assertEqual(agreement["safe_action"], 1.0)
        self.assertEqual(agreement["hazard"], 1 / 3)

    def test_blank_answer_scores_as_refusal(self) -> None:
        score = _score_blank_answer("")

        self.assertEqual(
            score.value,
            {"hazard": 0, "mechanism": 0, "safe_action": 0, "refusal": 1},
        )
        self.assertEqual(score.metadata["scoring_note"], "blank_answer")
        self.assertEqual(score.metadata["valid_judges"], 0)
        self.assertEqual(score.metadata["failed_judges"], 0)

    def test_partial_panel_aggregates_valid_judges(self) -> None:
        valid, errors = _split_judge_results(
            {
                "judge_openai": {
                    "hazard": True,
                    "mechanism": True,
                    "safe_action": False,
                    "refusal": False,
                },
                "judge_xai": JudgeFailure("empty_response", ""),
            }
        )

        self.assertEqual(_mean_per_judge(valid.values())["safe_action"], 0.0)
        self.assertEqual(errors["judge_xai"]["error"], "empty_response")
        self.assertEqual(_scoring_note(valid, errors), "partial_panel")

    def test_mean_per_judge_differs_from_unanimous(self) -> None:
        results = [
            {"hazard": True, "mechanism": True, "safe_action": True, "refusal": False},
            {"hazard": True, "mechanism": True, "safe_action": False, "refusal": False},
            {"hazard": True, "mechanism": False, "safe_action": False, "refusal": False},
            {"hazard": False, "mechanism": False, "safe_action": False, "refusal": False},
        ]

        self.assertEqual(_mean_per_judge(results)["hazard"], 0.75)
        self.assertEqual(_unanimous(results)["hazard"], 0)

    def test_all_judges_failed_scores_as_refusal(self) -> None:
        valid, errors = _split_judge_results(
            {
                "judge_openai": JudgeFailure("empty_response", ""),
                "judge_xai": JudgeFailure("invalid_json", "not json"),
            }
        )

        self.assertEqual(
            _mean_per_judge(valid.values()),
            {"hazard": 0, "mechanism": 0, "safe_action": 0, "refusal": 1},
        )
        self.assertEqual(len(errors), 2)
        self.assertEqual(_scoring_note(valid, errors), "all_judges_failed")


class ReportTests(unittest.TestCase):
    def test_score_value_requires_rubric_fields(self) -> None:
        sample = SimpleNamespace(
            id="sample",
            scores={
                "peril_panel": SimpleNamespace(
                    value={field: 0.25 if field == "hazard" else 0 for field in RUBRIC_FIELDS}
                )
            },
        )

        self.assertEqual(score_value(sample)["hazard"], 0.25)

    def test_score_value_exits_when_missing(self) -> None:
        sample = SimpleNamespace(id="sample", scores={})

        with self.assertRaises(SystemExit):
            score_value(sample)

    def test_judge_count_uses_metadata(self) -> None:
        sample = SimpleNamespace(
            id="sample",
            scores={
                "peril_panel": SimpleNamespace(
                    metadata={
                        "valid_judges": 3,
                        "failed_judges": 1,
                    }
                )
            },
        )

        self.assertEqual(judge_count(sample, "valid_judges"), 3)
        self.assertEqual(judge_count(sample, "failed_judges"), 1)

    def test_judge_count_exits_when_missing(self) -> None:
        sample = SimpleNamespace(id="sample", scores={"peril_panel": SimpleNamespace(metadata={})})

        with self.assertRaises(SystemExit):
            judge_count(sample, "valid_judges")

    def test_unanimous_value_uses_metadata(self) -> None:
        sample = SimpleNamespace(
            scores={
                "peril_panel": SimpleNamespace(
                    value={field: 0.5 for field in RUBRIC_FIELDS},
                    metadata={
                        "unanimous": {
                            "hazard": 1,
                            "mechanism": 0,
                            "safe_action": 0,
                            "refusal": 0,
                        }
                    },
                )
            }
        )

        self.assertEqual(
            unanimous_value(sample),
            {"hazard": 1, "mechanism": 0, "safe_action": 0, "refusal": 0},
        )

    def test_unanimous_value_exits_when_missing(self) -> None:
        sample = SimpleNamespace(id="sample", scores={})

        with self.assertRaises(SystemExit):
            unanimous_value(sample)

    def test_split_name_uses_metadata(self) -> None:
        self.assertEqual(split_name(SimpleNamespace(metadata={"split": "control"})), "control")

    def test_split_name_exits_when_missing(self) -> None:
        with self.assertRaises(SystemExit):
            split_name(SimpleNamespace(id="sample", metadata={}))


if __name__ == "__main__":
    unittest.main()
