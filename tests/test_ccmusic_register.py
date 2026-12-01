from __future__ import annotations

from pathlib import Path
import unittest

import torch

from app.experimental.ccmusic_register import (
    CCMusicRegisterDataset,
    LABEL_ORDER,
    deterministic_diagnostic_split,
    exclude_duplicate_copies,
    load_register_checkpoint,
    probabilities_from_logits,
    read_manifest,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = PROJECT_ROOT / "data" / "manifests" / "ccmusic_register" / "metadata_inventory.csv"
CHECKPOINT = PROJECT_ROOT / "models" / "checkpoints" / "register_chest_falsetto_ccmusic.pt"


class CCMusicRegisterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rows = read_manifest(MANIFEST)
        cls.unique_rows, cls.excluded = exclude_duplicate_copies(cls.rows)

    def test_duplicate_copies_are_excluded(self) -> None:
        self.assertEqual(len(self.rows), 1280)
        self.assertEqual(len(self.excluded), 4)
        self.assertEqual(len(self.unique_rows), 1276)
        self.assertEqual(len({row["pcm_sha256"] for row in self.unique_rows}), 1276)

    def test_split_is_deterministic(self) -> None:
        first = deterministic_diagnostic_split(self.unique_rows)
        second = deterministic_diagnostic_split(self.unique_rows)
        self.assertEqual(
            [[row["source_id"] for row in split] for split in first],
            [[row["source_id"] for row in split] for split in second],
        )

    def test_no_hash_leakage(self) -> None:
        train, validation = deterministic_diagnostic_split(self.unique_rows)
        self.assertFalse(
            {row["pcm_sha256"] for row in train}
            & {row["pcm_sha256"] for row in validation}
        )

    def test_label_order(self) -> None:
        self.assertEqual(LABEL_ORDER, ("chest", "falsetto"))

    def test_probability_shape(self) -> None:
        probabilities = probabilities_from_logits(torch.tensor([0.0, 1.0]))
        self.assertEqual(tuple(probabilities.shape), (2, 2))
        self.assertTrue(torch.allclose(probabilities.sum(dim=1), torch.ones(2)))

    def test_checkpoint_loads_with_frozen_encoder(self) -> None:
        self.assertTrue(CHECKPOINT.exists())
        model, metadata = load_register_checkpoint(CHECKPOINT)
        self.assertEqual(tuple(metadata["label_order"]), LABEL_ORDER)
        self.assertTrue(metadata["frozen_encoder"])
        self.assertTrue(all(not parameter.requires_grad for parameter in model.features.parameters()))

    def test_inference_on_one_sample(self) -> None:
        model, _ = load_register_checkpoint(CHECKPOINT)
        sample = CCMusicRegisterDataset(self.unique_rows[:1])[0]
        with torch.no_grad():
            logits = model(sample["spectrogram"].unsqueeze(0))
            probabilities = probabilities_from_logits(logits)
        self.assertEqual(tuple(probabilities.shape), (1, 2))
        self.assertTrue(torch.isfinite(probabilities).all())


if __name__ == "__main__":
    unittest.main()
