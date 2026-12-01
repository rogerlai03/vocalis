from app.build_multidataset_technique_manifests import (
    evenly_spaced_starts,
    labels_for_gtsinger_window,
)
from app.technique_taxonomy import (
    LABEL_TO_INDEX,
    TECHNIQUE_LABELS,
    encode_partial_labels,
    normalize_label,
)
from app.train_multidataset_technique import masked_bce_loss
from app.analyze_project_techniques import map_windows_to_notes

import torch


def test_shared_taxonomy_has_stable_unique_indices() -> None:
    assert len(TECHNIQUE_LABELS) == 9
    assert len(LABEL_TO_INDEX) == len(TECHNIQUE_LABELS)
    assert list(LABEL_TO_INDEX.values()) == list(range(9))
    assert normalize_label("straight") == "straight_tone"


def test_partial_label_mask_does_not_create_cross_dataset_negatives() -> None:
    targets, mask = encode_partial_labels(
        positive_labels=["breathy"],
        known_labels=["belt", "breathy", "straight_tone", "vibrato", "vocal_fry"],
    )

    assert targets[LABEL_TO_INDEX["breathy"]] == 1.0
    assert mask[LABEL_TO_INDEX["breathy"]] == 1.0
    assert mask[LABEL_TO_INDEX["mixed_voice"]] == 0.0
    assert mask[LABEL_TO_INDEX["falsetto"]] == 0.0


def test_gtsinger_window_aggregates_overlapping_phoneme_labels() -> None:
    item = {
        "item_name": "test",
        "ph": ["<SP>", "AA_en", "BB_en", "<SP>"],
        "ph_durs": [0.5, 1.0, 1.0, 0.5],
        "mix_tech": [0, 1, 1, 0],
        "falsetto_tech": [0, 0, 0, 0],
        "breathy_tech": [0, 1, 0, 0],
        "pharyngeal_tech": [0, 0, 0, 0],
        "vibrato_tech": [0, 0, 1, 0],
        "glissando_tech": [0, 0, 0, 0],
    }

    labels = labels_for_gtsinger_window(
        item=item,
        start_time=0.0,
        end_time=3.0,
        positive_ratio=0.25,
    )

    assert labels == ["breathy", "vibrato", "mixed_voice"]


def test_window_starts_include_final_full_window() -> None:
    assert evenly_spaced_starts(7.0, 3.0, 1.5) == [0.0, 1.5, 3.0, 4.0]
    assert evenly_spaced_starts(2.0, 3.0, 1.5) == [0.0]


def test_masked_loss_ignores_unannotated_dataset_labels() -> None:
    targets = torch.tensor([[1.0, 0.0]])
    mask = torch.tensor([[1.0, 0.0]])

    low_unknown_logit = masked_bce_loss(
        torch.tensor([[0.0, -100.0]]), targets, mask
    )
    high_unknown_logit = masked_bce_loss(
        torch.tensor([[0.0, 100.0]]), targets, mask
    )

    assert torch.allclose(low_unknown_logit, high_unknown_logit)


def test_context_windows_are_weighted_onto_notes() -> None:
    notes = [
        {
            "note_id": "note_1",
            "start_time_s": "1.0",
            "end_time_s": "2.0",
            "pitch_midi": "60",
        }
    ]
    base = {label: 0.0 for label in TECHNIQUE_LABELS}
    first = {**base, "vibrato": 0.8}
    second = {**base, "vibrato": 0.4}
    windows = [
        {
            "window_id": "window_1",
            "start_time_s": 0.0,
            "end_time_s": 1.5,
            "probabilities": first,
        },
        {
            "window_id": "window_2",
            "start_time_s": 1.5,
            "end_time_s": 3.0,
            "probabilities": second,
        },
    ]

    mapped = map_windows_to_notes(notes, windows, thresholds=0.5)

    assert mapped[0]["probabilities"]["vibrato"] == 0.6
    assert mapped[0]["labels"][0]["label"] == "vibrato"
