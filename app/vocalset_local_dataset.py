from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from app.vocalset_dataset import (
    EXPECTED_SAMPLES,
    INDEX_TO_LABEL,
    LABEL_TO_INDEX,
    TARGET_SAMPLE_RATE,
    TRAIN_MANIFEST,
    VocalSetDataset,
)


class VocalSetLocalFocusDataset(
    VocalSetDataset
):
    """
    VocalSet dataset with synthetic local-focus augmentation.

    The original three-second input size is preserved. During
    training, one shorter section remains at full amplitude while
    the surrounding audio is attenuated.

    This encourages the model to use evidence from shorter local
    events instead of depending on the complete three-second clip.
    """

    def __init__(
        self,
        manifest_path: Path,
        augment: bool = True,
        local_focus_probability: float = 0.75,
        minimum_focus_duration_s: float = 0.40,
        maximum_focus_duration_s: float = 1.20,
        minimum_outside_gain: float = 0.05,
        maximum_outside_gain: float = 0.25,
    ) -> None:
        super().__init__(
            manifest_path=manifest_path,
            augment=augment,
        )

        if not 0.0 <= local_focus_probability <= 1.0:
            raise ValueError(
                "local_focus_probability must be "
                "between 0 and 1."
            )

        if minimum_focus_duration_s <= 0:
            raise ValueError(
                "minimum_focus_duration_s must be positive."
            )

        if (
            maximum_focus_duration_s
            < minimum_focus_duration_s
        ):
            raise ValueError(
                "maximum_focus_duration_s must be greater "
                "than or equal to minimum_focus_duration_s."
            )

        if not 0.0 <= minimum_outside_gain <= 1.0:
            raise ValueError(
                "minimum_outside_gain must be between 0 and 1."
            )

        if not 0.0 <= maximum_outside_gain <= 1.0:
            raise ValueError(
                "maximum_outside_gain must be between 0 and 1."
            )

        if maximum_outside_gain < minimum_outside_gain:
            raise ValueError(
                "maximum_outside_gain must be greater than "
                "or equal to minimum_outside_gain."
            )

        self.local_focus_probability = (
            local_focus_probability
        )

        self.minimum_focus_duration_s = (
            minimum_focus_duration_s
        )

        self.maximum_focus_duration_s = (
            maximum_focus_duration_s
        )

        self.minimum_outside_gain = (
            minimum_outside_gain
        )

        self.maximum_outside_gain = (
            maximum_outside_gain
        )

    def _apply_local_focus(
        self,
        audio: np.ndarray,
    ) -> tuple[
        np.ndarray,
        dict[str, float | bool],
    ]:
        apply_focus = (
            self.augment
            and np.random.random()
            < self.local_focus_probability
        )

        if not apply_focus:
            return (
                audio,
                {
                    "focus_applied": False,
                    "focus_start_s": -1.0,
                    "focus_end_s": -1.0,
                    "focus_duration_s": -1.0,
                    "outside_gain": 1.0,
                },
            )

        maximum_possible_duration_s = (
            len(audio) / TARGET_SAMPLE_RATE
        )

        maximum_focus_duration_s = min(
            self.maximum_focus_duration_s,
            maximum_possible_duration_s,
        )

        focus_duration_s = float(
            np.random.uniform(
                self.minimum_focus_duration_s,
                maximum_focus_duration_s,
            )
        )

        focus_samples = max(
            1,
            int(
                round(
                    focus_duration_s
                    * TARGET_SAMPLE_RATE
                )
            ),
        )

        focus_samples = min(
            focus_samples,
            len(audio),
        )

        maximum_focus_start = max(
            0,
            len(audio) - focus_samples,
        )

        if maximum_focus_start > 0:
            focus_start_sample = int(
                np.random.randint(
                    0,
                    maximum_focus_start + 1,
                )
            )
        else:
            focus_start_sample = 0

        focus_end_sample = min(
            len(audio),
            focus_start_sample
            + focus_samples,
        )

        outside_gain = float(
            np.random.uniform(
                self.minimum_outside_gain,
                self.maximum_outside_gain,
            )
        )

        gain_envelope = np.full(
            len(audio),
            outside_gain,
            dtype=np.float32,
        )

        gain_envelope[
            focus_start_sample:
            focus_end_sample
        ] = 1.0

        # Add short fades around the focus boundaries so that
        # the augmentation does not introduce artificial clicks.
        fade_samples = int(
            round(
                0.03
                * TARGET_SAMPLE_RATE
            )
        )

        fade_samples = max(
            1,
            fade_samples,
        )

        left_fade_start = max(
            0,
            focus_start_sample
            - fade_samples,
        )

        left_fade_length = (
            focus_start_sample
            - left_fade_start
        )

        if left_fade_length > 0:
            gain_envelope[
                left_fade_start:
                focus_start_sample
            ] = np.linspace(
                outside_gain,
                1.0,
                left_fade_length,
                endpoint=False,
                dtype=np.float32,
            )

        right_fade_end = min(
            len(audio),
            focus_end_sample
            + fade_samples,
        )

        right_fade_length = (
            right_fade_end
            - focus_end_sample
        )

        if right_fade_length > 0:
            gain_envelope[
                focus_end_sample:
                right_fade_end
            ] = np.linspace(
                1.0,
                outside_gain,
                right_fade_length,
                endpoint=False,
                dtype=np.float32,
            )

        focused_audio = (
            audio * gain_envelope
        )

        focused_audio = np.clip(
            focused_audio,
            -1.0,
            1.0,
        ).astype(
            np.float32
        )

        actual_focus_start_s = (
            focus_start_sample
            / TARGET_SAMPLE_RATE
        )

        actual_focus_end_s = (
            focus_end_sample
            / TARGET_SAMPLE_RATE
        )

        return (
            focused_audio,
            {
                "focus_applied": True,
                "focus_start_s": (
                    actual_focus_start_s
                ),
                "focus_end_s": (
                    actual_focus_end_s
                ),
                "focus_duration_s": (
                    actual_focus_end_s
                    - actual_focus_start_s
                ),
                "outside_gain": outside_gain,
            },
        )

    def __getitem__(
        self,
        index: int,
    ) -> dict:
        row = self.rows[index]

        audio = self._load_audio_segment(
            row
        )

        if len(audio) != EXPECTED_SAMPLES:
            raise ValueError(
                "Unexpected audio length. "
                f"Expected {EXPECTED_SAMPLES}, "
                f"received {len(audio)}."
            )

        focused_audio, focus_metadata = (
            self._apply_local_focus(
                audio
            )
        )

        log_mel = self._create_log_mel(
            focused_audio
        )

        spectrogram_tensor = (
            torch.from_numpy(
                log_mel
            ).unsqueeze(0)
        )

        label_name = row[
            "technique"
        ]

        label_index = LABEL_TO_INDEX[
            label_name
        ]

        return {
            "spectrogram": (
                spectrogram_tensor
            ),
            "label": torch.tensor(
                label_index,
                dtype=torch.long,
            ),
            "label_name": label_name,
            "segment_id": row[
                "segment_id"
            ],
            "singer_id": row[
                "singer_id"
            ],
            "focus_applied": focus_metadata[
                "focus_applied"
            ],
            "focus_start_s": focus_metadata[
                "focus_start_s"
            ],
            "focus_end_s": focus_metadata[
                "focus_end_s"
            ],
            "focus_duration_s": focus_metadata[
                "focus_duration_s"
            ],
            "outside_gain": focus_metadata[
                "outside_gain"
            ],
        }


def main() -> None:
    dataset = VocalSetLocalFocusDataset(
        manifest_path=TRAIN_MANIFEST,
        augment=True,
        local_focus_probability=1.0,
    )

    data_loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=True,
        num_workers=0,
    )

    batch = next(
        iter(data_loader)
    )

    print(
        f"Dataset segments: "
        f"{len(dataset)}"
    )

    print(
        f"Spectrogram shape: "
        f"{batch['spectrogram'].shape}"
    )

    print(
        f"Expected audio samples: "
        f"{EXPECTED_SAMPLES}"
    )

    print(
        "\nLocal-focus samples:"
    )

    for index in range(
        len(batch["label"])
    ):
        label_index = int(
            batch["label"][index]
        )

        focus_applied = bool(
            batch["focus_applied"][
                index
            ]
        )

        focus_start = float(
            batch["focus_start_s"][
                index
            ]
        )

        focus_end = float(
            batch["focus_end_s"][
                index
            ]
        )

        focus_duration = float(
            batch["focus_duration_s"][
                index
            ]
        )

        outside_gain = float(
            batch["outside_gain"][
                index
            ]
        )

        print(
            f"{batch['segment_id'][index]} | "
            f"{INDEX_TO_LABEL[label_index]:<10} | "
            f"focus={focus_applied} | "
            f"{focus_start:.3f}s-"
            f"{focus_end:.3f}s | "
            f"duration={focus_duration:.3f}s | "
            f"outside_gain={outside_gain:.3f}"
        )


if __name__ == "__main__":
    main()