import torch
from torch import nn
from torch.utils.data import DataLoader

from app.vocalset_dataset import (
    INDEX_TO_LABEL,
    LABEL_TO_INDEX,
    TRAIN_MANIFEST,
    VocalSetDataset,
)


class VocalTechniqueCNN(nn.Module):
    """
    Baseline CNN for classifying vocal techniques
    from log-mel spectrograms.
    """

    def __init__(self, number_of_classes: int) -> None:
        super().__init__()

        self.features = nn.Sequential(
            # Input: [batch, 1, 128, 259]
            nn.Conv2d(
                in_channels=1,
                out_channels=16,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(
                in_channels=16,
                out_channels=32,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            # Converts any remaining spectrogram size
            # into one feature value per channel.
            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.30),
            nn.Linear(
                in_features=128,
                out_features=number_of_classes,
            ),
        )

    def forward(
        self,
        spectrogram: torch.Tensor,
    ) -> torch.Tensor:
        features = self.features(spectrogram)
        logits = self.classifier(features)

        return logits


def count_parameters(model: nn.Module) -> int:
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def main() -> None:
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    dataset = VocalSetDataset(
        TRAIN_MANIFEST
    )

    data_loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=True,
        num_workers=0,
    )

    model = VocalTechniqueCNN(
        number_of_classes=len(
            LABEL_TO_INDEX
        )
    ).to(device)

    batch = next(
        iter(data_loader)
    )

    spectrograms = batch[
        "spectrogram"
    ].to(device)

    labels = batch[
        "label"
    ].to(device)

    model.eval()

    with torch.no_grad():
        logits = model(spectrograms)

        probabilities = torch.softmax(
            logits,
            dim=1,
        )

        predictions = torch.argmax(
            probabilities,
            dim=1,
        )

    print(f"Device: {device}")
    print(
        f"Trainable parameters: "
        f"{count_parameters(model):,}"
    )
    print(
        f"Input shape: "
        f"{spectrograms.shape}"
    )
    print(
        f"Output shape: "
        f"{logits.shape}"
    )
    print(
        f"Expected output classes: "
        f"{len(LABEL_TO_INDEX)}"
    )

    print("\nUntrained model predictions:")

    for index in range(
        len(predictions)
    ):
        actual_index = int(
            labels[index].item()
        )

        predicted_index = int(
            predictions[index].item()
        )

        confidence = float(
            probabilities[
                index,
                predicted_index,
            ].item()
        )

        print(
            f"{batch['segment_id'][index]} | "
            f"Actual: "
            f"{INDEX_TO_LABEL[actual_index]:<10} | "
            f"Predicted: "
            f"{INDEX_TO_LABEL[predicted_index]:<10} | "
            f"Confidence: "
            f"{confidence:.3f}"
        )


if __name__ == "__main__":
    main()