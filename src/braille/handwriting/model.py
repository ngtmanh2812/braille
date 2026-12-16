"""PyTorch architecture for isolated Latin letters."""


def create_letter_model():
    """Build a small two-convolution CNN; importing this module needs no Torch."""
    import torch.nn as nn

    class LetterCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            )
            self.classifier = nn.Sequential(
                nn.Flatten(), nn.Linear(32 * 7 * 7, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 26),
            )

        def forward(self, image):
            return self.classifier(self.features(image))

    return LetterCNN()


