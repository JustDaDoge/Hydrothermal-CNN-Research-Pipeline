import torch
import torch.nn as nn

class value_classifier(nn.Module):
    def __init__(self, dropout=0.3):
        super().__init__()

        # ---------------------------------------------------------
        # CNN feature extractor
        #
        # InSAR Input:
        #   (sample_size, 3 x 50 x 50)
        #
        # Landsat Input:
        #   (sample_size, 3 x ~133 x ~133)
        #
        # InSAR Channels:
        #   0 = InSAR phase
        #   1 = correlation
        #   2 = phase gradient
        #
        # Landsat Channels:
        #   0 = Band 6
        #   1 = Band 7
        #   2 = Clay Index
        # ---------------------------------------------------------
        self.features = nn.Sequential(

            # 3 -> 32
            nn.Conv2d(
                in_channels=3,
                out_channels=32,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            # 32 -> 64
            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            # 64 -> 128
            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            # 128 x 50 x 50 -> 128 x 1 x 1
            # 128 x 133 x 133 -> 128 x 1 x 1
            nn.AdaptiveAvgPool2d((1, 1))
        )

        # Classification head
        self.classify = nn.Sequential(
            nn.Flatten(),

            nn.Dropout(dropout),

            nn.Linear(128, 64),
            nn.ReLU(inplace=True),

            nn.Dropout(dropout),

            # One logit for BCEWithLogitsLoss
            nn.Linear(64, 1)
        )

    def forward(self, x):

        x = self.features(x)

        x = self.classify(x)

        return x


class deeper_value_classifier(nn.Module):
    def __init__(self, dropout=0.2):
        super().__init__()

        # ---------------------------------------------------------
        # CNN feature extractor
        #
        # InSAR Input:
        #   (sample_size, 3 x 50 x 50)
        #
        # Landsat Input:
        #   (sample_size, 3 x ~133 x ~133)
        #
        # InSAR Channels:
        #   0 = InSAR phase
        #   1 = correlation
        #   2 = phase gradient
        #
        # Landsat Channels:
        #   0 = Band 6
        #   1 = Band 7
        #   2 = Clay Index
        # ---------------------------------------------------------
        self.features = nn.Sequential(

            # 3 -> 32
            nn.Conv2d(
                in_channels=3,
                out_channels=32,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            # 32 -> 64
            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            # 64 -> 128
            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            # 128 -> 256
            """
            DEEPER CNN EXPERIMENT
            nn.Conv2d(
                in_channels=128,
                out_channels=256,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            """
            #Old adaptive avg pooling
            # 256 x 50 x 50 -> 256 x 1 x 1
            # 256 x 133 x 133 -> 256 x 1 x 1
            # nn.AdaptiveAvgPool2d((1, 1))

        )


        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.max_pool = nn.AdaptiveMaxPool2d((1, 1))

        # Classification head
        self.classify = nn.Sequential(
            nn.Flatten(),

            nn.Dropout(dropout),

            nn.Linear(256, 64),
            nn.ReLU(inplace=True),

            nn.Dropout(dropout),

            # One logit for BCEWithLogitsLoss
            nn.Linear(64, 1)
        )

    def forward(self, x):

        x = self.features(x)

        avg = self.avg_pool(x)
        max = self.max_pool(x)
        #256 + 256 = 512
        x = torch.cat([avg, max], dim=1)

        x = self.classify(x)

        return x
