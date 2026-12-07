
import torch
import torch.nn as nn


class CPRModel(nn.Module):

    def __init__(self):
        super().__init__()

        # Load X3D-S video model
        backbone = torch.hub.load(
            "facebookresearch/pytorchvideo:main",
            model="x3d_s",
            pretrained=True,
            trust_repo=True
        )

        head = backbone.blocks[-1]
        feature_dim = head.proj.in_features

        head.proj = nn.Linear(feature_dim, 13)
        head.activation = nn.Identity()
        self.backbone = backbone


    def forward(self, x):
        x = x.permute(0, 2, 1, 3, 4).contiguous()
        logits = self.backbone(x)

        return logits

