import torch
import torch.nn as nn


class InSAREnsemble(nn.Module):
    """Late-fusion ensemble combining InSAR and Landsat classifiers via probability blending."""

    def __init__(
        self,
        insar_model,
        landsat_model,
        initial_insar_weight=0.5,
        learn_weight=True,
        freeze_branches=False,  # Set to False by default to enable branch fine-tuning
    ):
        super().__init__()
        if not 0.0 < initial_insar_weight < 1.0:
            raise ValueError("initial_insar_weight must be between 0 and 1")

        self.insar_model = insar_model
        self.landsat_model = landsat_model
        self.learn_weight = learn_weight

        if learn_weight:
            self.weight_logit = nn.Parameter(
                torch.logit(torch.tensor(float(initial_insar_weight)))
            )
        else:
            self.register_buffer(
                "fixed_weight", torch.tensor(float(initial_insar_weight))
            )

        if freeze_branches:
            self.freeze_branches()
        else:
            self.unfreeze_branches()

    def freeze_branches(self):
        for p in self.insar_model.parameters():
            p.requires_grad = False
        for p in self.landsat_model.parameters():
            p.requires_grad = False

    def unfreeze_branches(self):
        for p in self.insar_model.parameters():
            p.requires_grad = True
        for p in self.landsat_model.parameters():
            p.requires_grad = True

    def get_insar_weight(self):
        return torch.sigmoid(self.weight_logit) if self.learn_weight else self.fixed_weight

    def forward(self, insar_x, landsat_x):
        # Convert raw branch logits to probabilities first
        insar_prob = torch.sigmoid(self.insar_model(insar_x))
        landsat_prob = torch.sigmoid(self.landsat_model(landsat_x))

        w = self.get_insar_weight()
        p_ensemble = w * insar_prob + (1.0 - w) * landsat_prob

        # Clamp for numerical stability with standard BCE loss
        return torch.clamp(p_ensemble, 1e-7, 1.0 - 1e-7)

    @torch.no_grad()
    def branch_predictions(self, insar_x, landsat_x):
        insar_p = torch.sigmoid(self.insar_model(insar_x))
        landsat_p = torch.sigmoid(self.landsat_model(landsat_x))
        w = self.get_insar_weight()
        p_ensemble = w * insar_p + (1.0 - w) * landsat_p

        return {
            "insar_probability": insar_p,
            "landsat_probability": landsat_p,
            "ensemble_probability": p_ensemble,
            "insar_weight": w.detach(),
            "landsat_weight": (1.0 - w).detach(),
        }
