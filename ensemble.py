import torch
import torch.nn as nn

class InSAREnsemble(nn.Module):
    """Late-fusion ensemble using pretrained InSAR and Landsat classifiers."""
    def __init__(self, insar_model, landsat_model, initial_insar_weight=0.5,
                 learn_weight=True, freeze_branches=True):
        super().__init__()
        if not 0.0 < initial_insar_weight < 1.0:
            raise ValueError("initial_insar_weight must be between 0 and 1")
        self.insar_model = insar_model
        self.landsat_model = landsat_model
        self.learn_weight = learn_weight
        if learn_weight:
            self.weight_logit = nn.Parameter(torch.logit(torch.tensor(float(initial_insar_weight))))
        else:
            self.register_buffer("fixed_weight", torch.tensor(float(initial_insar_weight)))
        if freeze_branches:
            self.freeze_branches()

    def freeze_branches(self):
        for p in self.insar_model.parameters(): p.requires_grad = False
        for p in self.landsat_model.parameters(): p.requires_grad = False

    def unfreeze_branches(self):
        for p in self.insar_model.parameters(): p.requires_grad = True
        for p in self.landsat_model.parameters(): p.requires_grad = True

    def get_insar_weight(self):
        return torch.sigmoid(self.weight_logit) if self.learn_weight else self.fixed_weight

    def forward(self, insar_x, landsat_x):
        insar_logit = self.insar_model(insar_x)
        landsat_logit = self.landsat_model(landsat_x)
        w = self.get_insar_weight()
        return w * insar_logit + (1.0 - w) * landsat_logit

    @torch.no_grad()
    def branch_predictions(self, insar_x, landsat_x):
        insar_logit = self.insar_model(insar_x)
        landsat_logit = self.landsat_model(landsat_x)
        w = self.get_insar_weight()
        ensemble_logit = w * insar_logit + (1.0 - w) * landsat_logit
        return {
            "insar_probability": torch.sigmoid(insar_logit),
            "landsat_probability": torch.sigmoid(landsat_logit),
            "ensemble_probability": torch.sigmoid(ensemble_logit),
            "insar_weight": w.detach(),
            "landsat_weight": (1.0 - w).detach(),
        }
