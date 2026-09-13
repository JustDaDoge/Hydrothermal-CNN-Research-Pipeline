import torch
import torch.nn as nn


class InSAREnsemble(nn.Module):
    """
    Late-fusion ensemble for the existing InSAR and Landsat classifiers.

    Each branch must be an already-trained model with the existing
    value_classifier/deeper_value_classifier architecture.

    The branches output logits. The ensemble combines those logits as:

        ensemble_logit = w * insar_logit + (1-w) * landsat_logit

    where w is learned during ensemble training (unless learn_weight=False).

    IMPORTANT:
    - The two inputs describe the SAME geographic sample/location.
    - InSAR and Landsat preprocessing must match the preprocessing used when
      their respective checkpoints were trained.
    """

    def __init__(
        self,
        insar_model,
        landsat_model,
        initial_insar_weight=0.5,
        learn_weight=True,
        freeze_backbones=True,
    ):
        super().__init__()

        self.insar_model = insar_model
        self.landsat_model = landsat_model

        # Parameterize the weight with a sigmoid so 0 < w < 1.
        initial_insar_weight = float(initial_insar_weight)
        initial_insar_weight = min(max(initial_insar_weight, 1e-4), 1 - 1e-4)

        self.learn_weight = learn_weight

        if learn_weight:
            self.weight_logit = nn.Parameter(
                torch.tensor(
                    torch.log(
                        torch.tensor(
                            initial_insar_weight / (1.0 - initial_insar_weight)
                        )
                    ),
                    dtype=torch.float32,
                )
            )
        else:
            self.register_buffer(
                "fixed_weight",
                torch.tensor(initial_insar_weight, dtype=torch.float32),
            )

        if freeze_backbones:
            self.freeze_branches()

    def freeze_branches(self):
        for parameter in self.insar_model.parameters():
            parameter.requires_grad = False

        for parameter in self.landsat_model.parameters():
            parameter.requires_grad = False

    def unfreeze_branches(self):
        for parameter in self.insar_model.parameters():
            parameter.requires_grad = True

        for parameter in self.landsat_model.parameters():
            parameter.requires_grad = True

    def get_insar_weight(self):
        if self.learn_weight:
            return torch.sigmoid(self.weight_logit)
        return self.fixed_weight

    def forward(self, insar_x, landsat_x):
        insar_logit = self.insar_model(insar_x)
        landsat_logit = self.landsat_model(landsat_x)

        w = self.get_insar_weight()

        ensemble_logit = (
            w * insar_logit
            + (1.0 - w) * landsat_logit
        )

        return ensemble_logit

    @torch.no_grad()
    def branch_predictions(self, insar_x, landsat_x):
        """
        Returns individual branch probabilities and the ensemble probability.
        Useful for diagnostics.
        """
        insar_logit = self.insar_model(insar_x)
        landsat_logit = self.landsat_model(landsat_x)

        w = self.get_insar_weight()

        ensemble_logit = (
            w * insar_logit
            + (1.0 - w) * landsat_logit
        )

        return {
            "insar_probability": torch.sigmoid(insar_logit),
            "landsat_probability": torch.sigmoid(landsat_logit),
            "ensemble_probability": torch.sigmoid(ensemble_logit),
            "insar_weight": w.detach(),
        }
