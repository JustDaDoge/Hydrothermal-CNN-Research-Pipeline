import torch.nn as nn

def get_loss(type="bce"):
    type = type.lower()

    if type=="bce":
        return nn.BCEWithLogitsLoss()

    if type=="cross_entropy":
        return nn.CrossEntropyLoss()

    if type=="mse":
        return nn.MSELoss()

    raise ValueError(f"loss function {type} not supported")
