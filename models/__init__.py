import torch.nn as nn
from models.my_model import MyModel


def get_model(
    model_name: str, num_classes: int = 5, in_channels: int = 3
) -> nn.Module:

    if model_name == "MyModel":
        return MyModel(num_classes=num_classes, in_channels=in_channels)

    raise ValueError(
        f"Model '{model_name}' is not supported. Please use 'MyModel'."
    )