import torchvision.transforms as T


def get_transforms(dataset_name: str, is_train: bool):
 
    if dataset_name in ["KFood", "BreedVoice"]:
        return T.Compose(
            [
                T.Resize((128, 128)),
                T.ToTensor(),
                T.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )

    raise ValueError(f"Transforms for '{dataset_name}' are not defined.")