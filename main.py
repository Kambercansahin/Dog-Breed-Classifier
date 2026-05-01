import torch
from torch import nn
import torchvision
from setup_data import create_data
from train_test_ import calculate,train_calculate,test_calculate
from utils import save_model
from pathlib import Path

def main():

    weights = torchvision.models.EfficientNet_B1_Weights.DEFAULT
    auto_transform = weights.transforms()
    train_dir = Path(__file__).resolve().parent/"data/imagewoof200/train"
    test_dir = Path(__file__).resolve().parent / "data/imagewoof200/test"

    train_data_loader,test_data_loader,class_name = create_data(
        train_dir=train_dir,
        test_dir=test_dir,
        transform=auto_transform,
        batch_size=32
    )
    model = torchvision.models.efficientnet_b1(weights=weights).to(device="mps")
    for params in model.features.parameters():
        params.requires_grad=False

    model.classifier=nn.Sequential(
        nn.Dropout(p=0.2,inplace=True),
        nn.Linear(in_features=model.classifier[1].in_features,out_features=len(class_name),bias=True)
    ).to(device="mps")

    result=calculate(
        model=model,
        test_data_loader=test_data_loader,
        train_data_loader=train_data_loader,
        loss_fn=nn.CrossEntropyLoss(),
        optimizer=torch.optim.Adam(params=model.parameters(),lr=0.001),
        epochs=10
    )
    save_model(model=model, models_name="efficientnet_b1_dog_breeds.pth", target_dir="models")
    return result


if __name__ =="__main__":
    main()

