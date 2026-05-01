from pathlib import Path
from torch.utils.data import DataLoader
import torchvision
from torchvision import datasets,transforms

def create_data(train_dir:str,test_dir:str,transform:transforms.Compose, batch_size:int):

    train_data=datasets.ImageFolder(
        root=train_dir,
        transform=transform,
        target_transform=None)

    test_data = datasets.ImageFolder(
        root=test_dir,
        transform=transform,
        target_transform=None)

    class_name = train_data.classes
    train_dataloader=DataLoader(dataset=train_data,batch_size=batch_size,shuffle=True)
    test_dataloader=DataLoader(dataset=test_data,batch_size=batch_size,shuffle=False)

    return train_dataloader,test_dataloader,class_name