import torch
from torch import nn


def train_calculate(model:nn.Module,
                    loss_fn:nn.CrossEntropyLoss,
                    optimizer:torch.optim.Optimizer,
                    dataloader:torch.utils.data.DataLoader,
                    device:str="mps"):

    model.train()
    train_loss = 0
    train_acc=0

    for batch,(X_train,y_train) in enumerate(dataloader):

        X_train = X_train.to(device)
        y_train=y_train.to(device)
        y_logits=model(X_train)

        loss_train = loss_fn(y_logits,y_train)

        train_loss +=loss_train.item()

        optimizer.zero_grad()
        loss_train.backward()
        optimizer.step()

        y_clas=torch.argmax(torch.softmax(y_logits,dim=1),dim=1)
        train_acc += (y_clas==y_train).sum().item()/len(y_clas)

    train_acc = train_acc /len(dataloader)
    train_loss = train_loss/len(dataloader)

    return train_loss,train_acc


def test_calculate(model:nn.Module,
                   loss_fn:nn.CrossEntropyLoss,
                   dataloader:torch.utils.data.DataLoader,
                   device:str="mps"):

    model.eval()
    test_loss=0
    test_acc=0
    with torch.inference_mode():
        for batch,(X_test,y_test) in enumerate(dataloader):
            X_test = X_test.to(device)
            y_test=y_test.to(device)
            
            y_logits=model(X_test)

            loss_test = loss_fn(y_logits,y_test)
            test_loss += loss_test.item()

            y_class_test = torch.argmax(torch.softmax(y_logits,dim=1),dim=1)
            test_acc += (y_class_test == y_test).sum().item()/len(y_class_test)

        test_acc = test_acc/len(dataloader)
        test_loss = test_loss /len(dataloader)

    return test_loss,test_acc


def calculate(model:nn.Module,
              train_data_loader:torch.utils.data.DataLoader,
              test_data_loader:torch.utils.data.DataLoader,
              optimizer:torch.optim.Optimizer,
              loss_fn:nn.CrossEntropyLoss,
              epochs:int):

    result={
        "train_loss":[],
        "train_acc":[],
        "test_loss":[],
        "test_acc":[]
    }

    for epoch in range(epochs):
        train_loss,train_acc=train_calculate(model,loss_fn,optimizer,train_data_loader)
        test_loss,test_acc=test_calculate(model,loss_fn,test_data_loader)

        print(f"Epochs:{epoch}||Train Loss:{train_loss}|Train Acc:{train_acc}||Test Loss:{test_loss}|Test Acc:{test_acc}")

        result["train_loss"].append(train_loss)
        result["train_acc"].append(train_acc)
        result["test_loss"].append(test_loss)
        result["test_acc"].append(test_acc)

    return  result

