import torch
from pathlib import Path


def save_model(model:torch.nn.Module,
               models_name:str,
               target_dir:str):
    MODEL_PATH =Path(target_dir)
    MODEL_PATH.mkdir(exist_ok=True,parents=True)

    model_save_path=MODEL_PATH/models_name
    torch.save(model.state_dict(),f=model_save_path)
