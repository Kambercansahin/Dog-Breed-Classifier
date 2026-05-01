import torch
import torchvision
from fastapi import FastAPI, UploadFile, File
from PIL import Image
import io
import uvicorn
app = FastAPI()


device = "mps" if torch.backends.mps.is_available() else "cpu"
class_names =['australian_terrier',
 'beagle',
 'border_terrier',
 'dingo',
 'english_foxhound',
 'golden_retriever',
 'old_english_sheepdog',
 'rhodesian_ridgeback',
 'samoyed',
 'shih_tzu']

def load_model(model_path: str):

    weights = torchvision.models.EfficientNet_B1_Weights.DEFAULT
    model = torchvision.models.efficientnet_b1(weights=weights)


    num_features = model.classifier[1].in_features
    model.classifier = torch.nn.Sequential(
        torch.nn.Dropout(p=0.2, inplace=True),
        torch.nn.Linear(in_features=num_features, out_features=len(class_names))
    )


    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model, weights.transforms()


MODEL_PATH = "models/efficientnet_b1_dog_breeds.pth"
model, transform = load_model(MODEL_PATH)


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")


    transformed_image = transform(image).unsqueeze(0).to(device)


    with torch.inference_mode():
        logits = model(transformed_image)
        probs = torch.softmax(logits, dim=1)
        pred_label = torch.argmax(probs, dim=1).item()
        conf = probs[0][pred_label].item()


    return {
        "dog_breed": class_names[pred_label],
        "confidence": f"{conf}"
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)