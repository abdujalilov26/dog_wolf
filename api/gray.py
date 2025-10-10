import os
from fastapi import UploadFile, File, APIRouter, HTTPException
import io
import torch
from torchvision import transforms
import torch.nn as nn
from PIL import Image

class_name = ['Dog', 'Wolf']



class CheckImageGray(nn.Module):
  def __init__(self):
    super().__init__()
    self.first = nn.Sequential(
        nn.Conv2d(1, 64, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(64, 128, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(128, 256, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),

    )
    self.second= nn.Sequential(
        nn.Flatten(),
        nn.Linear(256 * 28 * 28, 512),
        nn.ReLU(),
        nn.Linear(512, 2),
    )
  def forward(self, x):
    x = self.first(x)
    x = self.second(x)
    return x


transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((224,224)),
    transforms.ToTensor()
])



model_path = os.path.join(os.path.dirname(__file__), 'model_gray.pth')

gray_router = APIRouter(prefix='/gray', tags=['Gray'])
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CheckImageGray()
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()



@gray_router.post('/predict/')
async def check_image(file: UploadFile = File(...)):
    try:
        image_data = await file.read()

        if not image_data:
            raise HTTPException(status_code =400, detail='Файл кошулган жок')


        img = Image.open(io.BytesIO(image_data))
        img_tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model(img_tensor)
            pred = y_pred.argmax(dim=1).item()


        return {
            "class_id": pred,
            "class_name": class_name[pred]
        }



    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


