import torch
import torch.nn as nn
import open_clip
from PIL import Image


model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-L-14",
    pretrained="openai"
)
model.eval()

class AestheticHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(768, 1024),
            nn.Dropout(0.2),
            nn.Linear(1024, 128),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.Dropout(0.1),
            nn.Linear(64, 16),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        return self.layers(x)

aesthetic_head = AestheticHead()

url = "https://github.com/christophschuhmann/improved-aesthetic-predictor/raw/main/sac+logos+ava1-l14-linearMSE.pth"
state = torch.hub.load_state_dict_from_url(url, map_location="cpu")
aesthetic_head.load_state_dict(state)
aesthetic_head.eval()

def score_image(img: Image.Image) -> float:
    x = preprocess(img).unsqueeze(0)

    with torch.no_grad():
        emb = model.encode_image(x)
        emb = emb / emb.norm(dim=-1, keepdim=True)
        score = aesthetic_head(emb)
    return float(score)