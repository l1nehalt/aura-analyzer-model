from PIL import Image
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
import io
import warnings

from model import score_image

warnings.filterwarnings("ignore")

app = FastAPI(title="Aesthetic Scorer API")

@app.post("/score")
async def score(file: UploadFile = File(...)):
    try:
        img_bytes = await file.read()
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        score = round(score_image(img), 2)
        return JSONResponse({"score": score})
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=400)
