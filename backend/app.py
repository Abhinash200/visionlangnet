from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import os
from model import generate_caption_with_debug

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/api/caption")
async def caption(image: UploadFile = File(...)):
    data = await image.read()
    temp_path = "temp_upload.jpg"
    with open(temp_path, "wb") as f:
        f.write(data)
    result = generate_caption_with_debug(temp_path)
    if os.path.exists(temp_path):
        os.remove(temp_path)
    return result

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=7860)
