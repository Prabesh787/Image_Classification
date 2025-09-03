from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
import uvicorn
import tensorflow as tf
from PIL import Image
import numpy as np
import io
import venv


app = FastAPI()

#Load the trained MLP model
model = tf.keras.models.load_model('mlp_model.keras')
class_names = ['Flower', 'Bird', 'Human', 'Elephant', 'Car']
image_size = (64, 64) #Because the model was trained on 64x64 images, we need to resize the input images to 64*64

templates = Jinja2Templates(directory="templates")

@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    print("Serving the index.html.")
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        image = image.resize(image_size)
        image_array = np.array(image, dtype=np.float32) # Normalize the image to [0, 1]
        # print(image_array)
        image_array = np.expand_dims(image_array, axis=0)  # Add batch dimension

        predictions = model.predict(image_array)
        predicted_class = class_names[np.argmax(predictions)]
        # confidence = np.max(predictions[0])
        confidence = float(np.max(predictions[0]))


        return JSONResponse({
            "class": predicted_class,
            "confidence":confidence
        }
        )
    
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8002, reload=True)
