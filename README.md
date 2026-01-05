## Image Classification with CNN (FastAPI + TensorFlow)

This project is a simple end‑to‑end image classification app built with **TensorFlow/Keras** for training and **FastAPI** for serving predictions.  
The CNN model is trained to classify images into **five classes**:

- **Flower**
- **Bird**
- **Human**
- **Elephant**
- **Car**

Once trained, the saved Keras model (`mlp_model.keras`) is loaded by a FastAPI app (`main.py`) that exposes:

- **GET `/`**: Renders a web page (`templates/index.html`) where you can upload an image.
- **POST `/predict`**: Accepts an image file and returns the predicted class and confidence as JSON.

---

### Project Structure

- **`main.py`**: FastAPI application that loads the trained model and serves the prediction API and HTML page.
- **`train.py`**: Script to train the CNN model on images stored under the `images/` directory and save it as `mlp_model.keras`.
- **`mlp_model.keras`**: Saved Keras model used for inference in `main.py`.
- **`images/`**: Training dataset organized into subfolders by class:
  - `images/Bird/`, `images/Car/`, `images/Elephant/`, `images/Flower/`, `images/Human/`
- **`predicting_images/`**: Example images you can use to test the API/UI.
- **`templates/index.html`**: Jinja2 HTML template providing a simple upload interface.
- **`pyproject.toml`**: Project metadata and Python dependencies.

---

### Requirements

- **Python**: >= 3.12
- See `pyproject.toml` for full dependencies, including:
  - `tensorflow`
  - `fastapi`
  - `uvicorn`
  - `jinja2`
  - `pillow`
  - `python-multipart`

---

### Setup

1. **Clone the repository**

```bash
git clone <your-repo-url>
cd CNNN
```

2. **Create and activate a virtual environment (recommended)**

```bash
python -m venv .venv
.\.venv\Scripts\activate  # On Windows
# source .venv/bin/activate  # On macOS / Linux
```

3. **Install dependencies**

If you are using `uv` (since `pyproject.toml` + `uv.lock` are present):

```bash
uv sync
```

Or using `pip`:

```bash
pip install -r requirements.txt  # if you export deps, or:
pip install fastapi jinja2 pillow python-multipart tensorflow uvicorn
```

---

### Training the Model

The training script assumes the following directory structure under `images/`:

- `images/Flower/`
- `images/Bird/`
- `images/Human/`
- `images/Elephant/`
- `images/Car/`

Each folder should contain example images of that class.  
To train the model and save it as `mlp_model.keras`:

```bash
python train.py
```

This will:

- Load the dataset from `images/` with the above class names.
- Resize images to **64×64**.
- Train a small CNN for **10 epochs**.
- Save the trained model as `mlp_model.keras` in the project root.

> If `mlp_model.keras` already exists, you can skip this step unless you want to retrain the model.

---

### Running the FastAPI App

Make sure `mlp_model.keras` is present in the project root, then run:

```bash
uvicorn main:app --host 127.0.0.1 --port 8002 --reload
```

Or use the `__main__` block defined in `main.py`:

```bash
python main.py
```

The app will be available at:

- **Frontend page**: `http://127.0.0.1:8002/`
- **Prediction endpoint**: `POST http://127.0.0.1:8002/predict`

---

### Using the Web Interface

1. Open `http://127.0.0.1:8002/` in your browser.
2. Upload an image (e.g. from the `predicting_images/` folder).
3. Submit the form.
4. The app will return the **predicted class** (Flower/Bird/Human/Elephant/Car) and a **confidence score**.

---

### Calling the API Directly (Example)

You can also call the `/predict` endpoint directly with `curl` or any HTTP client:

```bash
curl -X POST "http://127.0.0.1:8002/predict" ^
  -H "accept: application/json" ^
  -H "Content-Type: multipart/form-data" ^
  -F "file=@predicting_images/flower.png"
```

The response will look like:

```json
{
  "class": "Flower",
  "confidence": 0.98
}
```

---

### Notes

- All images are resized to **64×64** and normalized before being passed to the model.
- The class order is fixed as: `['Flower', 'Bird', 'Human', 'Elephant', 'Car']` in both training and inference.
- Adjust the dataset, epochs, or model architecture in `train.py` if you want better performance or different classes.

---

### License

Add your preferred license information here (e.g., MIT, Apache 2.0).


