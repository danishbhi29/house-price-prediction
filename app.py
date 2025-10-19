from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import joblib
import numpy as np
import traceback

app = FastAPI(title="House Price Predictor")

# Load model and scaler (make sure paths are correct)
MODEL_PATH = "best_house_price_model.pkl"
SCALER_PATH = "scaler.pkl"

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

templates = Jinja2Templates(directory="templates")

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    """
    Render a simple HTML form for users.
    """
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/predict-form", response_class=HTMLResponse)
async def predict_form(
    request: Request,
    sqft_living: float = Form(...),
    sqft_above: float = Form(...),
    floors: float = Form(...),
    yr_built: float = Form(...),
    sqft_basement: float = Form(0.0)
):
    """
    Accept form input, predict and show result on a simple page.
    """
    try:
        # Build feature array in the same order/features you trained with
        X = np.array([[sqft_living, sqft_above, floors, yr_built, sqft_basement]])
        X_scaled = scaler.transform(X)
        y_log_pred = model.predict(X_scaled)          # model predicts log(price) if you trained on log1p
        y_pred = np.expm1(y_log_pred)                # reverse log1p -> get original price scale
        price_value = float(y_pred.flatten()[0])
        # Format price nicely
        price_str = f"{price_value:,.0f}"
        return templates.TemplateResponse("index.html", {"request": request, "prediction": price_str,
                                                        "inputs": {"sqft_living": sqft_living, "sqft_above": sqft_above,
                                                                   "floors": floors, "yr_built": yr_built,
                                                                   "sqft_basement": sqft_basement}})
    except Exception as e:
        tb = traceback.format_exc()
        return templates.TemplateResponse("index.html", {"request": request, "error": str(e), "trace": tb})

@app.post("/predict")
async def predict_api(payload: dict):
    """
    JSON API endpoint.
    Expects JSON like:
    {
      "sqft_living": 2000,
      "sqft_above": 1500,
      "floors": 1,
      "yr_built": 2010,
      "sqft_basement": 500
    }
    Returns: {"predicted_price": 1234567.0}
    """
    try:
        # read features in the same order you used for training
        features = ["sqft_living", "sqft_above", "floors", "yr_built", "sqft_basement"]
        X = [float(payload.get(f, 0)) for f in features]
        X = np.array([X])
        X_scaled = scaler.transform(X)
        y_log_pred = model.predict(X_scaled)
        y_pred = np.expm1(y_log_pred)   # reverse log1p
        return JSONResponse({"predicted_price": float(y_pred.flatten()[0])})
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=400)
# To run the app, use:
# uvicorn app:app --reload
# ----------------------------