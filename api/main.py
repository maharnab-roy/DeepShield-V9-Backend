
from pathlib import Path
import io
import logging
import sys
from contextlib import asynccontextmanager

import torch
from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware


# --------------------------------------------------
# PROJECT PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TESTER_DIR = PROJECT_ROOT / "testing"

MAX_IMAGE_BYTES = 15 * 1024 * 1024  # 15 MB
UNCERTAINTY_MARGIN = 0.20

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("deepshield.api")

if not TESTER_DIR.is_dir():
    raise RuntimeError(f"Testing directory not found: {TESTER_DIR}")

if str(TESTER_DIR) not in sys.path:
    sys.path.insert(0, str(TESTER_DIR))

try:
    import test_v9_image as v9
except Exception as exc:
    raise RuntimeError(
        "Could not import testing/test_v9_image.py. "
        "Check its dependencies, model paths, and configuration."
    ) from exc


# --------------------------------------------------
# MODEL LIFECYCLE
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        required_attributes = (
            "model",
            "DEVICE",
            "transform",
            "make_features",
            "REAL",
            "FAKE",
        )

        for attribute in required_attributes:
            if not hasattr(v9, attribute):
                raise RuntimeError(
                    f"V9 module does not expose {attribute}."
                )

        v9.model.eval()
        app.state.v9_model = v9.model

        logger.info("DeepShield V9 loaded on %s", v9.DEVICE)
        yield

    finally:
        if hasattr(app.state, "v9_model"):
            del app.state.v9_model


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="DeepShield API",
    description="DeepShield V9 image-forensics prediction API",
    version="1.1.0",
    lifespan=lifespan,
)


# --------------------------------------------------
# CORS CONFIGURATION
# Supports Vite development and Android Capacitor
# --------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "https://localhost",
        "http://localhost",
        "capacitor://localhost",
        "ionic://localhost",
    ],
    allow_origin_regex=(
        r"^(https?://localhost|capacitor://localhost|ionic://localhost)"
        r"(:\d+)?$"
    ),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


# --------------------------------------------------
# HEALTH ROUTES
# --------------------------------------------------

@app.get("/")
def root():
    return {
        "project": "DeepShield",
        "model": "V9",
        "status": "running",
        "endpoints": ["/health", "/analyze"],
    }


@app.get("/health")
def health():
    model_loaded = getattr(app.state, "v9_model", None) is not None

    return {
        "status": "healthy" if model_loaded else "starting",
        "model_loaded": model_loaded,
        "device": str(v9.DEVICE),
    }


# --------------------------------------------------
# IMAGE ANALYSIS
# --------------------------------------------------

@app.post("/analyze")
async def analyze_image(file: UploadFile = File(...)):
    model = getattr(app.state, "v9_model", None)

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="The analysis model is not ready. Try again shortly.",
        )

    filename = Path(file.filename or "upload").name

    try:
        contents = await file.read(MAX_IMAGE_BYTES + 1)
    finally:
        await file.close()

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty.",
        )

    if len(contents) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Image is too large. Maximum size is 15 MB.",
        )

    # Decode and validate the uploaded image.
    try:
        with Image.open(io.BytesIO(contents)) as source:
            source.load()
            image = source.convert("RGB")

    except Image.DecompressionBombError as exc:
        raise HTTPException(
            status_code=400,
            detail="The image exceeds the permitted pixel limit.",
        ) from exc

    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=400,
            detail="This file is not a supported, readable image.",
        ) from exc

    original_width, original_height = image.size

    if original_width <= 0 or original_height <= 0:
        raise HTTPException(
            status_code=400,
            detail="The image has invalid dimensions.",
        )

    # Run the existing V9 preprocessing and model.
    try:
        rgb_input = v9.transform(image).unsqueeze(0)

        with torch.inference_mode():
            rgb, frequency, srm, local = v9.make_features(rgb_input)

            outputs = model(
                rgb.to(v9.DEVICE),
                frequency.to(v9.DEVICE),
                srm.to(v9.DEVICE),
                local.to(v9.DEVICE),
            )

            if isinstance(outputs, dict):
                if "logits" not in outputs:
                    raise RuntimeError(
                        "V9 output dictionary has no logits."
                    )
                logits = outputs["logits"]
            else:
                logits = outputs

            if not isinstance(logits, torch.Tensor):
                raise RuntimeError(
                    "V9 output is not a PyTorch tensor."
                )

            if logits.ndim != 2 or logits.shape[0] != 1:
                raise RuntimeError(
                    f"Unexpected V9 output shape: {tuple(logits.shape)}"
                )

            if logits.shape[1] <= max(v9.REAL, v9.FAKE):
                raise RuntimeError(
                    "V9 output does not contain both classes."
                )

            if not torch.isfinite(logits).all():
                raise RuntimeError("V9 produced non-finite logits.")

            probabilities = torch.softmax(logits, dim=1)[0]

            real_probability = float(
                probabilities[v9.REAL].item()
            )
            fake_probability = float(
                probabilities[v9.FAKE].item()
            )

    except Exception as exc:
        logger.exception("DeepShield image analysis failed")
        raise HTTPException(
            status_code=500,
            detail=(
                "Image analysis failed. Check the API terminal "
                "for technical details."
            ),
        ) from exc

    # Cautious prediction decision.
    probability_difference = abs(
        real_probability - fake_probability
    )

    review_required = (
        probability_difference < UNCERTAINTY_MARGIN
    )

    if review_required:
        prediction = "UNCERTAIN"
        review_message = (
            "Manual review recommended: the two class scores "
            "are too close for a decisive model prediction."
        )
    elif fake_probability > real_probability:
        prediction = "FAKE"
        review_message = None
    else:
        prediction = "REAL"
        review_message = None

    # This is a model score, not verified authenticity.
    authenticity_score = round(real_probability * 100, 2)

    return {
        "filename": filename,
        "image_width": original_width,
        "image_height": original_height,
        "prediction": prediction,
        "review_required": review_required,
        "review_message": review_message,
        "real_probability": round(real_probability, 6),
        "fake_probability": round(fake_probability, 6),
        "probability_difference": round(probability_difference, 6),
        "uncertainty_margin": UNCERTAINTY_MARGIN,
        "confidence": round(
            max(real_probability, fake_probability), 6
        ),
        "authenticity_score": authenticity_score,
        "model": "DeepShield V9",
        "notice": (
            "This result is an AI model prediction, not proof of "
            "authenticity. The scores are not necessarily calibrated "
            "probabilities. Images unlike the training data, including "
            "edited documents, may produce incorrect results."
        ),
    }
