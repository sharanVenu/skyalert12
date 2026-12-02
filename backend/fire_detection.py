"""Inference for the trained Landsat-8 fire segmentation model.

The detector accepts prepared 256x256 Landsat-8 GeoTIFF patches with the
10-channel order documented by demos/detector_california.py. It is not a
new-fire-start or fire-spread forecast.
"""

from functools import lru_cache
from io import BytesIO
from pathlib import Path
import re

import numpy as np
import tifffile
import torch

from backend.fire_model import UNet

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "data" / "training" / "detection_unet.pt"
FILE_BANDS = (1, 2, 3, 4, 5, 6, 7, 9, 10, 11)
INPUT_BANDS = (7, 6, 2)
CHANNELS = tuple(FILE_BANDS.index(band) for band in INPUT_BANDS)
THRESHOLD = 0.25
PIXEL_AREA_HECTARES = 0.09
EXPECTED_SHAPE = (256, 256, 10)


class ModelNotReady(Exception):
    """Raised when the trained weights are not installed."""


class InvalidSatelliteImage(Exception):
    """Raised when an uploaded image is not in the model's expected format."""


def model_status():
    return {
        "ready": WEIGHTS.is_file(),
        "weights_path": "data/training/detection_unet.pt",
        "input_shape": list(EXPECTED_SHAPE),
        "input_bands": list(INPUT_BANDS),
        "threshold": THRESHOLD,
        "note": None if WEIGHTS.is_file() else "The trained weights file is not present on this server.",
    }


@lru_cache(maxsize=1)
def _load_model():
    if not WEIGHTS.is_file():
        raise ModelNotReady("Install the trained weights at data/training/detection_unet.pt.")
    model = UNet(len(INPUT_BANDS))
    state = torch.load(WEIGHTS, map_location="cpu")
    model.load_state_dict(state)
    return model.eval()


def _runs(mask):
    """Compact row-wise run-length encoding for the binary prediction mask."""
    rows = []
    for row in mask:
        padded = np.pad(row.astype(np.int8), (1, 1))
        edges = np.flatnonzero(np.diff(padded))
        rows.append([[int(start), int(end - start)] for start, end in zip(edges[::2], edges[1::2])])
    return rows


def _date_from_filename(filename):
    match = re.search(r"_(20\d{6})_", filename or "")
    if not match:
        return None
    value = match.group(1)
    return f"{value[:4]}-{value[4:6]}-{value[6:]}"


def predict_tiff(contents, filename="landsat.tif"):
    """Run inference on one prepared Landsat-8 256x256x10 GeoTIFF patch."""
    try:
        image = tifffile.imread(BytesIO(contents))
    except Exception as error:
        raise InvalidSatelliteImage("The upload could not be read as a TIFF image.") from error

    if image.shape != EXPECTED_SHAPE:
        raise InvalidSatelliteImage(
            "Expected a 256x256x10 Landsat-8 TIFF with bands ordered "
            "1, 2, 3, 4, 5, 6, 7, 9, 10, 11."
        )
    if not np.issubdtype(image.dtype, np.number) or not np.isfinite(image).all():
        raise InvalidSatelliteImage("The TIFF must contain finite numeric pixel values.")

    model = _load_model()
    inputs = image[:, :, CHANNELS].astype(np.float32).transpose(2, 0, 1) / 65535.0
    with torch.inference_mode():
        probabilities = torch.sigmoid(model(torch.from_numpy(inputs)[None]))[0, 0].numpy()

    mask = probabilities > THRESHOLD
    count = int(mask.sum())
    selected = probabilities[mask]
    return {
        "status": "ok",
        "image": Path(filename or "landsat.tif").name,
        "acquisition_date": _date_from_filename(filename),
        "model": "Landsat-8 U-Net Light",
        "input_bands": list(INPUT_BANDS),
        "threshold": THRESHOLD,
        "pixel_size_m": 30,
        "fire_pixels": count,
        "fire_area_hectares": round(count * PIXEL_AREA_HECTARES, 2),
        "mean_fire_probability": round(float(selected.mean()), 4) if count else None,
        "max_fire_probability": round(float(selected.max()), 4) if count else float(probabilities.max()),
        "mask_size": [256, 256],
        "mask_rle": _runs(mask),
        "warning": "This is image segmentation, not a forecast of where a new fire will start or how an existing fire will spread.",
    }
