"""Core HAIED pipeline — image in, measurements out."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .predict import Point, predict_img, extract_keypoints
from .unet_model import UNet
from .edge_det.find_all_edges import wyznaczKrawedzieAutomatycznie
from .edge_det.find_transforms_from_edges import transformatyZKrawedzi
from .edge_det.find_transforms_from_points import calculate_transforms_from_points


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _load_image(path: str) -> Image.Image:
    """Load a regular image or a DICOM file and return an RGB PIL Image."""
    p = Path(path)
    suffix = p.suffix.lower()

    if suffix in (".dcm", ""):
        from pydicom import dcmread
        from .dicom_handler import get_PIL_image

        ds = dcmread(str(p))
        return get_PIL_image(ds).convert("RGB")

    return Image.open(p).convert("RGB")


def _load_unet(model_path: str) -> UNet:
    device = torch.device("cpu")
    net = UNet(n_channels=3, n_classes=15, bilinear=False)
    net = net.to(memory_format=torch.channels_last)
    state_dict = torch.load(model_path, map_location=device, weights_only=False)
    state_dict.pop("mask_values", None)
    net.load_state_dict(state_dict)
    net.eval()
    return net


def _detect_keypoints(img: Image.Image, model: UNet) -> list:
    results, confidences = predict_img(img, model=model)
    return extract_keypoints(results, confidences)


def _calculate_ball_diameter(keypoints: list, keller_mm: float) -> float:
    kp3 = keypoints[2]
    kp4 = keypoints[3]
    if kp3 is None or kp4 is None:
        raise ValueError("Köhler's teardrops (keypoints 3–4) not detected — cannot calibrate scale")
    pixel_distance = np.sqrt((kp4.x - kp3.x) ** 2 + (kp4.y - kp3.y) ** 2)
    pixels_per_mm = pixel_distance / keller_mm
    return 100.0 / pixels_per_mm


def _add_scale_points(keypoints: list) -> list:
    real = [kp for kp in keypoints if kp is not None]
    return real + [
        Point(x=50, y=50, confidence=1.0),
        Point(x=150, y=50, confidence=1.0),
    ]


def _detect_edges(img: Image.Image, keypoints_with_scale: list, ball_diameter_mm: float) -> list:
    RTG_grayscale = np.asarray(img.convert("L"))
    coords = np.array(
        [[p.x, p.y] if p is not None else [-1, -1] for p in keypoints_with_scale]
    ).astype(np.int32)
    return wyznaczKrawedzieAutomatycznie(RTG_grayscale, coords, ball_diameter_mm)


def _calculate_edge_transforms(edges: list, keypoints_with_scale: list, ball_diameter_mm: float):
    coords = np.array(
        [[p.x, p.y] if p is not None else [-1, -1] for p in keypoints_with_scale]
    ).astype(np.int32)
    return transformatyZKrawedzi(edges[0], edges[1], edges[2], edges[3], coords, ball_diameter_mm)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def measure(image_path: str, *, keller_mm: float = 120.0, model_path: str = "model.pth") -> dict:
    """Run the full HAIED pipeline on a single pelvic radiograph.

    Args:
        image_path: Path to an image file (JPG / PNG / BMP) or DICOM (.dcm).
        keller_mm: Known inter-teardrop (Köhler) distance in mm (default 120).
        model_path: Path to the UNet weights file (``model.pth``).

    Returns:
        Dictionary with ``edge_based`` and ``point_based`` measurement results
        (leg-length discrepancy and lateral offset in millimetres).
    """
    img = _load_image(image_path)
    model = _load_unet(model_path)

    keypoints = _detect_keypoints(img, model)
    ball_diameter_mm = _calculate_ball_diameter(keypoints, keller_mm)
    keypoints_with_scale = _add_scale_points(keypoints)

    edges = _detect_edges(img, keypoints_with_scale, ball_diameter_mm)
    edge_transforms = _calculate_edge_transforms(edges, keypoints_with_scale, ball_diameter_mm)

    coords_list = [(float(p.x), float(p.y)) for p in keypoints_with_scale]
    point_transforms = calculate_transforms_from_points(coords_list, ball_diameter_mm, apply_correction=True)
    point_transforms_nc = calculate_transforms_from_points(coords_list, ball_diameter_mm, apply_correction=False)

    return {
        "edge_based": {
            "vertical_offset_mm": float(edge_transforms[0]),
            "horizontal_offset_mm": float(edge_transforms[1]),
        },
        "point_based": point_transforms,
        "point_based_no_correction": point_transforms_nc,
    }
