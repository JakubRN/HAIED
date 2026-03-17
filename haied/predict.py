"""UNet inference: preprocessing, forward pass, and keypoint extraction."""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .unet_model import UNet


@dataclass
class Point:
    y: int
    x: int
    confidence: float


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def preprocess(pil_img, scale=0.5):
    w, h = 1024, 1024
    newW, newH = int(scale * w), int(scale * h)
    pil_img = pil_img.convert("RGB").resize((newW, newH), resample=Image.BICUBIC)
    img = np.asarray(pil_img)
    img = img.transpose((2, 0, 1))
    if (img > 1).any():
        img = img / 255.0
    return img


# ---------------------------------------------------------------------------
# Forward pass
# ---------------------------------------------------------------------------

def predict_img(full_img, scale_factor=0.5, model=None):
    device = torch.device("cpu")

    if model is None:
        raise RuntimeError("A pre-loaded UNet model must be provided")

    model.eval()
    img = torch.from_numpy(preprocess(full_img, scale_factor))
    img = img.unsqueeze(0).to(device=device, dtype=torch.float32)

    with torch.no_grad():
        output = model(img).cpu()
        output = F.interpolate(output, (full_img.size[1], full_img.size[0]), mode="bilinear")
        confs = torch.nn.functional.softmax(output, dim=1)[0]
        mask = output.argmax(dim=1)

    return mask[0].long().squeeze().numpy(), confs.numpy()


# ---------------------------------------------------------------------------
# Keypoint extraction helpers
# ---------------------------------------------------------------------------

def find_center(mask, conf, min_confidence=0.1):
    if np.count_nonzero(mask) == 0:
        max_conf = conf.max()
        if max_conf >= min_confidence:
            y, x = np.unravel_index(np.argmax(conf), conf.shape)
            return Point(y=int(y), x=int(x), confidence=float(max_conf))
        return None
    y, x = np.unravel_index(np.argmax(conf), conf.shape)
    return Point(y=int(y), x=int(x), confidence=float(conf[y, x]))


def find_line(mask, conf, min_confidence=0.1):
    if np.count_nonzero(mask) == 0:
        max_conf = conf.max()
        if max_conf >= min_confidence:
            y, x = np.unravel_index(np.argmax(conf), conf.shape)
            confidence_value = float(max_conf)
            inds = np.where(conf > confidence_value - 0.1)
            if len(inds[0]) >= 2:
                try:
                    p = np.poly1d(np.polyfit(inds[0], inds[1], 1))
                    y_start = y
                    x_start = p(y_start)
                    y_end = y - 80
                    x_end = p(y_end)
                    return (
                        Point(y=int(y_start), x=int(x_start), confidence=confidence_value),
                        Point(y=int(y_end), x=int(x_end), confidence=confidence_value),
                    )
                except Exception:
                    pass
        return None
    y, x = np.unravel_index(np.argmax(conf), conf.shape)
    confidence_value = float(conf[y, x])
    inds = np.where(conf > confidence_value - 0.1)
    p = np.poly1d(np.polyfit(inds[0], inds[1], 1))
    y_start = y
    x_start = p(y_start)
    y_end = y - 80
    x_end = p(y_end)
    return (
        Point(y=int(y_start), x=int(x_start), confidence=confidence_value),
        Point(y=int(y_end), x=int(x_end), confidence=confidence_value),
    )


# ---------------------------------------------------------------------------
# Full keypoint extraction from UNet output
# ---------------------------------------------------------------------------

def extract_keypoints(results, confidences):
    """Extract 16 keypoints from UNet segmentation mask and confidence maps."""

    def _line_points(mask, conf):
        result = find_line(mask, conf)
        if result is None:
            return [None, None]
        return list(result)

    output = []
    output.append(find_center(results == 1, confidences[1]))
    output.append(find_center(results == 2, confidences[2]))
    output.append(find_center(results == 3, confidences[3]))
    output.append(find_center(results == 4, confidences[4]))
    output.extend(_line_points(results == 5, confidences[5]))
    output.extend(_line_points(results == 6, confidences[6]))
    output.append(find_center(results == 9, confidences[9]))
    output.append(find_center(results == 10, confidences[10]))
    output.extend(_line_points(results == 7, confidences[7]))
    output.extend(_line_points(results == 8, confidences[8]))
    output.append(find_center(results == 11, confidences[11]))
    output.append(find_center(results == 12, confidences[12]))
    output.append(find_center(results == 13, confidences[13]))
    output.append(find_center(results == 14, confidences[14]))
    return output
