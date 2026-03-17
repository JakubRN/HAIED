"""DICOM to PIL Image conversion."""

import numpy as np
from PIL import Image


def get_LUT_value(data, window, level):
    return np.piecewise(
        data,
        [
            data <= (level - 0.5 - (window - 1) / 2),
            data > (level - 0.5 + (window - 1) / 2),
        ],
        [0, 255, lambda data: ((data - (level - 0.5)) / (window - 1) + 0.5) * (255 - 0)],
    )


def get_PIL_image(dataset):
    if "PixelData" not in dataset:
        raise TypeError("DICOM dataset does not have pixel data")

    if ("WindowWidth" not in dataset) or ("WindowCenter" not in dataset):
        bits = dataset.BitsAllocated
        samples = dataset.SamplesPerPixel
        if bits == 8 and samples == 1:
            mode = "L"
        elif bits == 8 and samples == 3:
            mode = "RGB"
        elif bits == 16:
            mode = "I;16"
        else:
            raise TypeError(
                "Don't know PIL mode for %d BitsAllocated and %d SamplesPerPixel"
                % (bits, samples)
            )
        size = (dataset.Columns, dataset.Rows)
        im = Image.frombuffer(mode, size, dataset.PixelData, "raw", mode, 0, 1)
    else:
        ew = dataset["WindowWidth"]
        ec = dataset["WindowCenter"]
        ww = int(ew.value[0] if ew.VM > 1 else ew.value)
        wc = int(ec.value[0] if ec.VM > 1 else ec.value)
        image = get_LUT_value(dataset.pixel_array, ww, wc)
        im = Image.fromarray(image).convert("L")

    return im
