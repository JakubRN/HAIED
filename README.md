# HAIED — Hybrid Artificial Intelligence and Edge Detection

Automated measurement of **Leg-Length Discrepancy (LLD)** and **Lateral Offset Discrepancy (LOD)** from standard anteroposterior pelvic radiographs.

The method combines a UNet-based anatomical keypoint detector with a novel femoral edge detection algorithm and ICP-based bilateral registration to produce millimetre-scale measurements without any manual annotation.

## Quick start

```bash
pip install -r requirements.txt
```

Place the UNet weights file (`model.pth`) in the working directory (or pass `--model path/to/model.pth`).

### Run on a single image

```bash
python run.py path/to/radiograph.jpg
```

### DICOM input

```bash
python run.py path/to/study.dcm
```

### Custom Köhler inter-teardrop distance

The pipeline uses the distance between Köhler's teardrops as a calibration reference (default **120 mm**). Override it when the actual distance is known:

```bash
python run.py radiograph.jpg --keller-mm 115.0
```

### Output

Results are printed as JSON:

```json
{
  "edge_based": {
    "vertical_offset_mm": 3.21,
    "horizontal_offset_mm": -1.05
  },
  "point_based": {
    "horizontal_offset_greater_trochanters": -0.98,
    "vertical_offset_greater_trochanters": 3.15,
    "horizontal_offset_smaller_trochanters": -1.12,
    "vertical_offset_smaller_trochanters": 2.97,
    "keller_mm_greater_trochanters": 120.0,
    "keller_mm_smaller_trochanters": 120.0
  },
  "point_based_no_correction": { "..." : "..." }
}
```

| Key | Meaning |
|---|---|
| `vertical_offset_mm` | Leg-Length Discrepancy (positive = right leg longer) |
| `horizontal_offset_mm` | Lateral Offset Discrepancy |

The `edge_based` measurements use ICP registration of detected femoral edges.  
The `point_based` measurements are derived from detected keypoint coordinates (with and without bilateral rotation correction).

## Python API

```python
from haied import measure

results = measure("radiograph.jpg", keller_mm=120.0, model_path="model.pth")
print(results["edge_based"]["vertical_offset_mm"])
```

## Citation

```bibtex
@article{haied2026,
  title   = {Automated Measurement of Leg Length and Offset Discrepancies
             from Pelvic Radiographs Using Artificial Intelligence and a
             Novel Femoral Edge Detection Method with Leg Alignment
             Compensation},
  author  = {Niedzwiedzki, Jakub and Lipinski, Piotr and Panasiuk, Michal
             and Blacha, Jan and Podsedkowski, Leszek},
  year    = {2026},
  note    = {Preprint},
}
```

## License

This software is provided for academic and research purposes. Please contact the authors for licensing information.
