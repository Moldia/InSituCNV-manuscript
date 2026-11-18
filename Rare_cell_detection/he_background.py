"""H&E background for Xenium cell coordinates (1105 BL).

The post-run H&E was aligned to the Xenium morphology image in Xenium Explorer. Its
alignment matrix (data/1105_BL_HE_alignment_matrix.csv, exported from Xenium Explorer) maps
H&E pixels -> Xenium morphology-image pixels; morphology pixels are 0.2125 µm. Cell
centroids (obsm["spatial"]) are in µm. So for a point in µm:
    H&E pixel = inverse(matrix) @ [x_um / 0.2125, y_um / 0.2125, 1]

The H&E OME-TIFF (376 MB) is not copied into the repo; HE_PATH points to it.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy.ndimage import map_coordinates

HERE = Path(__file__).resolve().parent
HE_PATH = HERE / "../../data_from_Kang/PREDI-HER2_H&E/1105_BL_H&E.ome.tif"
MATRIX_PATH = HERE / "data/1105_BL_HE_alignment_matrix.csv"
XENIUM_UM_PER_PX = 0.2125  # Xenium morphology image pixel size


@lru_cache(maxsize=1)
def _he_image() -> np.ndarray:
    return tifffile.imread(HE_PATH)  # full resolution, (Y, X, RGB) uint8


def um_to_he_px(x_um: np.ndarray, y_um: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Xenium µm coordinates -> H&E pixel coordinates (column, row)."""
    matrix = pd.read_csv(MATRIX_PATH, header=None).to_numpy(dtype=float)
    inverse = np.linalg.inv(matrix)
    pts = np.vstack([np.ravel(x_um) / XENIUM_UM_PER_PX, np.ravel(y_um) / XENIUM_UM_PER_PX,
                     np.ones(np.size(x_um))])
    col, row, _ = inverse @ pts
    return col.reshape(np.shape(x_um)), row.reshape(np.shape(y_um))


def he_window(x0: float, x1: float, y0: float, y1: float, um_per_px: float = 0.5) -> np.ndarray:
    """RGB H&E image resampled onto a Xenium µm window (row 0 = y0, column 0 = x0).

    Show with ax.imshow(img, extent=(x0, x1, y1, y0)) on axes whose y axis runs y0 (top) -> y1.
    """
    xs = np.arange(x0, x1, um_per_px)
    ys = np.arange(y0, y1, um_per_px)
    gx, gy = np.meshgrid(xs, ys)
    col, row = um_to_he_px(gx, gy)
    image = _he_image()
    channels = [map_coordinates(image[..., c], [row, col], order=1, mode="constant", cval=255)
                for c in range(3)]
    return np.stack(channels, axis=-1).astype(np.uint8)
