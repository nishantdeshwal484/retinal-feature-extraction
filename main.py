"""Extract color and texture features from retinal fundus images."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Callable, Iterable, cast

import cv2
import numpy as np
from skimage import feature


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
COLOR_HISTOGRAM_BINS = 8
GLCM_PROPERTIES = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation")
GLCM_DISTANCES = (1, 3)
GLCM_ANGLES = (0, math.pi / 4, math.pi / 2, 3 * math.pi / 4)
LBP_POINTS = 8
LBP_RADIUS = 1

graycomatrix: Callable[..., np.ndarray] = cast(
    Callable[..., np.ndarray],
    feature.graycomatrix,  # type: ignore[reportUnknownMemberType]
)
graycoprops: Callable[..., np.ndarray] = cast(
    Callable[..., np.ndarray],
    feature.graycoprops,  # type: ignore[reportUnknownMemberType]
)
local_binary_pattern: Callable[..., np.ndarray] = cast(
    Callable[..., np.ndarray],
    feature.local_binary_pattern,  # type: ignore[reportUnknownMemberType]
)


def _feature_columns() -> list[str]:
    columns = [
        f"{space}_{channel}_{stat}"
        for space, channels in (
            ("rgb", ("r", "g", "b")),
            ("hsv", ("h", "s", "v")),
        )
        for channel in channels
        for stat in ("mean", "std")
    ]
    columns.extend(
        f"rgb_hist_{channel}_{index}"
        for channel in ("r", "g", "b")
        for index in range(COLOR_HISTOGRAM_BINS)
    )
    columns.extend(
        f"glcm_{prop}"
        for prop in GLCM_PROPERTIES
    )
    columns.extend(f"lbp_{index}" for index in range(LBP_POINTS + 2))
    return columns


FEATURE_COLUMNS = _feature_columns()


def _extract_features_from_image(
    image: np.ndarray, max_side: int
) -> dict[str, float]:
    if max_side < 1:
        raise ValueError("max_side must be a positive integer")

    height, width = image.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    if scale < 1.0:
        image = cv2.resize(
            image,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    features: dict[str, float] = {}

    for space, pixels, channels in (
        ("rgb", rgb, ("r", "g", "b")),
        ("hsv", hsv, ("h", "s", "v")),
    ):
        for index, channel in enumerate(channels):
            values = pixels[:, :, index].astype(np.float32)
            features[f"{space}_{channel}_mean"] = float(np.mean(values))
            features[f"{space}_{channel}_std"] = float(np.std(values))

    for index, channel in enumerate(("r", "g", "b")):
        histogram, _ = np.histogram(
            rgb[:, :, index], bins=COLOR_HISTOGRAM_BINS, range=(0, 256)
        )
        normalized = histogram.astype(np.float64) / histogram.sum()
        for bin_index, value in enumerate(normalized):
            features[f"rgb_hist_{channel}_{bin_index}"] = float(value)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    quantized_gray = (gray.astype(np.uint8) // 32).astype(np.uint8)
    glcm = graycomatrix(
        quantized_gray,
        distances=GLCM_DISTANCES,
        angles=GLCM_ANGLES,
        levels=8,
        symmetric=True,
        normed=True,
    )
    for prop in GLCM_PROPERTIES:
        features[f"glcm_{prop}"] = float(np.mean(graycoprops(glcm, prop)))

    lbp = local_binary_pattern(gray, LBP_POINTS, LBP_RADIUS, method="uniform")
    lbp_histogram, _ = np.histogram(
        lbp, bins=np.arange(0, LBP_POINTS + 3), range=(0, LBP_POINTS + 2)
    )
    lbp_normalized = lbp_histogram.astype(np.float64) / lbp_histogram.sum()
    for index, value in enumerate(lbp_normalized):
        features[f"lbp_{index}"] = float(value)

    return features


def extract_features(image_path: Path, max_side: int = 512) -> dict[str, float]:
    """Extract color statistics, color histograms, GLCM, and LBP features."""
    if max_side < 1:
        raise ValueError("max_side must be a positive integer")

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unable to read image: {image_path}")
    return _extract_features_from_image(image, max_side)


def extract_features_from_bytes(
    image_bytes: bytes, max_side: int = 512
) -> dict[str, float]:
    """Extract the same features from encoded image bytes, such as an upload."""
    if max_side < 1:
        raise ValueError("max_side must be a positive integer")

    encoded_image = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(encoded_image, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Unable to decode the uploaded image")
    return _extract_features_from_image(image, max_side)


def _load_manifest(manifest_path: Path) -> list[tuple[str, str | None]]:
    with manifest_path.open("r", newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        if not reader.fieldnames or "id_code" not in reader.fieldnames:
            raise ValueError(f"{manifest_path} must contain an 'id_code' column")

        rows: list[tuple[str, str | None]] = []
        for row_number, row in enumerate(reader, start=2):
            image_id = (row.get("id_code") or "").strip()
            if not image_id:
                raise ValueError(
                    f"{manifest_path} has an empty id_code on row {row_number}"
                )
            diagnosis = (row.get("diagnosis") or "").strip() or None
            rows.append((image_id, diagnosis))
        return rows


def _image_files(image_dir: Path) -> Iterable[Path]:
    return sorted(
        path
        for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def _resolve_manifest_images(
    image_dir: Path, rows: list[tuple[str, str | None]]
) -> list[tuple[str, str | None, Path]]:
    available = {path.stem: path for path in _image_files(image_dir)}
    resolved: list[tuple[str, str | None, Path]] = []
    missing: list[str] = []
    for image_id, diagnosis in rows:
        image_path = available.get(image_id)
        if image_path is None:
            missing.append(image_id)
        else:
            resolved.append((image_id, diagnosis, image_path))
    if missing:
        preview = ", ".join(missing[:5])
        more = " ..." if len(missing) > 5 else ""
        raise FileNotFoundError(
            f"{len(missing)} manifest image(s) were not found in {image_dir}: "
            f"{preview}{more}"
        )
    return resolved


def extract_dataset(
    image_dir: Path, output_path: Path, manifest_path: Path | None, max_side: int
) -> int:
    if not image_dir.is_dir():
        raise NotADirectoryError(f"Image directory does not exist: {image_dir}")

    if manifest_path is None:
        records = [(path.stem, None, path) for path in _image_files(image_dir)]
    else:
        rows = _load_manifest(manifest_path)
        records = _resolve_manifest_images(image_dir, rows)

    if not records:
        raise ValueError(f"No supported images found in {image_dir}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["id_code", "diagnosis", *FEATURE_COLUMNS]
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for image_id, diagnosis, image_path in records:
            writer.writerow(
                {
                    "id_code": image_id,
                    "diagnosis": diagnosis or "",
                    **extract_features(image_path, max_side=max_side),
                }
            )
    return len(records)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract color and texture features from retinal images."
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=Path("archive/train_images/train_images"),
        help="Directory containing image files (default: %(default)s)",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        help="Optional CSV with id_code and, optionally, diagnosis columns",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("features.csv"),
        help="Output CSV path (default: %(default)s)",
    )
    parser.add_argument(
        "--max-side",
        type=int,
        default=512,
        help="Maximum image side length used for extraction (default: %(default)s)",
    )
    args = parser.parse_args()

    count = extract_dataset(args.image_dir, args.output, args.manifest, args.max_side)
    print(f"Extracted features for {count} image(s) to {args.output}")


if __name__ == "__main__":
    main()
