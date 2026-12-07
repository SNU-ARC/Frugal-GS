#!/usr/bin/env python3
"""Prepare and validate COLMAP datasets used by the final experiments."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
MODEL_FILES = ("cameras", "images", "points3D")


@dataclass(frozen=True)
class ColmapImage:
    image_id: int
    pose: tuple[str, ...]
    camera_id: int
    name: str
    observations: str


@dataclass(frozen=True)
class ColmapPoint:
    point_id: int
    attributes: tuple[str, ...]
    track: tuple[tuple[int, int], ...]


def fail(message: str) -> None:
    raise SystemExit(f"error: {message}")


def image_paths(directory: Path) -> list[Path]:
    if not directory.is_dir():
        fail(f"image directory does not exist: {directory}")
    paths = sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not paths:
        fail(f"no supported images found in: {directory}")
    return paths


def model_format(directory: Path) -> str | None:
    if all((directory / f"{name}.txt").is_file() for name in MODEL_FILES):
        return "TXT"
    if all((directory / f"{name}.bin").is_file() for name in MODEL_FILES):
        return "BIN"
    return None


def run_colmap_converter(input_dir: Path, output_dir: Path, output_type: str) -> None:
    executable = shutil.which("colmap")
    if executable is None:
        fail("COLMAP is required to convert a binary or text sparse model")
    output_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            executable,
            "model_converter",
            "--input_path",
            str(input_dir),
            "--output_path",
            str(output_dir),
            "--output_type",
            output_type,
        ],
        check=True,
    )


def materialize_text_model(model_dir: Path, temporary_root: Path, label: str) -> Path:
    model_dir = model_dir.resolve()
    fmt = model_format(model_dir)
    if fmt is None:
        fail(f"incomplete COLMAP model: {model_dir}")
    if fmt == "TXT":
        return model_dir
    output = temporary_root / label
    run_colmap_converter(model_dir, output, "TXT")
    return output


def parse_images_txt(path: Path) -> list[ColmapImage]:
    lines = path.read_text(encoding="utf-8").splitlines()
    records: list[ColmapImage] = []
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        index += 1
        if not line or line.startswith("#"):
            continue
        tokens = line.split()
        if len(tokens) != 10:
            fail(f"invalid COLMAP image record in {path}: {line}")
        if index >= len(lines):
            fail(f"missing observations line after image record in {path}")
        observations = lines[index].strip()
        index += 1
        if len(observations.split()) % 3:
            fail(f"invalid COLMAP observations in {path}: {observations}")
        records.append(
            ColmapImage(
                image_id=int(tokens[0]),
                pose=tuple(tokens[1:8]),
                camera_id=int(tokens[8]),
                name=tokens[9],
                observations=observations,
            )
        )
    if not records:
        fail(f"no image records found in: {path}")
    if len(records) != len({record.image_id for record in records}):
        fail(f"duplicate image IDs in: {path}")
    return records


def parse_cameras_txt(path: Path) -> dict[int, tuple]:
    result: dict[int, tuple] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            tokens = stripped.split()
            if len(tokens) < 5:
                fail(f"invalid COLMAP camera record in {path}: {line}")
            camera_id = int(tokens[0])
            if camera_id in result:
                fail(f"duplicate camera ID {camera_id} in {path}")
            result[camera_id] = (
                tokens[1], int(tokens[2]), int(tokens[3]),
                tuple(float(value) for value in tokens[4:]),
            )
    if not result:
        fail(f"no cameras found in: {path}")
    return result


def parse_points_txt(path: Path) -> dict[int, ColmapPoint]:
    result: dict[int, ColmapPoint] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        tokens = line.split()
        if len(tokens) < 8 or (len(tokens) - 8) % 2:
            fail(f"invalid COLMAP point record in {path}: {line}")
        point_id = int(tokens[0])
        if point_id < 0 or point_id in result:
            fail(f"invalid or duplicate point ID {point_id} in {path}")
        result[point_id] = ColmapPoint(
            point_id=point_id,
            attributes=tuple(tokens[1:8]),
            track=tuple(
                (int(tokens[index]), int(tokens[index + 1]))
                for index in range(8, len(tokens), 2)
            ),
        )
    return result


def observations(record: ColmapImage) -> list[tuple[str, str, int]]:
    tokens = record.observations.split()
    return [
        (tokens[index], tokens[index + 1], int(tokens[index + 2]))
        for index in range(0, len(tokens), 3)
    ]


def merge_records(
    train_records: list[ColmapImage],
    validation_records: list[ColmapImage],
    train_points: dict[int, ColmapPoint],
    validation_points: dict[int, ColmapPoint],
) -> tuple[list[ColmapImage], dict[int, ColmapPoint]]:
    # Point IDs are local to a reconstruction. Keep a validation association
    # only when its ID and 3D position identify the same retained train point.
    shared_points = {
        point_id for point_id, point in validation_points.items()
        if point_id in train_points
        and tuple(map(float, point.attributes[:3]))
        == tuple(map(float, train_points[point_id].attributes[:3]))
    }
    tracks: dict[int, list[tuple[int, int]]] = {
        point_id: [] for point_id in train_points
    }
    merged = []
    for new_id, record in enumerate(train_records + validation_records, start=1):
        is_validation = new_id > len(train_records)
        updated_observations = []
        for point2d_index, (x, y, point_id) in enumerate(observations(record)):
            if point_id < -1:
                fail(f"invalid point ID {point_id} in image {record.name}")
            if is_validation and point_id not in shared_points:
                point_id = -1
            if point_id != -1:
                if point_id not in train_points:
                    fail(f"image {record.name} references absent train point {point_id}")
                tracks[point_id].append((new_id, point2d_index))
            updated_observations.extend((x, y, str(point_id)))
        merged.append(replace(
            record, image_id=new_id, observations=" ".join(updated_observations)
        ))
    points = {
        point_id: replace(point, track=tuple(tracks[point_id]))
        for point_id, point in train_points.items()
    }
    return merged, points


def write_points_txt(path: Path, points: dict[int, ColmapPoint]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("# POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        for point in points.values():
            values = [str(point.point_id), *point.attributes]
            values.extend(str(value) for pair in point.track for value in pair)
            handle.write(" ".join(values) + "\n")


def write_images_txt(path: Path, records: list[ColmapImage]) -> None:
    observation_count = sum(
        len(record.observations.split()) // 3 for record in records
    )
    mean_observations = observation_count / len(records)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("# Image list with two lines of data per image:\n")
        handle.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        handle.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
        handle.write(
            f"# Number of images: {len(records)}, "
            f"mean observations per image: {mean_observations:.6f}\n"
        )
        for record in records:
            pose = " ".join(record.pose)
            handle.write(
                f"{record.image_id} {pose} {record.camera_id} {record.name}\n"
            )
            handle.write(f"{record.observations}\n")


def copy_split_images(
    records: list[ColmapImage], source_dir: Path, output_dir: Path
) -> None:
    for record in records:
        source = source_dir / record.name
        destination = output_dir / record.name
        if not source.is_file():
            fail(f"COLMAP image is missing from the image directory: {source}")
        if destination.exists():
            fail(f"duplicate train/validation image name: {record.name}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def command_merge(args: argparse.Namespace) -> None:
    output = args.output.resolve()
    if output.exists() and not output.is_dir():
        fail(f"output path is not a directory: {output}")
    if output.exists() and any(output.iterdir()):
        fail(f"output directory is not empty: {output}")

    with tempfile.TemporaryDirectory(prefix="prepare-colmap-") as temporary:
        temporary_root = Path(temporary)
        train_model = materialize_text_model(
            args.train_model, temporary_root, "train"
        )
        validation_model = materialize_text_model(
            args.validation_model, temporary_root, "validation"
        )
        train_records = parse_images_txt(train_model / "images.txt")
        validation_records = parse_images_txt(validation_model / "images.txt")

        train_cameras = parse_cameras_txt(train_model / "cameras.txt")
        validation_cameras = parse_cameras_txt(validation_model / "cameras.txt")
        referenced_camera_ids = {
            record.camera_id for record in train_records + validation_records
        }
        missing_camera_ids = referenced_camera_ids - train_cameras.keys()
        if missing_camera_ids:
            fail(
                "the validation split references cameras absent from the train "
                f"model: {sorted(missing_camera_ids)}"
            )
        for record in validation_records:
            if validation_cameras.get(record.camera_id) != train_cameras[record.camera_id]:
                fail(
                    f"camera {record.camera_id} differs between train and validation "
                    "models; the splits must share camera definitions"
                )

        names = [record.name for record in train_records + validation_records]
        if len(names) != len(set(names)):
            fail("train and validation COLMAP models contain duplicate image names")

        merged_records, merged_points = merge_records(
            train_records, validation_records,
            parse_points_txt(train_model / "points3D.txt"),
            parse_points_txt(validation_model / "points3D.txt"),
        )

        images_dir = output / "images"
        sparse_dir = output / "sparse" / "0"
        images_dir.mkdir(parents=True, exist_ok=True)
        sparse_dir.mkdir(parents=True, exist_ok=True)
        copy_split_images(train_records, args.train_images, images_dir)
        copy_split_images(validation_records, args.validation_images, images_dir)

        shutil.copy2(train_model / "cameras.txt", sparse_dir / "cameras.txt")
        write_points_txt(sparse_dir / "points3D.txt", merged_points)
        write_images_txt(sparse_dir / "images.txt", merged_records)

        if args.binary:
            binary_dir = temporary_root / "binary"
            run_colmap_converter(sparse_dir, binary_dir, "BIN")
            for name in MODEL_FILES:
                shutil.copy2(binary_dir / f"{name}.bin", sparse_dir / f"{name}.bin")

    print(
        f"Prepared {len(train_records)} train and "
        f"{len(validation_records)} validation images in {output}"
    )


def factor_label(factor: float) -> str:
    return f"{factor:g}"


def command_downsample(args: argparse.Namespace) -> None:
    try:
        from PIL import Image
    except ImportError:
        fail("Pillow is required for image downsampling")

    if args.factor <= 1:
        fail("--factor must be greater than 1")
    source_dir = args.images.resolve()
    output_dir = (
        args.output.resolve()
        if args.output
        else source_dir.parent / f"{source_dir.name}_{factor_label(args.factor)}"
    )
    if output_dir == source_dir:
        fail("the output directory must differ from the source directory")

    paths = image_paths(source_dir)
    completed = 0
    for source in paths:
        relative = source.relative_to(source_dir)
        destination = output_dir / relative
        if destination.exists() and not args.overwrite:
            completed += 1
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(source) as image:
            width = max(1, round(image.width / args.factor))
            height = max(1, round(image.height / args.factor))
            resized = image.resize((width, height), Image.Resampling.BICUBIC)
            save_options = {}
            if destination.suffix.lower() in {".jpg", ".jpeg"}:
                if resized.mode not in {"L", "RGB", "CMYK"}:
                    resized = resized.convert("RGB")
                save_options = {"quality": args.jpeg_quality, "subsampling": 0}
            resized.save(destination, **save_options)
        completed += 1
    print(
        f"Prepared {completed} images at factor {factor_label(args.factor)} "
        f"in {output_dir}"
    )


def command_validate(args: argparse.Namespace) -> None:
    scene = args.scene.resolve()
    images_dir = scene / args.images
    sparse_dir = scene / "sparse" / "0"
    paths = image_paths(images_dir)
    fmt = model_format(sparse_dir)
    if fmt is None:
        fail(f"missing or incomplete COLMAP model: {sparse_dir}")

    with tempfile.TemporaryDirectory(prefix="validate-colmap-") as temporary:
        text_model = materialize_text_model(
            sparse_dir, Path(temporary), "model"
        )
        records = parse_images_txt(text_model / "images.txt")
        names = {path.relative_to(images_dir).as_posix() for path in paths}
        referenced = {record.name for record in records}
        missing = sorted(referenced - names)
        if missing:
            preview = ", ".join(missing[:5])
            fail(f"{len(missing)} COLMAP images are missing; first entries: {preview}")
        duplicate_ids = len(records) != len({record.image_id for record in records})
        if duplicate_ids:
            fail("the COLMAP model contains duplicate image IDs")

    print(
        f"PASS: {scene} contains {len(paths)} images and "
        f"{len(records)} registered COLMAP views ({fmt})"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    merge = subparsers.add_parser(
        "merge-colmap-splits",
        help="merge train and validation images using the train camera/point model",
    )
    merge.add_argument("--train-images", type=Path, required=True)
    merge.add_argument("--validation-images", type=Path, required=True)
    merge.add_argument("--train-model", type=Path, required=True)
    merge.add_argument("--validation-model", type=Path, required=True)
    merge.add_argument("--output", type=Path, required=True)
    merge.add_argument(
        "--binary",
        action="store_true",
        help="also generate a binary COLMAP model",
    )
    merge.set_defaults(function=command_merge)

    downsample = subparsers.add_parser(
        "downsample", help="create a resolution-scaled image directory"
    )
    downsample.add_argument("--images", type=Path, required=True)
    downsample.add_argument("--factor", type=float, required=True)
    downsample.add_argument("--output", type=Path)
    downsample.add_argument("--overwrite", action="store_true")
    downsample.add_argument("--jpeg-quality", type=int, default=95)
    downsample.set_defaults(function=command_downsample)

    validate = subparsers.add_parser(
        "validate", help="validate a prepared COLMAP scene"
    )
    validate.add_argument("--scene", type=Path, required=True)
    validate.add_argument("--images", default="images")
    validate.set_defaults(function=command_validate)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
