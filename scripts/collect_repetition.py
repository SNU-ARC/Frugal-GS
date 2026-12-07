#!/usr/bin/env python3
"""Collect one fixed-name repetition into summary.tsv and table.tsv."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import tempfile
from pathlib import Path


SCENES = (
    ("rubble", "Rubble", 21),
    ("building", "Building", 20),
    ("lfls", "LFLS", 108),
    ("sziit", "SZIIT", 122),
    ("sztu", "SZTU", 150),
    ("aerial", "Aerial", 741),
)
CLM_METHODS = (
    ("clm", "CLM"),
    ("clm_ldr", "CLM + LDR"),
    ("clm_asa", "CLM + ASA"),
    ("clm_ldr_asa", "CLM + LDR + ASA"),
)
GSPLAT_METHODS = (
    ("gs_scale", "GS-Scale"),
    ("gs_scale_asa", "GS-Scale + ASA"),
)

SUMMARY_FIELDS = (
    "dataset",
    "backend",
    "method",
    "variant",
    "status",
    "seed",
    "psnr",
    "ssim",
    "lpips",
    "stats_file",
    "result_dir",
    "log_file",
    "lpips_source",
)
TABLE_FIELDS = (
    "Dataset",
    "Backend",
    "Method",
    "Variant",
    "Seed",
    "PSNR",
    "SSIM",
    "LPIPS",
    "Status",
    "Results",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--clm-seed", type=int, required=True)
    parser.add_argument("--gsplat-seed", type=int, required=True)
    parser.add_argument("--require-complete", action="store_true")
    return parser.parse_args()


def read_json(path: Path) -> dict[str, object]:
    try:
        with path.open() as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def find_stats(result_dir: Path, backend: str) -> Path | None:
    if backend == "CLM-GS":
        preferred = result_dir / "stats" / "test_step200000.json"
        return preferred if preferred.is_file() else None
    else:
        preferred = result_dir / "stats" / "val_step199999.json"
        return preferred if preferred.is_file() else None


def metric(data: dict[str, object], name: str) -> str:
    value = data.get(name, "")
    return "" if value is None else str(value)


def atomic_tsv(path: Path, fields: tuple[str, ...], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", newline="") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=fields, delimiter="\t", lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    rows: list[dict[str, str]] = []
    table_rows: list[dict[str, str]] = []

    for scene, dataset, expected_cameras in SCENES:
        configurations = [
            ("clm", "CLM-GS", variant, method, args.clm_seed)
            for variant, method in CLM_METHODS
        ] + [
            ("gsplat", "gsplat", variant, method, args.gsplat_seed)
            for variant, method in GSPLAT_METHODS
        ]

        for backend_dir, backend, variant, method, seed in configurations:
            result_dir = run_dir / "results" / backend_dir / scene / variant
            log_file = run_dir / "logs" / backend_dir / scene / f"{variant}.log"
            stats_file = find_stats(result_dir, backend)
            stats = read_json(stats_file) if stats_file else {}
            psnr = metric(stats, "psnr")
            ssim = metric(stats, "ssim")
            lpips = metric(stats, "lpips")
            lpips_source = stats_file
            valid_metrics = False
            try:
                valid_metrics = all(
                    math.isfinite(float(value)) for value in (psnr, ssim, lpips)
                )
                if backend == "CLM-GS":
                    valid_metrics = (
                        valid_metrics
                        and int(stats["num_cameras"]) == expected_cameras
                    )
            except (KeyError, TypeError, ValueError):
                valid_metrics = False

            if backend == "gsplat" and stats_file:
                render_count = len(
                    list((result_dir / "renders").glob("val_step199999_*.png"))
                )
                valid_metrics = valid_metrics and render_count == expected_cameras

            status = "ok" if valid_metrics else "not_run"

            row = {
                "dataset": dataset,
                "backend": backend,
                "method": method,
                "variant": variant,
                "status": status,
                "seed": str(seed),
                "psnr": psnr,
                "ssim": ssim,
                "lpips": lpips,
                "stats_file": str(stats_file) if stats_file else "",
                "result_dir": str(result_dir),
                "log_file": str(log_file),
                "lpips_source": str(lpips_source) if lpips_source else "",
            }
            rows.append(row)
            table_rows.append(
                {
                    "Dataset": dataset,
                    "Backend": backend,
                    "Method": method,
                    "Variant": variant,
                    "Seed": str(seed),
                    "PSNR": f"{float(psnr):.3f}" if psnr else "",
                    "SSIM": f"{float(ssim):.3f}" if ssim else "",
                    "LPIPS": f"{float(lpips):.3f}" if lpips else "",
                    "Status": status,
                    "Results": str(result_dir),
                }
            )

    if len(rows) != 36:
        raise ValueError(f"expected 36 rows, got {len(rows)}")
    atomic_tsv(run_dir / "summary.tsv", SUMMARY_FIELDS, rows)
    atomic_tsv(run_dir / "table.tsv", TABLE_FIELDS, table_rows)

    incomplete = [
        f"{row['dataset']}/{row['backend']}/{row['variant']}:{row['status']}"
        for row in rows
        if row["status"] != "ok"
    ]
    print(f"Summary: {run_dir / 'summary.tsv'} (ok={36 - len(incomplete)}/36)")
    if incomplete:
        print("Incomplete: " + ", ".join(incomplete))
        if args.require_complete:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
