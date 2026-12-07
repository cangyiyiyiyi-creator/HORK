"""Create resumable 0.05 degree daily archives for four Chinese regimes.

The current national inputs contain filtered point centres, not L2 footprint
corners.  This script therefore creates the controlled first-stage dataset and
records that limitation in metadata.  A later footprint pipeline must produce
a separate dataset version rather than silently replacing these files.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import re
import time
import zipfile

import numpy as np
from netCDF4 import Dataset

from research_v3.protocol import REGIONS, write_protocol


VARIABLES = ("field_linear", "count", "qa", "cloud")


def _array(dataset: Dataset, name: str) -> np.ndarray:
    return np.asarray(np.ma.filled(dataset[name][:], np.nan), dtype=np.float64)


def _zip_members(archive: zipfile.ZipFile) -> dict[str, str]:
    result = {}
    for name in archive.namelist():
        match = re.search(r"tropomi_no2_(20\d{6})_IQR_grid\.nc$", name)
        if match:
            result[match.group(1)] = name
    return result


def _grid(region, resolution: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lat_edges = np.arange(region.lat_min, region.lat_max + resolution/2, resolution)
    lon_edges = np.arange(region.lon_min, region.lon_max + resolution/2, resolution)
    lat = ((lat_edges[:-1] + lat_edges[1:])/2).astype(np.float32)
    lon = ((lon_edges[:-1] + lon_edges[1:])/2).astype(np.float32)
    return lat, lon, lat_edges, lon_edges


def _mean_grid(y, x, value, good, lat_edges, lon_edges):
    number = np.histogram2d(y[good], x[good], bins=(lat_edges, lon_edges))[0]
    total = np.histogram2d(y[good], x[good], bins=(lat_edges, lon_edges), weights=value[good])[0]
    mean = np.full(number.shape, np.nan, dtype=np.float32)
    np.divide(total, number, out=mean, where=number > 0)
    return mean, number


def _create_region(root: Path, region, days: int, resolution: float):
    folder = root / region.key
    folder.mkdir()
    lat, lon, lat_edges, lon_edges = _grid(region, resolution)
    shape = (days, len(lat), len(lon))
    arrays = {
        "field_linear": np.lib.format.open_memmap(folder/"field_linear.npy", "w+", np.float32, shape),
        "count": np.lib.format.open_memmap(folder/"count.npy", "w+", np.uint16, shape),
        "qa": np.lib.format.open_memmap(folder/"qa.npy", "w+", np.float32, shape),
        "cloud": np.lib.format.open_memmap(folder/"cloud.npy", "w+", np.float32, shape),
    }
    np.save(folder/"lat.npy", lat); np.save(folder/"lon.npy", lon)
    metadata = {
        "region": region.__dict__, "resolution_degrees": resolution,
        "grid_shape": [len(lat), len(lon)], "days": days,
        "source_geometry": "filtered point centres",
        "aggregation": "point-centre arithmetic binning",
        "footprint_warning": "Not area-weighted L2 footprint oversampling.",
        "units": "1e15 molecules/cm2",
    }
    (folder/"metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return arrays, (lat_edges, lon_edges)


def _open_region(root: Path, region, resolution: float):
    folder = root/region.key
    lat = np.load(folder/"lat.npy"); lon = np.load(folder/"lon.npy")
    arrays = {name: np.lib.format.open_memmap(folder/f"{name}.npy", "r+") for name in VARIABLES}
    _, _, lat_edges, lon_edges = _grid(region, resolution)
    if arrays["field_linear"].shape[1:] != (len(lat), len(lon)):
        raise RuntimeError(f"grid mismatch while resuming {region.key}")
    return arrays, (lat_edges, lon_edges)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--out", default="RESEARCH/data/q1_multiregion_point_v1")
    parser.add_argument("--years", default="2021,2022,2023,2024,2025")
    parser.add_argument("--regions", default=",".join(REGIONS))
    parser.add_argument("--resolution", type=float, default=0.05)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    source_root = Path(args.root)
    output = Path(args.out)
    years = [int(value) for value in args.years.split(",")]
    region_keys = [value.strip() for value in args.regions.split(",")]
    regions = [REGIONS[key] for key in region_keys]
    dates = np.arange(np.datetime64(f"{min(years)}-01-01"), np.datetime64(f"{max(years)+1}-01-01"))
    progress_path = output/"progress.json"

    if args.resume:
        if not progress_path.exists():
            raise FileNotFoundError("--resume requested but progress.json does not exist")
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if progress["years"] != years or progress["regions"] != region_keys:
            raise RuntimeError("resume arguments differ from the existing dataset")
        region_data = {region.key: _open_region(output, region, args.resolution) for region in regions}
        begin = int(progress["completed_index"])+1
    else:
        output.mkdir(parents=True, exist_ok=False)
        np.save(output/"dates.npy", dates.astype("datetime64[D]"))
        write_protocol(output/"protocol.json")
        region_data = {region.key: _create_region(output, region, len(dates), args.resolution)
                       for region in regions}
        progress = {"version": "q1-multiregion-point-v1", "years": years, "regions": region_keys,
                    "completed_index": -1, "complete": False}
        progress_path.write_text(json.dumps(progress, indent=2), encoding="utf-8")
        begin = 0

    started = time.monotonic()
    missing_sources = []
    with ExitStack() as stack:
        archives = {}; members = {}
        for year in years:
            archive_path = source_root/f"China_mainland_{year}_IQR_filtered.zip"
            if archive_path.exists():
                archives[year] = stack.enter_context(zipfile.ZipFile(archive_path))
                members[year] = _zip_members(archives[year])

        for index in range(begin, len(dates)):
            key = str(dates[index]).replace("-", "")
            year = int(key[:4])
            dataset = None
            try:
                if year in archives and key in members[year]:
                    dataset = Dataset("memory.nc", memory=archives[year].read(members[year][key]))
                else:
                    path = source_root/f"China_mainland_{year}_IQR_filtered"/f"tropomi_no2_{key}_IQR_grid.nc"
                    if path.exists():
                        dataset = Dataset(path)
                if dataset is None:
                    missing_sources.append(str(dates[index]))
                    y = x = no2 = quality = cloud = np.empty(0)
                else:
                    y = _array(dataset, "lat"); x = _array(dataset, "lon")
                    no2 = _array(dataset, "no2_total_column")*6.02214e4
                    quality = _array(dataset, "qa_value"); cloud = _array(dataset, "cloud")

                for region in regions:
                    arrays, (lat_edges, lon_edges) = region_data[region.key]
                    arrays["field_linear"][index].fill(np.nan)
                    arrays["qa"][index].fill(np.nan)
                    arrays["cloud"][index].fill(np.nan)
                    arrays["count"][index].fill(0)
                    if dataset is None:
                        continue
                    inside = (np.isfinite(y) & np.isfinite(x) & np.isfinite(no2) &
                              (y >= region.lat_min) & (y <= region.lat_max) &
                              (x >= region.lon_min) & (x <= region.lon_max))
                    values, number = _mean_grid(y, x, no2, inside, lat_edges, lon_edges)
                    arrays["field_linear"][index] = values
                    arrays["count"][index] = np.minimum(number, np.iinfo(np.uint16).max).astype(np.uint16)
                    qa_values, _ = _mean_grid(y, x, quality, inside & np.isfinite(quality), lat_edges, lon_edges)
                    cloud_values, _ = _mean_grid(y, x, cloud, inside & np.isfinite(cloud), lat_edges, lon_edges)
                    arrays["qa"][index] = qa_values; arrays["cloud"][index] = cloud_values
            finally:
                if dataset is not None:
                    dataset.close()

            progress["completed_index"] = index
            if (index+1) % 10 == 0 or index+1 == len(dates):
                progress["last_date"] = str(dates[index])
                progress["elapsed_current_process_seconds"] = time.monotonic()-started
                progress_path.write_text(json.dumps(progress, indent=2), encoding="utf-8")
                for arrays, _ in region_data.values():
                    for array in arrays.values(): array.flush()
                print(f"days={index+1}/{len(dates)} date={dates[index]} elapsed={time.monotonic()-started:.1f}s", flush=True)

    progress.update(complete=True, missing_source_dates=missing_sources)
    # Hash the small provenance files. Multi-GB arrays are hashed by the final audit script.
    provenance = hashlib.sha256((output/"protocol.json").read_bytes()).hexdigest()
    progress["protocol_sha256"] = provenance
    progress_path.write_text(json.dumps(progress, indent=2), encoding="utf-8")
    print(json.dumps(progress, indent=2), flush=True)


if __name__ == "__main__":
    main()

