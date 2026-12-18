# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import asyncio
import os
import pathlib
import shutil
import struct
import uuid
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

import numpy as np
import pandas as pd
import pyarrow as pa
from loguru import logger

from earth2studio.data.utils import (
    _sync_async,
    datasource_cache_root,
    prep_data_inputs,
    radiance_to_bt,
)
from earth2studio.data.utils_eumetsat import (
    antenna_temperature,
    deduplicate_footprints,
)
from earth2studio.data.utils_ncep import (
    PUBLICATION_TIME_FIELD,
    _validate_layout,
    published_in_window,
    resolve_output_schema,
    sat_wide_output_schema,
    sat_wide_table,
    search_bounds,
    to_dataframe,
)
from earth2studio.data.utils_ncep import (
    publication_ns as _publication_ns,
)
from earth2studio.lexicon import MetOpMHSLexicon
from earth2studio.lexicon.base import E2STUDIO_SCHEMA
from earth2studio.utils.imports import (
    OptionalDependencyFailure,
    check_optional_dependencies,
)
from earth2studio.utils.time import normalize_time_tolerance
from earth2studio.utils.type import TimeArray, TimeTolerance, VariableArray

try:
    import eumdac
except ImportError:
    OptionalDependencyFailure("data")
    eumdac = None  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# MHS EPS native binary format constants (MDR v10, 4316 bytes)
# Ref: EUMETSAT MHS PFS (TEN/97-229) and MetopDatasets.jl MHS_XXX_1B_V10.csv
# ---------------------------------------------------------------------------
_GRH_SIZE = 20  # Generic Record Header
_MDR_RECORD_CLASS = 8
_MDR_RECORD_SUBCLASS = 2
_MPHR_RECORD_CLASS = 1
_GIADR_RECORD_CLASS = 5
_GIADR_RADIANCE_SUBCLASS = 2  # GIADR-MHS-RADIANCE subclass

# MDR field offsets (relative to start of MDR record, i.e. including 20B GRH)
# The PFS CSV lists record offsets; payload offset = record_offset - 20.
_SCENE_RADIANCE_OFFSET = 83  # integer4, [5,90], SF=1e7 (mW/m²/sr/cm⁻¹)
_ANGULAR_RELATION_OFFSET = 2598  # integer2, [4,90], SF=1e2 (deg)
_EARTH_LOCATION_OFFSET = 3318  # integer4, [2,90], SF=1e4 (deg)
_TERRAIN_ELEVATION_OFFSET = 4128  # integer2, 90 (m)
_QUALITY_OFFSET = 2352  # bitst(32), scan-level quality indicator

_NUM_CHANNELS = 5
_NUM_FOVS = 90
_MDR_SIZE = 4316

# MHS scan timing
# MHS shares the same antenna assembly as AMSU-A on MetOp:
# 3 antenna revolutions per 8 seconds → scan period = 8/3 s ≈ 2.667 s
# 90 FOVs per scan → dwell per FOV ≈ 2.667/90 ≈ 29.6 ms
#
# Source: NOAA KLM User's Guide, Section 3.9 "MHS Instrument Description"
#   https://www.star.nesdis.noaa.gov/mirs/documents/0.0_NOAA_KLM_Users_Guide.pdf
_SCAN_PERIOD_S = 8.0 / 3.0  # 2.667 s per scan revolution
_FOV_DWELL_S = _SCAN_PERIOD_S / _NUM_FOVS  # ~29.6 ms per FOV step

# MHS central wavenumbers (cm⁻¹) per channel 1–5
# Frequency → wavenumber: ν(cm⁻¹) = f(GHz) / c(cm/s) × 1e9
#   where c = 29.9792458 GHz·cm.  So ν = f / 29.9792458.
#
# These are fallback values. The parser reads the actual wavenumbers from the
# GIADR-MHS-RADIANCE record in each product file (which may differ slightly
# per platform), and replaces these defaults at parse time.
_WAVENUMBERS = np.array(
    [
        89.0 / 29.9792458,  # Ch1: 89.0 GHz → 2.9687 cm⁻¹
        157.0 / 29.9792458,  # Ch2: 157.0 GHz → 5.2369 cm⁻¹
        183.311 / 29.9792458,  # Ch3: 183.311±1 GHz → 6.1146 cm⁻¹
        183.311 / 29.9792458,  # Ch4: 183.311±3 GHz → 6.1146 cm⁻¹
        190.311 / 29.9792458,  # Ch5: 190.311 GHz → 6.3481 cm⁻¹
    ],
    dtype=np.float64,
)

# Band correction coefficients A, B per channel
# These are fallback values; the parser reads the actual intercept/slope
# from the GIADR-MHS-RADIANCE record (T_corrected = intercept + slope * T*).
# For MetOp platforms, slope ≈ 1 and intercept ≈ 0 (near-identity).
_BAND_A = np.zeros(_NUM_CHANNELS, dtype=np.float64)
_BAND_B = np.ones(_NUM_CHANNELS, dtype=np.float64)

# GIADR-MHS-RADIANCE (subclass=2) field offsets for band correction parameters
# Record offsets from MHS PFS: CENTRAL_WAVENUMBER_H1 at byte 418, then
# (wavenumber, intercept, slope) × 5 channels, 12 bytes per channel.
# All are integer4 with SF=10^6.
_GIADR_RAD_BAND_OFFSET = 418  # record offset of CENTRAL_WAVENUMBER_H1
_GIADR_RAD_BAND_STRIDE = 12  # bytes per channel (wavenum + intercept + slope)

# Spacecraft ID mapping (same as AMSU-A — same satellite bus)
_SPACECRAFT_MAP = {
    "1": "metop-b",
    "2": "metop-a",
    "3": "metop-c",
    "4": "metop-sga1",
    "M01": "metop-b",
    "M02": "metop-a",
    "M03": "metop-c",
}

# Reverse map: user-facing lowercase → eumdac API display name
_EUMDAC_SAT_NAME = {
    "metop-a": "Metop-A",
    "metop-b": "Metop-B",
    "metop-c": "Metop-C",
    "metop-sga1": "Metop-SGA1",
}


def _parse_giadr_radiance(
    data: bytes, offset: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse GIADR-MHS-RADIANCE record for band correction parameters.

    Parameters
    ----------
    data : bytes
        Full file data
    offset : int
        Start of the GIADR record (including GRH)

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        (wavenumbers, intercepts, slopes) each of shape (5,) float64.
        wavenumbers in cm⁻¹, intercepts in K, slopes dimensionless.
    """
    wavenumbers = np.empty(_NUM_CHANNELS, dtype=np.float64)
    intercepts = np.empty(_NUM_CHANNELS, dtype=np.float64)
    slopes = np.empty(_NUM_CHANNELS, dtype=np.float64)

    for ch in range(_NUM_CHANNELS):
        base = offset + _GIADR_RAD_BAND_OFFSET + ch * _GIADR_RAD_BAND_STRIDE
        wn_raw = struct.unpack_from(">i", data, base)[0]
        intercept_raw = struct.unpack_from(">i", data, base + 4)[0]
        slope_raw = struct.unpack_from(">i", data, base + 8)[0]
        wavenumbers[ch] = wn_raw / 1e6  # SF=10^6
        intercepts[ch] = intercept_raw / 1e6
        slopes[ch] = slope_raw / 1e6

    return wavenumbers, intercepts, slopes


def _parse_mphr(data: bytes) -> dict[str, str]:
    """Parse the Main Product Header Record (ASCII key=value pairs).

    Parameters
    ----------
    data : bytes
        Raw MPHR record bytes (including GRH)

    Returns
    -------
    dict[str, str]
        Key-value pairs from the header
    """
    text = data[_GRH_SIZE:].decode("ascii", errors="replace")
    result: dict[str, str] = {}
    for line in text.split("\n"):
        line = line.strip()
        if "=" in line:
            key, _, val = line.partition("=")
            result[key.strip()] = val.strip()
    return result


def _parse_grh(data: bytes, offset: int = 0) -> tuple[int, int, int, int]:
    """Parse a Generic Record Header at the given offset.

    Returns
    -------
    tuple
        (record_class, instrument_group, record_subclass, record_size)
    """
    record_class = data[offset]
    instrument_group = data[offset + 1]
    record_subclass = data[offset + 2]
    record_size = struct.unpack_from(">I", data, offset + 4)[0]
    return record_class, instrument_group, record_subclass, record_size


def _parse_sensing_time(mphr: dict[str, str]) -> tuple[datetime, datetime]:
    """Extract sensing start/end times from MPHR.

    Parameters
    ----------
    mphr : dict[str, str]
        Parsed MPHR key-value pairs

    Returns
    -------
    tuple[datetime, datetime]
        (sensing_start, sensing_end) as naive UTC datetimes
    """
    fmt = "%Y%m%d%H%M%S"
    start_str = mphr.get("SENSING_START", "")
    end_str = mphr.get("SENSING_END", "")

    # The time string may have a 'Z' suffix or extra chars
    start = datetime.strptime(start_str[:14], fmt)
    end = datetime.strptime(end_str[:14], fmt)
    return start, end


def _parse_mhs_footprints(data: bytes) -> dict[str, Any] | None:
    """Parse an MHS Level 1B EPS native file into per-footprint arrays.

    Band correction parameters (central wavenumber, intercept, slope) are read
    from the GIADR-MHS-RADIANCE record embedded in each product file.

    Parameters
    ----------
    data : bytes
        Complete file contents of an MHS .nat file

    Returns
    -------
    dict[str, Any] | None
        Footprint columns (``time``, ``lat``, ``lon``, ``elev``, ``scan_angle``,
        ``scan_position``, ``scan_line``, ``solza``, ``solaza``, ``satellite_za``,
        ``satellite_aza``, ``quality``), the ``(footprint, 5)`` brightness
        temperatures under ``observation``, the channel ``wavenumber`` and the
        ``satellite`` name; None when the file holds no scans
    """
    file_size = len(data)
    offset = 0

    # Step 1: Parse MPHR (first record)
    if file_size < _GRH_SIZE:
        return None

    rc, _, _, rec_size = _parse_grh(data, 0)
    if rc != _MPHR_RECORD_CLASS or rec_size > file_size:
        logger.warning("First record is not MPHR (class={})", rc)
        return None

    mphr = _parse_mphr(data[:rec_size])

    spacecraft_id = mphr.get("SPACECRAFT_ID", "")
    satellite = _SPACECRAFT_MAP.get(spacecraft_id, f"metop-{spacecraft_id.lower()}")

    # Step 2: Scan all records — collect MDR offsets and parse GIADR
    offset = 0
    mdr_offsets: list[int] = []
    giadr_wavenumbers: np.ndarray | None = None
    giadr_intercepts: np.ndarray | None = None
    giadr_slopes: np.ndarray | None = None

    while offset + _GRH_SIZE <= file_size:
        rc, _, sc, rec_size = _parse_grh(data, offset)
        if rec_size < _GRH_SIZE or offset + rec_size > file_size:
            break
        if rc == _MDR_RECORD_CLASS and sc == _MDR_RECORD_SUBCLASS:
            mdr_offsets.append(offset)
        elif rc == _GIADR_RECORD_CLASS and sc == _GIADR_RADIANCE_SUBCLASS:
            # Parse GIADR-MHS-RADIANCE for band correction parameters
            giadr_wavenumbers, giadr_intercepts, giadr_slopes = _parse_giadr_radiance(
                data, offset
            )
        offset += rec_size

    n_scans = len(mdr_offsets)
    if n_scans == 0:
        logger.warning("No MDR records found in MHS file")
        return None

    # Use GIADR values if found, otherwise fall back to defaults
    wn = giadr_wavenumbers if giadr_wavenumbers is not None else _WAVENUMBERS
    band_a = giadr_intercepts if giadr_intercepts is not None else _BAND_A
    band_b = giadr_slopes if giadr_slopes is not None else _BAND_B

    # Step 3: Pre-allocate arrays for all scans × 90 FOVs
    n_obs = n_scans * _NUM_FOVS
    lats = np.empty(n_obs, dtype=np.float32)
    lons = np.empty(n_obs, dtype=np.float32)
    elevs = np.empty(n_obs, dtype=np.float32)
    solar_za = np.empty(n_obs, dtype=np.float32)
    sat_za = np.empty(n_obs, dtype=np.float32)
    solar_azi = np.empty(n_obs, dtype=np.float32)
    sat_azi = np.empty(n_obs, dtype=np.float32)
    # Radiances: (n_scans*90, 5) → brightness temps per channel
    radiances = np.empty((n_obs, _NUM_CHANNELS), dtype=np.float64)
    scan_times = np.empty(n_obs, dtype="datetime64[ns]")
    quality = np.empty(n_obs, dtype=np.uint16)

    # CDS epoch for per-scanline UTC time
    _CDS_EPOCH = datetime(2000, 1, 1)

    # Pre-compute per-FOV time offsets within a scan
    fov_offsets_ns = np.array(
        [np.timedelta64(int(i * _FOV_DWELL_S * 1e9), "ns") for i in range(_NUM_FOVS)]
    )

    for scan_idx, mdr_off in enumerate(mdr_offsets):
        base = scan_idx * _NUM_FOVS

        # Per-scanline UTC time from CDS short (6 bytes at record offset 22)
        # UTC_SL_TIME_DAY (uint16) + UTC_SL_TIME_MS (uint32)
        cds_day = struct.unpack_from(">H", data, mdr_off + 22)[0]
        cds_ms = struct.unpack_from(">I", data, mdr_off + 24)[0]
        scan_time = _CDS_EPOCH + timedelta(days=cds_day, milliseconds=cds_ms)
        scan_time_ns = np.datetime64(scan_time, "ns")
        scan_times[base : base + _NUM_FOVS] = scan_time_ns + fov_offsets_ns

        # SCENE_RADIANCE: integer4, [5,90] FOV-major, SF=1e7
        # Memory layout: (ch1_fov1, ch2_fov1, ..., ch5_fov1, ch1_fov2, ...)
        rad_off = mdr_off + _SCENE_RADIANCE_OFFSET
        raw_rad = struct.unpack_from(f">{_NUM_CHANNELS * _NUM_FOVS}i", data, rad_off)
        # Reshape to (90, 5) — 90 FOVs, 5 channels per FOV
        rad_array = np.array(raw_rad, dtype=np.float64).reshape(
            _NUM_FOVS, _NUM_CHANNELS
        )
        radiances[base : base + _NUM_FOVS, :] = rad_array / 1e7

        # ANGULAR_RELATION: integer2, [4,90], SF=1e2
        # Memory: (solza0,satza0,solazi0,satazi0, solza1,satza1,...)
        ang_off = mdr_off + _ANGULAR_RELATION_OFFSET
        raw_ang = struct.unpack_from(f">{4 * _NUM_FOVS}h", data, ang_off)
        ang = np.array(raw_ang, dtype=np.float32) / 100.0
        solar_za[base : base + _NUM_FOVS] = ang[0::4]
        sat_za[base : base + _NUM_FOVS] = ang[1::4]
        solar_azi[base : base + _NUM_FOVS] = ang[2::4]
        sat_azi[base : base + _NUM_FOVS] = ang[3::4]

        # EARTH_LOCATION: integer4, [2,90], SF=1e4
        # Memory: (lat0, lon0, lat1, lon1, ..., lat89, lon89)
        loc_off = mdr_off + _EARTH_LOCATION_OFFSET
        raw_loc = struct.unpack_from(f">{2 * _NUM_FOVS}i", data, loc_off)
        loc = np.array(raw_loc, dtype=np.float64) / 1e4
        lats[base : base + _NUM_FOVS] = loc[0::2].astype(np.float32)
        # Convert longitude from [-180, 180] to [0, 360]
        lon_vals = loc[1::2]
        lon_vals = np.where(lon_vals < 0, lon_vals + 360.0, lon_vals)
        lons[base : base + _NUM_FOVS] = lon_vals.astype(np.float32)

        # TERRAIN_ELEVATION: integer2, 90 at record offset 4128
        elev_off = mdr_off + _TERRAIN_ELEVATION_OFFSET
        raw_elev = struct.unpack_from(f">{_NUM_FOVS}h", data, elev_off)
        elevs[base : base + _NUM_FOVS] = np.array(raw_elev, dtype=np.float32)

        # QUALITY_INDICATOR: bitst(32) at record offset 2352, truncated to uint16
        mdr_qual = struct.unpack_from(">I", data, mdr_off + _QUALITY_OFFSET)[0]
        quality[base : base + _NUM_FOVS] = np.uint16(mdr_qual & 0xFFFF)

    # Step 4: Convert radiances to brightness temperatures per channel
    # All 5 MHS channels are used
    valid_channels = list(range(1, MetOpMHSLexicon.MHS_NUM_CHANNELS + 1))

    # Use channel-specific wavenumber and band correction (additive formula)
    wn_arr = wn if wn is not None else _WAVENUMBERS
    a_arr = band_a if band_a is not None else _BAND_A
    b_arr = band_b if band_b is not None else _BAND_B

    bt_arrays: dict[int, np.ndarray] = {}
    for ch_idx in valid_channels:
        ch_0 = ch_idx - 1  # 0-based index
        bt_arrays[ch_idx] = radiance_to_bt(
            radiances[:, ch_0],
            wn_arr[ch_0],
            band_correction=(a_arr[ch_0], b_arr[ch_0]),
            correction_formula="additive",
        )

    bt = np.stack([bt_arrays[ch] for ch in valid_channels], axis=1)
    return {
        "time": scan_times,
        "lat": lats,
        "lon": lons,
        "elev": elevs,
        "scan_angle": sat_za.copy(),  # scan angle ≈ sat zenith
        "scan_position": np.tile(np.arange(1, _NUM_FOVS + 1, dtype=np.uint16), n_scans),
        "scan_line": np.repeat(np.arange(1, n_scans + 1, dtype=np.uint32), _NUM_FOVS),
        "solza": solar_za,
        "solaza": solar_azi,
        "satellite_za": sat_za,
        "satellite_aza": sat_azi,
        "quality": quality,
        "observation": bt,
        "wavenumber": np.asarray(wn_arr[: len(valid_channels)], dtype=np.float64),
        "satellite": satellite,
    }


def _parse_native_mhs(data: bytes) -> pd.DataFrame:
    """Parse an MHS Level 1B EPS native format file.

    Extracts MDR (Measurement Data Record) scan lines and converts
    calibrated radiances to brightness temperatures.  Band correction
    parameters (central wavenumber, intercept, slope) are read from the
    GIADR-MHS-RADIANCE record embedded in each product file.

    Parameters
    ----------
    data : bytes
        Complete file contents of an MHS .nat file

    Returns
    -------
    pd.DataFrame
        One row per (scan_line, FOV, channel) observation with columns:
        time, class, lat, lon, elev, scan_angle, sensor_index, solza,
        solaza, satellite_za, satellite_aza, quality, satellite,
        observation, variable
    """
    footprints = _parse_mhs_footprints(data)
    if footprints is None:
        return pd.DataFrame()
    return _long_frame(footprints, "mhs")


def _long_frame(footprints: dict[str, Any], variable: str) -> pd.DataFrame:
    """Long frame, one row per footprint and channel (channel-major)."""
    n_channels = footprints["observation"].shape[1]
    n = len(footprints["lat"])

    def tile(name: str) -> np.ndarray:
        return np.tile(footprints[name], n_channels)

    df = pd.DataFrame(
        {
            "time": pd.to_datetime(tile("time")),
            "class": "rad",
            "lat": tile("lat"),
            "lon": tile("lon"),
            "elev": tile("elev"),
            "scan_angle": tile("scan_angle"),
            "scan_position": tile("scan_position"),
            "sensor_index": np.repeat(np.arange(1, n_channels + 1, dtype=np.uint16), n),
            "wavenumber": np.repeat(footprints["wavenumber"], n),
            "solza": tile("solza"),
            "solaza": tile("solaza"),
            "satellite_za": tile("satellite_za"),
            "satellite_aza": tile("satellite_aza"),
            "quality": tile("quality"),
            "satellite": footprints["satellite"],
            "observation": footprints["observation"].T.reshape(-1).astype(np.float32),
            "variable": variable,
        }
    )
    if "publication_time" in footprints:
        df["publication_time"] = pd.to_datetime(tile("publication_time"))

    # Drop rows with invalid geolocation or NaN observations
    df = df.dropna(subset=["observation", "lat", "lon"])
    df = df[(df["lat"] >= -90) & (df["lat"] <= 90)]

    return df


def _product_publication(product: Any) -> datetime | None:
    """Data Store publication time of an eumdac product (naive UTC), if known."""
    try:
        published = product.ingested
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(published, datetime):
        return None
    if published.tzinfo is not None:
        published = published.astimezone(timezone.utc).replace(tzinfo=None)
    return published


@check_optional_dependencies()
class MetOpMHS:
    """EUMETSAT MetOp MHS Level 1B brightness temperature observations.

    Microwave Humidity Sounder (MHS) is a 5-channel cross-track scanning
    microwave radiometer aboard the MetOp series of polar-orbiting satellites.
    It measures calibrated scene radiances at frequencies from 89 GHz to
    190.3 GHz, providing humidity profiles from the surface to the upper
    troposphere.

    MHS is the successor to AMSU-B and operates on MetOp-A (decommissioned
    2021), MetOp-B, and MetOp-C.  It will be replaced by the Microwave
    Sounder (MWS) on the MetOp Second Generation (MetOp-SG) satellites.

    The returned :class:`~pandas.DataFrame` has one row per FOV per channel,
    following the same convention as [`UFSObsSat`][earth2studio.data.UFSObsSat].
    The ``sensor_index`` column (1--5) identifies each channel.

    This data source downloads Level 1B products from the EUMETSAT Data Store
    and parses the EPS native binary format to extract brightness temperatures,
    geolocation, and viewing geometry for each field of view (FOV).

    Each scan line contains 90 FOVs with ~16 km spatial resolution at nadir.
    A typical orbit pass contains ~2300 scan lines.

    The scene radiances of EUMETSAT's Level 1B product are corrected for the
    antenna side lobes. The NCEP ``1bmhs`` dumps, the NNJA archive
    ([`NNJAObsSat`][earth2studio.data.NNJAObsSat]) and the models trained on it
    such as [`HealDAv2`][earth2studio.models.da.HealDAv2] carry the uncorrected
    antenna temperature, 0.1--0.4 K colder. ``antenna_temperature=True`` removes
    the correction with the CRTM antenna-correction coefficients GSI applies
    (``T_a = (A_earth + A_platform) T_b + A_space T_space``, per channel and field
    of view).

    ``layout="wide"`` returns one row per footprint in the column layout of a wide
    :class:`~earth2studio.data.NNJAObsSat` MHS frame (``scan_position`` is the
    FOV number 1--90, ``cycle_time`` the six-hourly GDAS cycle whose dump window
    holds the footprint), so it can stand in for the NNJA/GDAS stream of a
    near-real-time analysis. Both layouts carry ``publication_time``, the Data
    Store publication time of the product a footprint came from;
    ``search_tolerance`` bounds it relative to the requested time, as in
    [`WIS2ObsConv`][earth2studio.data.WIS2ObsConv], to reproduce the data a
    real-time run would have had at a cutoff. A footprint in several products is
    returned once, from the earliest published.

    Parameters
    ----------
    satellite : str, optional
        Satellite platform filter for product search. One of "metop-a",
        "metop-b", "metop-c", or None (all available). By default None.
    time_tolerance : TimeTolerance, optional
        Time tolerance window for filtering observations. Accepts a single
        value (symmetric ± window) or a tuple (lower, upper) for asymmetric
        windows, by default np.timedelta64(1, 'h')
    cache : bool, optional
        Cache data source on local memory, by default True
    verbose : bool, optional
        Print download progress and info, by default True
    async_timeout : int, optional
        Time in seconds after which download will be cancelled if not finished,
        by default 600
    antenna_temperature : bool, optional
        Return antenna temperature, as the NCEP/NNJA ``1bmhs`` dumps, instead of
        the antenna-corrected brightness temperature, by default False
    layout : {"long", "wide"}, optional
        ``"long"``: one row per FOV and channel; ``"wide"``: one row per FOV with the
        channels in fixed-size list columns, as a wide ``NNJAObsSat`` frame, by
        default "long"
    search_tolerance : TimeTolerance | None, optional
        Publication-time offsets from the requested time, independent of
        ``time_tolerance``: a product is read for a requested time only if its
        Data Store publication time lies in ``[time + lower, min(now, time +
        upper)]``. A timedelta gives symmetric bounds; a pair gives (lower, upper)
        offsets. By default None (no bound: every product published so far)

    Warning
    -------
    This is a remote data source and can potentially download a large amount
    of data to your local machine for large requests.

    Note
    ----
    Requires EUMETSAT Data Store credentials. Set the following environment
    variables:

    - ``EUMETSAT_CONSUMER_KEY``: Your EUMETSAT API consumer key
    - ``EUMETSAT_CONSUMER_SECRET``: Your EUMETSAT API consumer secret

    Register at https://eoportal.eumetsat.int/ to obtain credentials.

    Note
    ----
    Additional information on the data repository:

    - https://data.eumetsat.int/data/map/EO:EUM:DAT:METOP:MHSL1
    - https://user.eumetsat.int/s3/eup-strapi-media/pdf_atovsl1b_pg_8bbaa8ba48.pdf

    Note
    ----
    Binary format constants (MDR offsets, record size) are from the EUMETSAT
    MHS Product Format Specification (TEN/97-229, version 10) and verified
    against the MetopDatasets.jl CSV format descriptions.

    Badges
    ------
    region:global dataclass:observation product:sat provider:eumetsat
    """

    SOURCE_ID = "earth2studio.data.metop_mhs"
    COLLECTION_ID = "EO:EUM:DAT:METOP:MHSL1"
    VALID_SATELLITES = frozenset(["metop-a", "metop-b", "metop-c"])

    SCHEMA = pa.schema(
        [
            E2STUDIO_SCHEMA.field("time"),
            E2STUDIO_SCHEMA.field("class"),
            E2STUDIO_SCHEMA.field("lat"),
            E2STUDIO_SCHEMA.field("lon"),
            E2STUDIO_SCHEMA.field("elev"),
            E2STUDIO_SCHEMA.field("scan_angle"),
            E2STUDIO_SCHEMA.field("sensor_index"),
            E2STUDIO_SCHEMA.field("wavenumber"),
            E2STUDIO_SCHEMA.field("solza"),
            E2STUDIO_SCHEMA.field("solaza"),
            E2STUDIO_SCHEMA.field("satellite_za"),
            E2STUDIO_SCHEMA.field("satellite_aza"),
            E2STUDIO_SCHEMA.field("quality"),
            pa.field("satellite", pa.string()),
            pa.field("observation", pa.float32()),
            pa.field("variable", pa.string()),
            pa.field(
                "scan_position",
                pa.uint16(),
                nullable=True,
                metadata={"description": "Field-of-view number (1-90)"},
            ),
            PUBLICATION_TIME_FIELD,
        ]
    )

    def __init__(
        self,
        satellite: str | None = None,
        time_tolerance: TimeTolerance = np.timedelta64(1, "h"),
        cache: bool = True,
        verbose: bool = True,
        async_timeout: int = 600,
        antenna_temperature: bool = False,
        layout: Literal["long", "wide"] = "long",
        search_tolerance: TimeTolerance | None = None,
    ) -> None:
        if satellite is not None and satellite not in self.VALID_SATELLITES:
            raise ValueError(
                f"Invalid satellite '{satellite}'. "
                f"Valid options: {sorted(self.VALID_SATELLITES)}"
            )
        self._satellite = satellite
        # eumdac API expects title-case names (e.g. "Metop-B")
        self._eumdac_satellite = _EUMDAC_SAT_NAME[satellite] if satellite else None
        self._cache = cache
        self._verbose = verbose
        self._tmp_cache_hash: str | None = None
        self.async_timeout = async_timeout
        self._antenna_temperature = antenna_temperature
        self._layout = _validate_layout(layout)
        self._search_bounds = search_bounds(search_tolerance)

        lower, upper = normalize_time_tolerance(time_tolerance)
        self._tolerance_lower = pd.to_timedelta(lower).to_pytimedelta()
        self._tolerance_upper = pd.to_timedelta(upper).to_pytimedelta()

        # Validate credentials early
        self._consumer_key = os.environ.get("EUMETSAT_CONSUMER_KEY", "")
        self._consumer_secret = os.environ.get("EUMETSAT_CONSUMER_SECRET", "")
        if not self._consumer_key or not self._consumer_secret:
            logger.warning(
                "EUMETSAT_CONSUMER_KEY and/or EUMETSAT_CONSUMER_SECRET not set. "
                "Data fetching will fail."
            )

    def __call__(
        self,
        time: datetime | list[datetime] | TimeArray,
        variable: str | list[str] | VariableArray,
        fields: str | list[str] | pa.Schema | None = None,
    ) -> pd.DataFrame:
        """Function to get MHS brightness temperature observations.

        Parameters
        ----------
        time : datetime | list[datetime] | TimeArray
            Timestamps to return data for (UTC).
        variable : str | list[str] | VariableArray
            Variables to return. Must be in MetOpMHSLexicon
            (e.g. ``["mhs"]``).
        fields : str | list[str] | pa.Schema | None, optional
            Fields to include in output, by default None (all fields).

        Returns
        -------
        pd.DataFrame
            MHS observation data in long format with one row per FOV
            per channel.
        """
        try:
            df = _sync_async(
                self.fetch, time, variable, fields, timeout=self.async_timeout
            )
        finally:
            if not self._cache:
                shutil.rmtree(self.cache, ignore_errors=True)

        return df

    async def fetch(
        self,
        time: datetime | list[datetime] | TimeArray,
        variable: str | list[str] | VariableArray,
        fields: str | list[str] | pa.Schema | None = None,
    ) -> pd.DataFrame:
        """Async function to get MHS data.

        Parameters
        ----------
        time : datetime | list[datetime] | TimeArray
            Timestamps to return data for (UTC).
        variable : str | list[str] | VariableArray
            Variables to return. Must be in MetOpMHSLexicon
            (e.g. ``["mhs"]``).
        fields : str | list[str] | pa.Schema | None, optional
            Fields to include in output, by default None (all fields).

        Returns
        -------
        pd.DataFrame
            MHS observation data in long format with one row per FOV
            per channel.
        """
        time_list, variable_list = prep_data_inputs(time, variable)

        # Validate variables against lexicon
        for v in variable_list:
            if v not in MetOpMHSLexicon.VOCAB:
                raise KeyError(
                    f"Variable '{v}' not found in MetOpMHSLexicon. "
                    f"Available: {list(MetOpMHSLexicon.VOCAB.keys())}"
                )
        schema = self._output_schema(fields, variable_list)

        pathlib.Path(self.cache).mkdir(parents=True, exist_ok=True)

        # Compute overall time window for product search
        all_times = [
            t.replace(tzinfo=None) if hasattr(t, "tzinfo") and t.tzinfo else t
            for t in time_list
        ]
        dt_min = min(all_times) + self._tolerance_lower
        dt_max = max(all_times) + self._tolerance_upper
        now = datetime.now(timezone.utc).replace(tzinfo=None)

        def _published(published: datetime | None) -> bool:
            return any(
                published_in_window(published, t, self._search_bounds, now)
                for t in all_times
            )

        # Download products from EUMETSAT Data Store
        products = await asyncio.to_thread(
            self._download_products, dt_min, dt_max, _published
        )

        if not products:
            logger.warning(
                "No MHS products found for time range {} to {}", dt_min, dt_max
            )
            return self._empty_dataframe(schema)

        # Parse each product file, keeping the footprints in the window of a
        # requested time the product was published for
        footprints: list[dict[str, Any]] = []
        wavenumbers: dict[str, np.ndarray] = {}
        for product in products:
            fpath, published = (
                product if isinstance(product, tuple) else (product, None)
            )
            with open(fpath, "rb") as f:
                raw = f.read()
            parsed = _parse_mhs_footprints(raw)
            if parsed is None:
                continue
            satellite = parsed.pop("satellite")
            wavenumbers[satellite] = parsed.pop("wavenumber")
            obs_time = parsed["time"]
            keep = np.zeros(obs_time.size, dtype=bool)
            for t in all_times:
                if not published_in_window(published, t, self._search_bounds, now):
                    continue
                keep |= (obs_time >= np.datetime64(t + self._tolerance_lower)) & (
                    obs_time <= np.datetime64(t + self._tolerance_upper)
                )
            if not keep.any():
                continue
            if self._antenna_temperature:
                parsed["observation"] = antenna_temperature(
                    parsed["observation"], "mhs", satellite, parsed["scan_position"]
                )
            parsed["publication_time"] = np.full(
                obs_time.size, _publication_ns(published), dtype="datetime64[ns]"
            )
            parsed["satellite"] = np.full(obs_time.size, satellite)
            footprints.append({name: value[keep] for name, value in parsed.items()})

        # Overlapping products repeat scans; keep the earliest-published copy
        footprints = deduplicate_footprints(footprints)
        footprints = [fp for fp in footprints if len(fp["time"])]
        if not footprints:
            return self._empty_dataframe(schema)

        if self._layout == "wide":
            return self._compile_wide(footprints, schema, variable_list)

        frames = []
        for fp in footprints:
            for v in variable_list:
                satellite = str(fp["satellite"][0])
                frame = _long_frame(
                    {
                        **fp,
                        "satellite": satellite,
                        "wavenumber": wavenumbers[satellite],
                    },
                    v,
                )
                frames.append(frame)
        result = pd.concat(frames, ignore_index=True)

        # Select requested fields
        available_cols = [c for c in schema.names if c in result.columns]
        result = result[available_cols].reset_index(drop=True)

        return result

    def _output_schema(
        self, fields: str | list[str] | pa.Schema | None, variables: list[str]
    ) -> pa.Schema:
        """Output schema of ``variables`` for the source's layout."""
        if self._layout == "wide":
            return resolve_output_schema(
                sat_wide_output_schema("mhs", variables, None),
                fields,
                class_name=type(self).__name__,
            )
        return self.resolve_fields(fields)

    def _compile_wide(
        self,
        footprints: list[dict[str, Any]],
        schema: pa.Schema,
        variables: list[str],
    ) -> pd.DataFrame:
        """Wide output, one row per footprint, sorted by satellite and time."""
        tables = []
        for f in footprints:
            n = len(f["time"])
            columns = {
                name: value
                for name, value in f.items()
                if name not in ("observation", "quality")
            }
            columns["class"] = np.full(n, "rad")
            # Scan-level quality, the same for every channel
            quality = np.repeat(
                f["quality"].astype(np.uint32)[:, None], _NUM_CHANNELS, axis=1
            )
            tables.append(
                sat_wide_table(
                    schema, columns, {v: f["observation"] for v in variables}, quality
                )
            )
        table = pa.concat_tables(tables)
        table = table.sort_by([("satellite", "ascending"), ("time", "ascending")])
        return to_dataframe(table, schema, self.SOURCE_ID)

    def _download_products(
        self,
        dt_start: datetime,
        dt_end: datetime,
        published: Callable[[datetime | None], bool] | None = None,
    ) -> list[tuple[str, datetime | None]]:
        """Download MHS products from EUMETSAT Data Store.

        Parameters
        ----------
        dt_start : datetime
            Search window start (UTC)
        dt_end : datetime
            Search window end (UTC)
        published : Callable[[datetime | None], bool] | None, optional
            Predicate on a product's publication time; products it rejects are
            not downloaded, by default None (all)

        Returns
        -------
        list[tuple[str, datetime | None]]
            Paths to downloaded native format files with the products'
            publication times (naive UTC)
        """
        token = eumdac.AccessToken(
            credentials=(self._consumer_key, self._consumer_secret)
        )
        datastore = eumdac.DataStore(token)
        collection = datastore.get_collection(self.COLLECTION_ID)

        search_kwargs: dict = {
            "dtstart": dt_start,
            "dtend": dt_end,
        }
        if self._eumdac_satellite:
            # eumdac search API expects title-case satellite names
            search_kwargs["sat"] = self._eumdac_satellite

        products = collection.search(**search_kwargs)

        downloaded: list[tuple[str, datetime | None]] = []
        for product in products:
            publication = _product_publication(product)
            if published is not None and not published(publication):
                continue
            if self._verbose:
                logger.info(
                    "Downloading MHS product: {} ({}–{})",
                    product,
                    getattr(product, "sensing_start", "?"),
                    getattr(product, "sensing_end", "?"),
                )

            # Find the .nat file entry
            nat_entry = None
            try:
                entries = product.entries
                for entry in entries:
                    if str(entry).endswith(".nat"):
                        nat_entry = entry
                        break
            except Exception:  # noqa: S110
                pass

            # Download to cache
            cache_name = f"{product}.nat"
            cache_path = os.path.join(self.cache, cache_name)
            if os.path.isfile(cache_path):
                downloaded.append((cache_path, publication))
                continue

            try:
                with product.open(entry=nat_entry) as stream:
                    raw = stream.read()
                with open(cache_path, "wb") as f:
                    f.write(raw)
                downloaded.append((cache_path, publication))
            except Exception as exc:
                logger.warning("Failed to download product {}: {}", product, exc)

        return downloaded

    def _empty_dataframe(self, schema: pa.Schema) -> pd.DataFrame:
        """Create an empty DataFrame matching the schema.

        Parameters
        ----------
        schema : pa.Schema
            Target schema

        Returns
        -------
        pd.DataFrame
            Empty DataFrame with correct columns
        """
        if self._layout == "wide":
            return to_dataframe(schema.empty_table(), schema, self.SOURCE_ID)
        return pd.DataFrame({name: pd.Series(dtype="object") for name in schema.names})

    @classmethod
    def resolve_fields(cls, fields: str | list[str] | pa.Schema | None) -> pa.Schema:
        """Convert fields parameter into a validated PyArrow schema.

        Parameters
        ----------
        fields : str | list[str] | pa.Schema | None
            Field specification. None returns the full SCHEMA.

        Returns
        -------
        pa.Schema
            A PyArrow schema containing only the requested fields

        Raises
        ------
        KeyError
            If a requested field name is not in the SCHEMA
        TypeError
            If a field type doesn't match the SCHEMA
        """
        if fields is None:
            return cls.SCHEMA

        if isinstance(fields, str):
            fields = [fields]

        if isinstance(fields, pa.Schema):
            for field in fields:
                if field.name not in cls.SCHEMA.names:
                    raise KeyError(
                        f"Field '{field.name}' not found in class SCHEMA. "
                        f"Available fields: {cls.SCHEMA.names}"
                    )
                expected_type = cls.SCHEMA.field(field.name).type
                if field.type != expected_type:
                    raise TypeError(
                        f"Field '{field.name}' has type {field.type}, "
                        f"expected {expected_type} from class SCHEMA"
                    )
            return fields

        selected_fields = []
        for name in fields:
            if name not in cls.SCHEMA.names:
                raise KeyError(
                    f"Field '{name}' not found in class SCHEMA. "
                    f"Available fields: {cls.SCHEMA.names}"
                )
            selected_fields.append(cls.SCHEMA.field(name))

        return pa.schema(selected_fields)

    @property
    def cache(self) -> str:
        """Get the appropriate cache location."""
        cache_location = os.path.join(datasource_cache_root(), "metop_mhs")
        if not self._cache:
            if self._tmp_cache_hash is None:
                self._tmp_cache_hash = uuid.uuid4().hex[:8]
            cache_location = os.path.join(
                cache_location, f"tmp_metop_mhs_{self._tmp_cache_hash}"
            )
        return cache_location
