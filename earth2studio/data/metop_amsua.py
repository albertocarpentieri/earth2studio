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
from datetime import datetime, timezone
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
    eps_record_start,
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
from earth2studio.lexicon import MetOpAMSUALexicon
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
# AMSU-A EPS native binary format constants (MDR v4, 3464 bytes)
# ---------------------------------------------------------------------------
_GRH_SIZE = 20  # Generic Record Header
_MDR_RECORD_CLASS = 8
_MDR_RECORD_SUBCLASS = 2
_MPHR_RECORD_CLASS = 1

# MDR payload offsets (relative to start of MDR record)
_SCENE_RADIANCE_OFFSET = 22  # integer4, 15×30, SF=1e7
_ANGULAR_RELATION_OFFSET = 1842  # integer2, 4×30, SF=1e2
_EARTH_LOCATION_OFFSET = 2082  # integer4, 2×30, SF=1e4
_TERRAIN_ELEVATION_OFFSET = 2382  # integer2, 30
_QUALITY_OFFSET = 2442  # uint32, scan-level quality bitmask

_NUM_CHANNELS = 15
_NUM_FOVS = 30
_MDR_SIZE = 3464

# AMSU-A scan timing
# One cross-track scan every 8 s, the 30 Earth views taken ~200 ms apart; each
# MDR holds one scan, its record header the scan start time.
#
# Source: NOAA KLM User's Guide, Section 3.3 "AMSU-A Instrument Description"
#   https://www.star.nesdis.noaa.gov/mirs/documents/0.0_NOAA_KLM_Users_Guide.pdf
#   - Scan period: 8 seconds (Table 3.3-1)
#   - 30 Earth-scene samples per scan line at 3.3° step angle
#   - Integration time: ~165 ms per FOV (channels 1-2), ~200 ms (channels 3-15)
# Using 200 ms as representative dwell for per-FOV time interpolation; the NCEP
# 1bamua dump times agree with it to the second.
_SCAN_PERIOD_MS = 8000  # one scan per MDR
_FOV_DWELL_S = 0.2  # ~200 ms per FOV step

# Metop-B AMSU-A central wavenumbers (cm⁻¹) per channel 1–15
# From ATOVS L1B Product Guide, Appendix A
# https://user.eumetsat.int/s3/eup-strapi-media/pdf_atovsl1b_pg_8bbaa8ba48.pdf
# NOTE: Inter-satellite wavenumber differences (Metop-A/B/C) are <0.0002 cm⁻¹,
# Using Metop-B values for all satellites.
_WAVENUMBERS = np.array(
    [
        0.793897,
        1.047421,
        1.677830,
        1.761235,
        1.787785,
        1.814590,
        1.832608,
        1.851295,
        1.911001,
        1.911001,
        1.911001,
        1.911001,
        1.911001,
        1.911001,
        2.968887,
    ],
    dtype=np.float64,
)
_BAND_A = np.zeros(_NUM_CHANNELS, dtype=np.float64)
_BAND_B = np.ones(_NUM_CHANNELS, dtype=np.float64)

# Spacecraft ID mapping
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


def _parse_amsua_footprints(data: bytes) -> dict[str, Any] | None:
    """Parse an AMSU-A Level 1B EPS native file into per-footprint arrays.

    Parameters
    ----------
    data : bytes
        Complete file contents of an AMSU-A .nat file

    Returns
    -------
    dict[str, Any] | None
        Footprint columns (``time``, ``lat``, ``lon``, ``elev``, ``scan_angle``,
        ``scan_position``, ``scan_line``, ``solza``, ``solaza``, ``satellite_za``,
        ``satellite_aza``, ``quality``), the ``(footprint, 15)`` brightness
        temperatures under ``observation`` and the ``satellite`` name; None when
        the file holds no scans
    """
    file_size = len(data)

    # Step 1: Parse MPHR (first record)
    if file_size < _GRH_SIZE:
        return None

    rc, _, _, rec_size = _parse_grh(data, 0)
    if rc != _MPHR_RECORD_CLASS or rec_size > file_size:
        logger.warning("First record is not MPHR (class={})", rc)
        return None

    mphr = _parse_mphr(data[:rec_size])
    sensing_start, sensing_end = _parse_sensing_time(mphr)

    spacecraft_id = mphr.get("SPACECRAFT_ID", "")
    satellite = _SPACECRAFT_MAP.get(spacecraft_id, f"metop-{spacecraft_id.lower()}")

    # Step 2: Collect MDR records
    offset = 0
    mdr_offsets: list[int] = []
    while offset + _GRH_SIZE <= file_size:
        rc, _, sc, rec_size = _parse_grh(data, offset)
        if rec_size < _GRH_SIZE or offset + rec_size > file_size:
            break
        if rc == _MDR_RECORD_CLASS and sc == _MDR_RECORD_SUBCLASS:
            mdr_offsets.append(offset)
        offset += rec_size

    n_scans = len(mdr_offsets)
    if n_scans == 0:
        logger.warning("No MDR records found in AMSU-A file")
        return None

    # Step 3: Scan-line start times. Each MDR's record header carries the start
    # of its 8 s scan; fall back to spreading the scans over the MPHR sensing
    # period when the record times are not set (outside the sensing period)
    starts = np.array([eps_record_start(data, off) for off in mdr_offsets])
    first = np.datetime64(sensing_start, "ns") - np.timedelta64(_SCAN_PERIOD_MS, "ms")
    last = np.datetime64(sensing_end, "ns") + np.timedelta64(_SCAN_PERIOD_MS, "ms")
    if not ((starts >= first) & (starts <= last)).all():
        total_seconds = (sensing_end - sensing_start).total_seconds()
        dt_per_scan = total_seconds / (n_scans - 1) if n_scans > 1 else 0.0
        starts = np.datetime64(sensing_start, "ns") + (
            np.arange(n_scans) * dt_per_scan * 1e9
        ).astype("timedelta64[ns]")

    # Step 4: Pre-allocate arrays for all scans × 30 FOVs
    n_obs = n_scans * _NUM_FOVS
    lats = np.empty(n_obs, dtype=np.float32)
    lons = np.empty(n_obs, dtype=np.float32)
    elevs = np.empty(n_obs, dtype=np.float32)
    solar_za = np.empty(n_obs, dtype=np.float32)
    sat_za = np.empty(n_obs, dtype=np.float32)
    solar_azi = np.empty(n_obs, dtype=np.float32)
    sat_azi = np.empty(n_obs, dtype=np.float32)
    # Radiances: (n_scans*30, 15) → brightness temps per channel
    radiances = np.empty((n_obs, _NUM_CHANNELS), dtype=np.float64)
    quality = np.empty(n_obs, dtype=np.uint16)

    # Per-FOV time offsets within a scan (FOV 1 → 0 ms, FOV 30 → 5.8 s)
    fov_offsets_ns = (np.arange(_NUM_FOVS) * _FOV_DWELL_S * 1e9).astype(
        "timedelta64[ns]"
    )
    scan_times = (starts[:, None] + fov_offsets_ns[None, :]).reshape(-1)

    for scan_idx, mdr_off in enumerate(mdr_offsets):
        base = scan_idx * _NUM_FOVS

        # SCENE_RADIANCE: integer4, 15×30, SF=1e7 at offset 22
        # Interleaved: (ch1_fov1, ch2_fov1, ..., ch15_fov1, ch1_fov2, ...)
        rad_off = mdr_off + _SCENE_RADIANCE_OFFSET
        raw_rad = struct.unpack_from(f">{_NUM_CHANNELS * _NUM_FOVS}i", data, rad_off)
        # Reshape to (30, 15) — 30 FOVs, 15 channels per FOV
        rad_array = np.array(raw_rad, dtype=np.float64).reshape(
            _NUM_FOVS, _NUM_CHANNELS
        )
        radiances[base : base + _NUM_FOVS, :] = rad_array / 1e7

        # ANGULAR_RELATION: integer2, 4×30, SF=1e2 at offset 1842
        # Interleaved: (solza0,satza0,solazi0,satazi0, solza1,satza1,...)
        ang_off = mdr_off + _ANGULAR_RELATION_OFFSET
        raw_ang = struct.unpack_from(f">{4 * _NUM_FOVS}h", data, ang_off)
        ang = np.array(raw_ang, dtype=np.float32) / 100.0
        solar_za[base : base + _NUM_FOVS] = ang[0::4]
        sat_za[base : base + _NUM_FOVS] = ang[1::4]
        solar_azi[base : base + _NUM_FOVS] = ang[2::4]
        sat_azi[base : base + _NUM_FOVS] = ang[3::4]

        # EARTH_LOCATION: integer4, 2×30, SF=1e4 at offset 2082
        # Interleaved: (lat0, lon0, lat1, lon1, ..., lat29, lon29)
        loc_off = mdr_off + _EARTH_LOCATION_OFFSET
        raw_loc = struct.unpack_from(f">{2 * _NUM_FOVS}i", data, loc_off)
        loc = np.array(raw_loc, dtype=np.float64) / 1e4
        lats[base : base + _NUM_FOVS] = loc[0::2].astype(np.float32)
        # Convert longitude from [-180, 180] to [0, 360]
        lon_vals = loc[1::2]
        lon_vals = np.where(lon_vals < 0, lon_vals + 360.0, lon_vals)
        lons[base : base + _NUM_FOVS] = lon_vals.astype(np.float32)

        # TERRAIN_ELEVATION: integer2, 30 at offset 2382
        elev_off = mdr_off + _TERRAIN_ELEVATION_OFFSET
        raw_elev = struct.unpack_from(f">{_NUM_FOVS}h", data, elev_off)
        elevs[base : base + _NUM_FOVS] = np.array(raw_elev, dtype=np.float32)

        # QUALITY: uint32, scan-level bitmask at offset 2442, truncated to uint16
        mdr_qual = struct.unpack_from(">I", data, mdr_off + _QUALITY_OFFSET)[0]
        quality[base : base + _NUM_FOVS] = np.uint16(mdr_qual & 0xFFFF)

    # Step 5: Convert radiances to brightness temperatures per channel
    # AMSU-A uses divisive band correction: T = (T* - A) / B
    bt = np.empty((n_obs, _NUM_CHANNELS), dtype=np.float64)
    for ch_0 in range(_NUM_CHANNELS):
        bt[:, ch_0] = radiance_to_bt(
            radiances[:, ch_0],
            _WAVENUMBERS[ch_0],
            band_correction=(_BAND_A[ch_0], _BAND_B[ch_0]),
            correction_formula="divisive",
        )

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
        "satellite": satellite,
    }


def _parse_native_amsua(data: bytes) -> pd.DataFrame:
    """Parse an AMSU-A Level 1B EPS native format file.

    Extracts MDR (Measurement Data Record) scan lines and converts
    calibrated radiances to brightness temperatures.

    Parameters
    ----------
    data : bytes
        Complete file contents of an AMSU-A .nat file

    Returns
    -------
    pd.DataFrame
        One row per (scan_line, FOV, channel) observation with columns:
        time, lat, lon, elev, observation, variable, satellite,
        scan_angle, sensor_index, solza, solaza, satellite_za, satellite_aza
    """
    footprints = _parse_amsua_footprints(data)
    if footprints is None:
        return pd.DataFrame()
    return _long_frame(footprints, "amsua")


def _long_frame(footprints: dict[str, Any], variable: str) -> pd.DataFrame:
    """Long frame, one row per footprint and channel (channel-major)."""
    n_channels = footprints["observation"].shape[1]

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
            "sensor_index": np.repeat(
                np.arange(1, n_channels + 1, dtype=np.uint16), len(footprints["lat"])
            ),
            "wavenumber": np.repeat(_WAVENUMBERS[:n_channels], len(footprints["lat"])),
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
class MetOpAMSUA:
    """EUMETSAT MetOp AMSU-A Level 1B brightness temperature observations.

    Advanced Microwave Sounding Unit-A (AMSU-A) is a 15-channel cross-track
    scanning microwave radiometer aboard the MetOp series of polar-orbiting
    satellites. It measures calibrated scene radiances at frequencies from
    23.8 GHz to 89.0 GHz, providing atmospheric temperature profiles from
    the surface to the upper stratosphere (~48 km).

    This data source exposes **15 channels** (channel indices 1 through 15).
    Channel 15 (89.0 GHz) may have a high fraction of missing values in some
    L1B products due to quality filtering.

    The returned :class:`~pandas.DataFrame` has one row per FOV per channel,
    following the same convention as [`UFSObsSat`][earth2studio.data.UFSObsSat].
    The ``sensor_index`` column (1--15) identifies each channel.

    This data source downloads Level 1B products from the EUMETSAT Data Store
    and parses the EPS native binary format to extract brightness temperatures,
    geolocation, and viewing geometry for each field of view (FOV).

    Each scan line contains 30 FOVs with ~47.6 km spatial resolution at nadir.
    A typical orbit pass contains ~767 scan lines (23,010 observations).

    The scene radiances of EUMETSAT's Level 1B product are corrected for the
    antenna side lobes. The NCEP ``1bamua`` dumps, the NNJA archive
    ([`NNJAObsSat`][earth2studio.data.NNJAObsSat]) and the models trained on it
    such as [`HealDAv2`][earth2studio.models.da.HealDAv2] carry the uncorrected
    antenna temperature, 0.4--1.6 K colder. ``antenna_temperature=True`` removes
    the correction with the CRTM antenna-correction coefficients GSI applies
    (``T_a = (A_earth + A_platform) T_b + A_space T_space``, per channel and field
    of view).

    ``layout="wide"`` returns one row per footprint in the column layout of a wide
    :class:`~earth2studio.data.NNJAObsSat` AMSU-A frame (``scan_position`` is the
    FOV number 1--30, ``cycle_time`` the six-hourly GDAS cycle whose dump window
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
        Return antenna temperature, as the NCEP/NNJA ``1bamua`` dumps, instead of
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

    - https://data.eumetsat.int/data/map/EO:EUM:DAT:METOP:AMSUL1
    - https://user.eumetsat.int/s3/eup-strapi-media/pdf_atovsl1b_pg_8bbaa8ba48.pdf

    Badges
    ------
    region:global dataclass:observation product:sat provider:eumetsat
    """

    SOURCE_ID = "earth2studio.data.metop_amsua"
    COLLECTION_ID = "EO:EUM:DAT:METOP:AMSUL1"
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
                metadata={"description": "Field-of-view number (1-30)"},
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
        """Function to get AMSU-A brightness temperature observations.

        Parameters
        ----------
        time : datetime | list[datetime] | TimeArray
            Timestamps to return data for (UTC).
        variable : str | list[str] | VariableArray
            Variables to return. Must be in MetOpAMSUALexicon
            (e.g. ``["amsua"]``).
        fields : str | list[str] | pa.Schema | None, optional
            Fields to include in output, by default None (all fields).

        Returns
        -------
        pd.DataFrame
            AMSU-A observation data in long format with one row per FOV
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
        """Async function to get AMSU-A data.

        Parameters
        ----------
        time : datetime | list[datetime] | TimeArray
            Timestamps to return data for (UTC).
        variable : str | list[str] | VariableArray
            Variables to return. Must be in MetOpAMSUALexicon
            (e.g. ``["amsua"]``).
        fields : str | list[str] | pa.Schema | None, optional
            Fields to include in output, by default None (all fields).

        Returns
        -------
        pd.DataFrame
            AMSU-A observation data in long format with one row per FOV
            per channel.
        """
        time_list, variable_list = prep_data_inputs(time, variable)

        # Validate variables against lexicon
        for v in variable_list:
            if v not in MetOpAMSUALexicon.VOCAB:
                raise KeyError(
                    f"Variable '{v}' not found in MetOpAMSUALexicon. "
                    f"Available: {list(MetOpAMSUALexicon.VOCAB.keys())}"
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
                "No AMSU-A products found for time range {} to {}", dt_min, dt_max
            )
            return self._empty_dataframe(schema)

        # Parse each product file, keeping the footprints in the window of a
        # requested time the product was published for
        footprints: list[dict[str, Any]] = []
        for product in products:
            fpath, published = (
                product if isinstance(product, tuple) else (product, None)
            )
            with open(fpath, "rb") as f:
                raw = f.read()
            parsed = _parse_amsua_footprints(raw)
            if parsed is None:
                continue
            satellite = parsed.pop("satellite")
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
                    parsed["observation"], "amsua", satellite, parsed["scan_position"]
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
                frame = _long_frame({**fp, "satellite": fp["satellite"][0]}, v)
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
                sat_wide_output_schema("amsua", variables, None),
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
        """Download AMSU-A products from EUMETSAT Data Store.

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
                    "Downloading AMSU-A product: {} ({}–{})",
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
        cache_location = os.path.join(datasource_cache_root(), "metop_amsua")
        if not self._cache:
            if self._tmp_cache_hash is None:
                self._tmp_cache_hash = uuid.uuid4().hex[:8]
            cache_location = os.path.join(
                cache_location, f"tmp_metop_amsua_{self._tmp_cache_hash}"
            )
        return cache_location
