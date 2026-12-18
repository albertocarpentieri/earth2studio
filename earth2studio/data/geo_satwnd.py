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

"""Near-real-time geostationary atmospheric motion vectors in the NNJA satwnd schema.

``WIS2Satwnd`` reads the JMA Himawari and EUMETSAT Meteosat AMV bulletins of the GTS
through WMO WIS2, building on the WIS2 notification discovery and payload transport
of :mod:`earth2studio.data.wis2`. ``GOESSatwnd`` reads the GOES-R ABI derived motion
winds from the NOAA open-data buckets. Both type the winds as NOAA's GDAS satwnd
dump does and return the frames of :class:`NNJAObsSatwnd`.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
import shutil
import tempfile
import uuid
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
from loguru import logger

from earth2studio.data.utils import (
    _CleanupAfterLastCall,
    _sync_async,
    async_retry,
    datasource_cache_dir,
    gather_with_concurrency,
    obstore_fetch_to_cache,
    obstore_store_from_url,
    prep_data_inputs,
)
from earth2studio.data.utils_bufr import (
    civil_time_ns,
    constant_dictionary,
    float_values,
    open_bufr,
    timestamps_ns,
)
from earth2studio.data.utils_ncep import (
    _NCEP_SATWND_WIDE_SCHEMA,
    _QUALITY_LIST,
    NCEP_SATWND_PUBLIC_SCHEMA,
    _satwnd_quality,
    _validate_layout,
    assemble_frame,
    concat_tables,
    resolve_output_schema,
    to_dataframe,
)
from earth2studio.data.wis2 import _bounds, _utc, _WIS2Base
from earth2studio.lexicon.geo_satwnd import GeoSatwndLexicon
from earth2studio.utils.imports import check_optional_dependencies
from earth2studio.utils.type import TimeArray, TimeTolerance, VariableArray

# ──────────────────────────────────────────────────────────────────────────
# Feeds
# ──────────────────────────────────────────────────────────────────────────

GOES_BUCKETS = {"goes18": "noaa-goes18", "goes19": "noaa-goes19"}
# Full-disk cloud-tracked winds (one file per band) and clear-sky WV winds
GOES_PRODUCTS = ("ABI-L2-DMWF", "ABI-L2-DMWVF")
# GOES full-disk scan start relative to the winds of the scan
_GOES_SCAN_SLACK = timedelta(hours=1)

_JMA = "origin/a/wis2/jp-jma-gts-to-wis2/data/core"
_DWD = "origin/a/wis2/de-dwd-gts-to-wis2/data/core"
# WIS2 AMV feeds: GTS-to-WIS2 gateway topic, bulletin TTAAii prefix, originators.
# Both gateways relay some groups; one gateway is read per group so the winds are
# not duplicated.
WIS2_SATWND_FEEDS: dict[str, tuple[tuple[str, str, tuple[str, ...]], ...]] = {
    # JMA Himawari AMVs, template 3-10-014
    "himawari": ((f"{_JMA}/I/X/C", "IXC", ("RJTD",)),),
    # EUMETSAT MPEF Meteosat AMVs, template 3-10-077 (IXV Meteosat-9, IUV Meteosat-10)
    "meteosat": (
        (f"{_DWD}/I/X/V", "IXV", ("EUMG",)),
        (f"{_DWD}/I/U/V", "IUV", ("EUMG",)),
    ),
}

# ──────────────────────────────────────────────────────────────────────────
# NCEP typing, following the GDAS satwnd dump
# ──────────────────────────────────────────────────────────────────────────

# NCEP typing, following the GDAS satwnd dump
# ──────────────────────────────────────────────────────────────────────────

# NCEP dump subset -> PrepBUFR report type of the wind
SUBSET_REPORT_TYPE: dict[str, int] = {
    "NC005030": 245,  # GOES-R IR (11.2 um) cloud top
    "NC005031": 247,  # GOES-R WV clear sky / deep layer
    "NC005032": 251,  # GOES-R visible
    "NC005034": 246,  # GOES-R WV cloud top
    "NC005039": 240,  # GOES-R shortwave IR (3.9 um)
    "NC005044": 252,  # JMA IR
    "NC005045": 242,  # JMA visible
    "NC005046": 250,  # JMA WV
    "NC005067": 253,  # EUMETSAT IR
    "NC005068": 243,  # EUMETSAT visible
    "NC005069": 254,  # EUMETSAT WV
}
# Satellite ids (BUFR 0-01-007) and SWCM (0-02-023) -> subset of a WIS2 family
_FAMILY_SUBSETS: dict[str, tuple[frozenset[int], dict[int, str]]] = {
    # MTSAT-1R, MTSAT-2, Himawari-8, Himawari-9
    "himawari": (
        frozenset((171, 172, 173, 174)),
        {1: "NC005044", 2: "NC005045", 3: "NC005046", 4: "NC005046", 5: "NC005046"},
    ),
    # Meteosat-8 to -12
    "meteosat": (
        frozenset((55, 56, 57, 70, 71)),
        {1: "NC005067", 2: "NC005068", 3: "NC005069", 4: "NC005069", 5: "NC005069"},
    ),
}
GOES_SATELLITE_ID = {"G16": 270, "G17": 271, "G18": 272, "G19": 273}
# (product, ABI band) -> (SWCM, NCEP subset), as found in the GDAS satwnd dump
GOES_BANDS: dict[tuple[str, int], tuple[int, str]] = {
    ("DMWF", 14): (1, "NC005030"),
    ("DMWF", 7): (1, "NC005039"),
    ("DMWF", 2): (2, "NC005032"),
    ("DMWF", 8): (3, "NC005034"),
    ("DMWF", 9): (5, "NC005031"),
    ("DMWF", 10): (5, "NC005031"),
    ("DMWVF", 8): (5, "NC005031"),
}
_GOES_NAME = re.compile(r"OR_ABI-L2-(DMWV?F)-M\dC(\d\d)_(G\d\d)_s(\d{13})")
_GOES_J2000 = np.datetime64("2000-01-01T12:00:00", "ns")

# Synthetic six-hourly assimilation cycle of a wind, (cycle - 3 h, cycle + 3 h]
_CYCLE_NS = np.int64(6 * 3600 * 10**9)
_HALF_CYCLE_NS = _CYCLE_NS // 2


def synthetic_cycle_ns(stamp: np.ndarray) -> np.ndarray:
    """Six-hourly cycle (int64 ns) whose window ``(cycle - 3h, cycle + 3h]`` holds
    each time of ``stamp`` (int64 ns since the epoch)."""
    shifted = stamp.astype(np.int64) - _HALF_CYCLE_NS
    return -((-shifted) // _CYCLE_NS) * _CYCLE_NS


# ──────────────────────────────────────────────────────────────────────────
# Decoding
# ──────────────────────────────────────────────────────────────────────────


def split_bufr_messages(data: bytes) -> list[bytes]:
    """Split a byte string into BUFR messages.

    A message starts at ``BUFR``, has the length in Section 0 and ends with
    ``7777``. Bytes between messages (GTS headers) are skipped.

    Parameters
    ----------
    data : bytes
        File contents

    Returns
    -------
    list[bytes]
        Messages in file order
    """
    messages = []
    start = 0
    while (start := data.find(b"BUFR", start)) >= 0 and start + 8 <= len(data):
        length = int.from_bytes(data[start + 4 : start + 7], "big")
        end = start + length
        if length >= 8 and end <= len(data) and data[end - 4 : end] == b"7777":
            messages.append(data[start:end])
            start = end
        else:
            start += 4
    return messages


def _wind_components(
    direction: np.ndarray, speed: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """u, v of a wind blowing from ``direction`` (deg)."""
    radians = np.deg2rad(direction)
    return (
        (-speed * np.sin(radians)).astype(np.float32),
        (-speed * np.cos(radians)).astype(np.float32),
    )


def _wide_table(
    *,
    stamp: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    pres: np.ndarray,
    direction: np.ndarray,
    speed: np.ndarray,
    satellite_id: np.ndarray,
    wind_method: np.ndarray,
    subset: list[str | None],
    height_method: np.ndarray | None,
    satellite_za: np.ndarray,
    quality_indicators: pa.Array | None = None,
    amv_quality_indicators: pa.Array | None = None,
) -> pa.Table:
    """Wide table, one row per wind, from the kept winds' values."""
    n = len(stamp)
    u, v = _wind_components(direction, speed)
    report_type = [SUBSET_REPORT_TYPE.get(s) if s else None for s in subset]

    def ints(values: np.ndarray | None, arrow_type: pa.DataType) -> pa.Array:
        if values is None:
            return pa.nulls(n, arrow_type)
        return pa.array(
            np.nan_to_num(values).astype(np.int64), mask=~np.isfinite(values)
        ).cast(arrow_type)

    def floats(values: np.ndarray) -> pa.Array:
        values = values.astype(np.float32)
        return pa.array(values, mask=~np.isfinite(values))

    return pa.table(
        {
            "time": timestamps_ns(stamp),
            "cycle_time": timestamps_ns(synthetic_cycle_ns(stamp)),
            # A non-positive assigned pressure is missing, as in NNJAObsSatwnd
            "pres": floats(np.where(pres > 0, pres, np.nan)),
            "type": pa.array(report_type, pa.uint16()),
            "class": constant_dictionary("SATWND", n),
            "lat": floats(lat),
            "lon": floats(np.mod(lon, 360.0)),
            "satellite_id": ints(satellite_id, pa.uint16()),
            "subset": pa.array(subset, pa.string()),
            "wind_method": ints(wind_method, pa.uint8()),
            "height_method": ints(height_method, pa.uint8()),
            "satellite_za": floats(satellite_za),
            "quality_indicators": (
                pa.nulls(n, _QUALITY_LIST)
                if quality_indicators is None
                else quality_indicators
            ),
            "amv_quality_indicators": (
                pa.nulls(n, _QUALITY_LIST)
                if amv_quality_indicators is None
                else amv_quality_indicators
            ),
            "observation_u": pa.array(u),
            "observation_v": pa.array(v),
        }
    )


def _typed_subsets(
    satellite_id: np.ndarray, wind_method: np.ndarray
) -> list[str | None]:
    """NCEP dump subset of each WIS2 wind by satellite and SWCM; None where the
    GDAS dump has no validated type for it."""
    out: list[str | None] = []
    for said, method in zip(satellite_id, wind_method):
        subset = None
        if np.isfinite(said) and np.isfinite(method):
            for saids, by_method in _FAMILY_SUBSETS.values():
                if int(said) in saids:
                    subset = by_method.get(int(method))
        out.append(subset)
    return out


_TIME_DESCRIPTORS = ("B004001", "B004002", "B004003", "B004004", "B004005", "B004006")


def _amv_batch(
    batch: pa.RecordBatch,
) -> pa.Table | None:
    """Winds of an earth2bufr batch of WMO AMV template 3-10-014 or 3-10-077.

    Each element is read from its first occurrence, which in both templates holds
    the wind itself; later occurrences hold intermediate vectors, alternative
    heights and the quality-indicator block.
    """
    names = batch.schema.names
    first: dict[str, int] = {}
    for index, name in enumerate(names):
        first.setdefault(name, index)
    n = batch.num_rows

    def values(*candidates: str) -> np.ndarray:
        for name in candidates:
            if name in first:
                return float_values(batch.column(first[name]))
        return np.full(n, np.nan)

    stamp, ok = civil_time_ns(*(values(name) for name in _TIME_DESCRIPTORS))
    lat, lon = values("B005001", "B005002"), values("B006001", "B006002")
    pres = values("B007004")
    direction, speed = values("B011001"), values("B011002")
    keep = (
        ok
        & np.isfinite(lat)
        & (np.abs(lat) <= 90)
        & np.isfinite(lon)
        & np.isfinite(direction)
        & np.isfinite(speed)
    )
    if not keep.any():
        return None
    satellite_id = values("B001007")[keep]
    wind_method = values("B002023")[keep]
    # GNAP (0-01-032) and GNAPS (0-01-044) codes, each followed by its PCCF
    events = [
        (name, index)
        for index, name in enumerate(names)
        if name in ("B001032", "B001044", "B033007")
    ]
    pairs: dict[str, list[tuple[int, int]]] = {"B001032": [], "B001044": []}
    for (code, code_index), (nxt, pccf_index) in zip(events, events[1:]):
        if code in pairs and nxt == "B033007":
            pairs[code].append((code_index, pccf_index))
    return _wide_table(
        stamp=stamp[keep],
        lat=lat[keep],
        lon=lon[keep],
        pres=pres[keep],
        direction=direction[keep],
        speed=speed[keep],
        satellite_id=satellite_id,
        wind_method=wind_method,
        subset=_typed_subsets(satellite_id, wind_method),
        # 0-02-163; template 3-10-077 carries the extended 0-02-162 table instead
        height_method=values("B002163")[keep] if "B002163" in first else None,
        satellite_za=values("B007024")[keep],
        quality_indicators=_satwnd_quality(batch, pairs["B001032"], keep),
        amv_quality_indicators=_satwnd_quality(batch, pairs["B001044"], keep),
    )


_FAILED_MESSAGE = re.compile(r"Source BUFR message (\d+):")


def _decode_combined(
    messages: Sequence[bytes],
    scratch_dir: str,
) -> list[pa.Table]:
    """Decode messages written to one file; raises if earth2bufr rejects one."""
    os.makedirs(scratch_dir, exist_ok=True)
    fd, path = tempfile.mkstemp(suffix=".bufr", dir=scratch_dir)
    try:
        with os.fdopen(fd, "wb") as stream:
            for message in messages:
                stream.write(message)
        tables = []
        with open_bufr(path) as source:
            for batch in source.iter_batches():
                table = _amv_batch(batch)
                if table is not None:
                    tables.append(table)
        return tables
    finally:
        os.remove(path)


def decode_bufr_messages(
    messages: Sequence[bytes],
    scratch_dir: str,
    max_retries: int = 8,
) -> tuple[pa.Table | None, int]:
    """Decode the AMVs of BUFR messages into a wide table.

    The messages are decoded together, which pays earth2bufr's per-file cost
    once. earth2bufr aborts on a message it cannot decode: that message is
    dropped and the rest decoded again, up to ``max_retries`` times; after that,
    or when the error does not name one message, each message is decoded on its
    own and those that fail are skipped.

    Parameters
    ----------
    messages : Sequence[bytes]
        BUFR messages, from :func:`split_bufr_messages`
    scratch_dir : str
        Directory for temporary files
    max_retries : int, optional
        Messages dropped by name before decoding one at a time, by default 8

    Returns
    -------
    tuple[pa.Table | None, int]
        Wide table (None when no wind was decoded) and the number of skipped
        messages
    """
    keep = list(range(len(messages)))
    failed = 0
    tables: list[pa.Table] = []
    for _ in range(max_retries + 1):
        if not keep:
            break
        try:
            tables = _decode_combined([messages[i] for i in keep], scratch_dir)
            break
        except (ValueError, RuntimeError, OSError) as error:
            match = _FAILED_MESSAGE.search(str(error))
            if match is None or int(match[1]) >= len(keep):
                break
            logger.debug(f"Dropping a BUFR message earth2bufr rejects: {error}")
            del keep[int(match[1])]
            failed += 1
    if not tables and keep:
        # Decode the remaining messages one at a time
        tables = []
        for i in keep:
            try:
                tables += _decode_combined([messages[i]], scratch_dir)
            except (ValueError, RuntimeError, OSError) as error:
                failed += 1
                logger.debug(f"Skipping a BUFR message earth2bufr rejects: {error}")
    return (pa.concat_tables(tables) if tables else None), failed


def decode_amv_file(path: str, scratch_dir: str) -> pa.Table | None:
    """Decode the AMVs of a GTS BUFR bulletin file into a wide table.

    The file is split into its BUFR messages (``BUFR`` ... ``7777`` by the
    Section 0 length, skipping GTS headers), which are decoded together by
    :func:`decode_bufr_messages`.

    Parameters
    ----------
    path : str
        Local BUFR file
    scratch_dir : str
        Directory for temporary files

    Returns
    -------
    pa.Table | None
        Wide table, or None when the file holds no decodable wind
    """
    with open(path, "rb") as stream:
        messages = split_bufr_messages(stream.read())
    if not messages:
        return None
    table, failed = decode_bufr_messages(messages, scratch_dir)
    if failed:
        logger.warning(
            f"earth2bufr could not decode {failed} of {len(messages)} BUFR "
            f"messages of {path}; they are skipped"
        )
    return table


def _goes_variables(path: str, names: Sequence[str]) -> dict[str, np.ndarray]:
    with h5py.File(path, "r") as f:
        return {name: np.atleast_1d(np.asarray(f[name][()])) for name in names}


def decode_goes_dmw(
    path: str, product: str, band: int, platform: str
) -> pa.Table | None:
    """Decode the good winds of a GOES-R ABI derived motion wind NetCDF file.

    Winds are kept where ``DQF == 0`` and position, speed and direction are valid;
    a missing pressure is null. Times are truncated to whole seconds, as in the GDAS
    dump.

    Parameters
    ----------
    path : str
        Local NetCDF file
    product : str
        ``"DMWF"`` or ``"DMWVF"``
    band : int
        ABI band of the file
    platform : str
        ``"G16"`` to ``"G19"``

    Returns
    -------
    pa.Table | None
        Wide table, or None when the file holds no good wind
    """
    method, subset = GOES_BANDS[(product, band)]
    data = _goes_variables(
        path,
        (
            "lat",
            "lon",
            "pressure",
            "wind_speed",
            "wind_direction",
            "time",
            "DQF",
            "local_zenith_angle",
        ),
    )
    lat = data["lat"].astype(np.float64)
    lon = data["lon"].astype(np.float64)
    pres = data["pressure"].astype(np.float64)
    speed = data["wind_speed"].astype(np.float64)
    direction = data["wind_direction"].astype(np.float64)
    seconds = data["time"].astype(np.float64)
    keep = (
        (data["DQF"] == 0)
        & np.isfinite(lat)
        & (np.abs(lat) <= 90)
        & np.isfinite(lon)
        & (np.abs(lon) <= 360)
        & (speed >= 0)
        & (speed <= 155)
        & (direction >= 0)
        & (direction <= 360)
        & np.isfinite(seconds)
        & (seconds >= 0)
    )
    n = int(keep.sum())
    if n == 0:
        return None
    stamp = (
        _GOES_J2000 + np.floor(seconds[keep]).astype(np.int64).astype("timedelta64[s]")
    ).astype(np.int64)
    zenith = data["local_zenith_angle"].astype(np.float64)[keep]
    return _wide_table(
        stamp=stamp,
        lat=lat[keep],
        lon=lon[keep],
        # Pressure outside (0, 1100] hPa is missing; the wind is kept
        pres=np.where(
            (pres[keep] > 0) & (pres[keep] <= 1100), pres[keep] * 100.0, np.nan
        ),
        direction=direction[keep],
        speed=speed[keep],
        satellite_id=np.full(n, GOES_SATELLITE_ID[platform], dtype=np.float64),
        wind_method=np.full(n, method, dtype=np.float64),
        subset=[subset] * n,
        height_method=None,
        satellite_za=np.where((zenith >= 0) & (zenith <= 90), zenith, np.nan),
    )


# ──────────────────────────────────────────────────────────────────────────
# Key parsing
# ──────────────────────────────────────────────────────────────────────────


def goes_scan(name: str) -> tuple[str, int, str, datetime] | None:
    """Product, band, platform and scan start of a GOES-R DMW file name."""
    match = _GOES_NAME.search(name)
    if match is None:
        return None
    product, band, platform, start = (
        match[1],
        int(match[2]),
        match[3],
        match[4],
    )
    if (product, band) not in GOES_BANDS or platform not in GOES_SATELLITE_ID:
        return None
    scan = datetime.strptime(start, "%Y%j%H%M%S")
    return product, band, platform, scan


def _merge_windows(
    times: Sequence[datetime], lower: timedelta, upper: timedelta
) -> list[tuple[datetime, datetime]]:
    """Closed observation-time windows of the requested times, overlaps merged."""
    windows = sorted((t + lower, t + upper) for t in times)
    merged: list[tuple[datetime, datetime]] = []
    for start, end in windows:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def _naive_utc(value: datetime) -> datetime:
    if value.tzinfo is not None:
        value = value.astimezone(timezone.utc).replace(tzinfo=None)
    return value


# ──────────────────────────────────────────────────────────────────────────
# Sources
# ──────────────────────────────────────────────────────────────────────────


_LIST_COLUMNS = frozenset({"quality_indicators", "amv_quality_indicators"})


class WIS2Satwnd(_WIS2Base):
    """Geostationary atmospheric motion vectors of the GTS published through WMO WIS2.

    Reads the AMV bulletins that JMA and DWD relay from the GTS to WIS2, with the
    notification discovery, publication-time search and payload transport of the
    other WIS2 sources (:class:`WIS2ObsConv`), and types them as NOAA's GDAS satwnd
    dump does:

    - ``himawari``: JMA Himawari AMVs (bulletins IXC from RJTD, BUFR template
      3-10-014). Subsets NC005044-46: IR, visible and water vapour.
    - ``meteosat``: EUMETSAT MPEF Meteosat-9/10 AMVs (bulletins IXV and IUV from
      EUMG, template 3-10-077). Subsets NC005067-69: IR, visible and water vapour.

    Winds of other satellites in these bulletins, which the GDAS dump does not
    type, are dropped. Output follows :class:`NNJAObsSatwnd`, so the winds can
    replace or extend its frames, e.g. the ``satwnd`` stream of :class:`HealDAv2`:
    ``pres`` is the assigned height in Pa (null where the producer gives none),
    ``class`` is ``"SATWND"``, ``subset`` the NCEP dump subset, ``wind_method`` the
    SWCM, ``quality`` null (no SDM quality mark), and ``quality_indicators`` /
    ``amv_quality_indicators`` the producer's percent confidences. ``cycle_time``
    is synthetic: the six-hourly cycle whose window ``(cycle - 3h, cycle + 3h]``
    holds the wind. No quality control or thinning is applied.

    Parameters
    ----------
    sources : Sequence[str], optional
        Feeds to read, among ``"himawari"`` and ``"meteosat"``, default both.
    time_tolerance : TimeTolerance, optional
        Observation-time offsets from the requested time, default (-1 hour,
        +1 hour), the window of the GDAS satwnd dump. A timedelta gives symmetric
        bounds; a pair gives (lower, upper) offsets.
    layout : {"wide", "long"}, optional
        Output layout, default "wide": one row per wind with ``observation_u`` and
        ``observation_v``, as :class:`NNJAObsSatwnd` with ``layout="wide"``.
        ``"long"`` returns one row per wind component.
    cache : bool, optional
        Retain downloaded payloads, default True.
    verbose : bool, optional
        Log returned row counts, default True.
    async_workers : int, optional
        Maximum simultaneous payload requests, default 16.
    async_timeout : float, optional
        Fetch deadline in seconds, default 600; in-flight work drains on exit.
    retries : int, optional
        Request retries, default 3.
    errors : {"warn", "raise"}, optional
        Payload failure handling, default "warn". Index errors always propagate.
    search_tolerance : TimeTolerance, optional
        Independent publication-time offsets, default (-1 hour, +3 hours): the
        winds are published 20-60 minutes after observation. Widen it with
        ``time_tolerance``, e.g. ``(-3h, +4h)`` for a ``(-3h, +3h)`` assimilation
        window. Future bounds are capped at now; narrow the upper bound to emulate
        a data cutoff.

    Note
    ----
    Typing was checked against the GDAS satwnd dump: Himawari IR and visible
    winds are identical to the dump, water vapour winds agree to 0.5 m/s rms;
    Meteosat-9/10 winds are identical. The dump keeps fewer Himawari winds than
    the bulletins carry (about 70% per hour, over a narrower time window); the
    winds it keeps are all returned. Meteosat ``height_method`` is null because
    template 3-10-077 carries the extended height-assignment table (0-02-162).

    - Himawari AMVs: produced by the Japan Meteorological Agency; credit JMA.
    - Meteosat AMVs: produced by EUMETSAT.
    - https://wmo-im.github.io/wis2-guide/
    - https://www.emc.ncep.noaa.gov/mmb/data_processing/prepbufr.doc/table_2.htm

    Badges
    ------
    region:global dataclass:observation product:wind product:sat
    """

    SOURCE_ID = "earth2studio.data.WIS2Satwnd"
    SCHEMA = NCEP_SATWND_PUBLIC_SCHEMA
    LEXICON = GeoSatwndLexicon
    lexicon = GeoSatwndLexicon

    def __init__(
        self,
        sources: Sequence[str] = tuple(WIS2_SATWND_FEEDS),
        time_tolerance: TimeTolerance = (
            np.timedelta64(-1, "h"),
            np.timedelta64(1, "h"),
        ),
        layout: Literal["wide", "long"] = "wide",
        cache: bool = True,
        verbose: bool = True,
        async_workers: int = 16,
        async_timeout: float = 600,
        retries: int = 3,
        errors: Literal["warn", "raise"] = "warn",
        search_tolerance: TimeTolerance = (
            np.timedelta64(-1, "h"),
            np.timedelta64(3, "h"),
        ),
    ) -> None:
        if isinstance(sources, str):
            sources = (sources,)
        unknown = [s for s in sources if s not in WIS2_SATWND_FEEDS]
        if unknown or not sources:
            raise ValueError(
                f"sources must be among {list(WIS2_SATWND_FEEDS)}, got {sources!r}"
            )
        self.sources = tuple(dict.fromkeys(sources))
        super().__init__(
            time_tolerance=time_tolerance,
            layout=layout,
            topic=self._topics()[0],
            cache=cache,
            verbose=verbose,
            async_workers=async_workers,
            async_timeout=async_timeout,
            retries=retries,
            errors=errors,
            search_tolerance=search_tolerance,
        )

    def _topics(self) -> tuple[str, ...]:
        """One topic prefix per bulletin group of the selected feeds."""
        return tuple(
            topic
            for source in self.sources
            for topic, _, _ in WIS2_SATWND_FEEDS[source]
        )

    def _wide_schema(self, variables: list[str]) -> pa.Schema:
        """NNJAObsSatwnd's wide columns; the long layout also keeps ``type``."""
        if self._layout == "long":
            return _NCEP_SATWND_WIDE_SCHEMA.append(
                NCEP_SATWND_PUBLIC_SCHEMA.field("type")
            )
        return _NCEP_SATWND_WIDE_SCHEMA

    async def _fetch(self, time: Any, variable: Any, fields: Any) -> pd.DataFrame:
        frame = await super()._fetch(time, variable, fields)
        # A bulletin relayed by both GTS-to-WIS2 gateways, or re-sent with another
        # header, carries the same winds
        key = [c for c in frame.columns if c not in _LIST_COLUMNS]
        if key and len(frame):
            frame = frame.drop_duplicates(subset=key, ignore_index=True)
        return frame

    @classmethod
    def _accept_notice(cls, notice: dict[str, Any]) -> bool:
        """Select the AMV bulletins of the feeds' headings and originators."""
        gts = notice["properties"].get("gts", {})
        heading, cccc = gts.get("ttaaii", ""), gts.get("cccc", "")
        return any(
            heading.startswith(prefix) and cccc in originators
            for feeds in WIS2_SATWND_FEEDS.values()
            for _, prefix, originators in feeds
        )

    @classmethod
    def _decode(cls, path: str) -> list[dict[str, Any]]:
        """Typed winds of one bulletin as rows; ``report_time`` is the wind time."""
        with tempfile.TemporaryDirectory() as scratch:
            table = decode_amv_file(path, scratch)
        if table is None:
            return []
        table = table.filter(table.column("subset").is_valid())
        rows = table.to_pylist()
        for row in rows:
            row["report_time"] = row["time"]
        return rows


@dataclass(frozen=True)
class _GOESTask:
    """One GOES-R DMW file to download and decode."""

    bucket: str
    key: str
    published: datetime
    product: str
    band: int
    platform: str

    @property
    def uri(self) -> str:
        return f"s3://{self.bucket}/{self.key}"


@check_optional_dependencies()
class GOESSatwnd:
    """GOES-R ABI derived motion winds (AMVs) from the NOAA open-data buckets.

    Reads the full-disk derived motion wind products (``ABI-L2-DMWF`` per band and
    ``ABI-L2-DMWVF``, NetCDF) of GOES-18 and GOES-19 and types the winds as NOAA's
    GDAS satwnd dump does: report types 240 (3.9 um), 245 (IR), 246 (WV cloud top),
    247 (WV clear sky) and 251 (visible), subsets NC005030-39. Winds with
    ``DQF == 0`` are returned. Time windows follow :class:`WIS2Satwnd`: an
    observation-time window and an independent publication-time window, here on
    the S3 LastModified of the files.

    Output follows :class:`NNJAObsSatwnd`, so the winds can replace or extend its
    frames, e.g. the ``satwnd`` stream of :class:`HealDAv2`: ``pres`` is the
    assigned height in Pa (null where the product gives none), ``class`` is
    ``"SATWND"``, ``subset`` the NCEP dump subset, ``wind_method`` the SWCM and
    ``quality`` null. ``cycle_time`` is synthetic: the six-hourly cycle whose window
    ``(cycle - 3h, cycle + 3h]`` holds the wind. No quality control or thinning
    beyond the product's ``DQF`` is applied.

    Parameters
    ----------
    sources : Sequence[str], optional
        Satellites to read, among ``"goes18"`` and ``"goes19"``, default both.
    time_tolerance : TimeTolerance, optional
        Observation-time offsets from the requested time, default (-1 hour,
        +1 hour), the window of the GDAS satwnd dump.
    layout : {"wide", "long"}, optional
        Output layout, default "wide" (one row per wind, the columns of
        :class:`NNJAObsSatwnd` with ``layout="wide"``); ``"long"`` returns one row
        per wind component.
    cache : bool, optional
        Cache downloaded files locally, default True.
    verbose : bool, optional
        Print download progress, default True.
    async_timeout : float, optional
        Timeout in seconds for listing and downloading the files, default 600.
        Decoding is not bounded.
    async_workers : int, optional
        Maximum concurrent downloads, default 16.
    decode_workers : int, optional
        Threads decoding the downloaded files, default 8.
    retries : int, optional
        Retry attempts per failed download with exponential backoff, default 3.
    search_tolerance : TimeTolerance, optional
        Publication-time (S3 LastModified) offsets from the requested time,
        default (-1 hour, +3 hours); widen it with ``time_tolerance``, e.g.
        ``(-3h, +4h)`` for a ``(-3h, +3h)`` window. Future bounds are capped at
        now. Narrow the upper bound to emulate a data cutoff.

    Note
    ----
    GOES winds were matched one to one with the GDAS satwnd dump. GOES-R: NOAA
    open data, free to use with attribution to NOAA/NESDIS.

    - https://www.goes-r.gov/products/baseline-derived-motion-winds.html
    - https://registry.opendata.aws/noaa-goes/

    Badges
    ------
    region:global dataclass:observation product:wind product:sat provider:noaa
    """

    SOURCE_ID = "earth2studio.data.GOESSatwnd"
    SCHEMA = NCEP_SATWND_PUBLIC_SCHEMA
    LEXICON = GeoSatwndLexicon
    lexicon = GeoSatwndLexicon

    def __init__(
        self,
        sources: Sequence[str] = tuple(GOES_BUCKETS),
        time_tolerance: TimeTolerance = (
            np.timedelta64(-1, "h"),
            np.timedelta64(1, "h"),
        ),
        layout: Literal["wide", "long"] = "wide",
        cache: bool = True,
        verbose: bool = True,
        async_timeout: float = 600,
        async_workers: int = 16,
        decode_workers: int = 8,
        retries: int = 3,
        search_tolerance: TimeTolerance = (
            np.timedelta64(-1, "h"),
            np.timedelta64(3, "h"),
        ),
    ) -> None:
        if isinstance(sources, str):
            sources = (sources,)
        unknown = [s for s in sources if s not in GOES_BUCKETS]
        if unknown or not sources:
            raise ValueError(
                f"sources must be among {list(GOES_BUCKETS)}, got {sources!r}"
            )
        self.sources = tuple(dict.fromkeys(sources))
        self.time_tolerance = _bounds(time_tolerance)
        self.search_tolerance = _bounds(search_tolerance)
        self._layout = _validate_layout(layout)
        self._cache = cache
        self._verbose = verbose
        self.async_timeout = async_timeout
        self._async_workers = async_workers
        self._decode_workers = max(1, decode_workers)
        self._retries = retries
        self._tmp_cache_hash: str | None = uuid.uuid4().hex[:8] if not cache else None
        self._calls = _CleanupAfterLastCall(self)
        self._stores = {
            GOES_BUCKETS[s]: obstore_store_from_url(
                f"s3://{GOES_BUCKETS[s]}", max_pool_connections=async_workers
            )
            for s in self.sources
        }

    def __call__(
        self,
        time: datetime | list[datetime] | TimeArray,
        variable: str | list[str] | VariableArray,
        fields: str | list[str] | pa.Schema | None = None,
    ) -> pd.DataFrame:
        """Fetch GOES-R derived motion winds synchronously.

        Parameters
        ----------
        time : datetime | list[datetime] | TimeArray
            Requested times (UTC).
        variable : str | list[str] | VariableArray
            Variables among ``u`` and ``v``.
        fields : str | list[str] | pa.Schema | None, optional
            Output projection, default all fields of the layout.

        Returns
        -------
        pd.DataFrame
            Winds of the requested windows in the selected layout.
        """
        return _sync_async(self.fetch, time, variable, fields)

    async def fetch(
        self,
        time: datetime | list[datetime] | TimeArray,
        variable: str | list[str] | VariableArray,
        fields: str | list[str] | pa.Schema | None = None,
    ) -> pd.DataFrame:
        """Fetch GOES-R derived motion winds asynchronously.

        Parameters
        ----------
        time : datetime | list[datetime] | TimeArray
            Requested times (UTC).
        variable : str | list[str] | VariableArray
            Variables among ``u`` and ``v``.
        fields : str | list[str] | pa.Schema | None, optional
            Output projection, default all fields of the layout.

        Returns
        -------
        pd.DataFrame
            Winds of the requested windows in the selected layout.
        """
        with self._calls:
            return await self._fetch(time, variable, fields)

    async def _fetch(self, time: Any, variable: Any, fields: Any) -> pd.DataFrame:
        times, variables = prep_data_inputs(time, variable)
        times = sorted({_utc(t).to_pydatetime() for t in times})
        if not variables or len(set(variables)) != len(variables):
            raise ValueError("variable must contain distinct supported variables")
        for v in variables:
            if v not in self.LEXICON.VOCAB:
                raise KeyError(v)
        full = self.SCHEMA if self._layout == "long" else _NCEP_SATWND_WIDE_SCHEMA
        output = resolve_output_schema(full, fields, class_name=type(self).__name__)
        self._validate_time(times)
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        lower, upper = (b.to_pytimedelta() for b in self.time_tolerance)
        search_lower, search_upper = (b.to_pytimedelta() for b in self.search_tolerance)
        requests = [
            (t + lower, t + upper, t + search_lower, min(now, t + search_upper))
            for t in times
        ]
        windows = _merge_windows(times, lower, upper)

        async def download() -> list[_GOESTask]:
            tasks = await self._create_tasks(windows, requests)
            await gather_with_concurrency(
                [
                    async_retry(
                        self._fetch_remote_file,
                        task,
                        retries=self._retries,
                        backoff=1.0,
                        task_timeout=120.0,
                        exceptions=(OSError, IOError, TimeoutError, ConnectionError),
                    )
                    for task in tasks
                ],
                max_workers=self._async_workers,
                desc="Fetching GOES-R derived motion winds",
                verbose=self._verbose,
            )
            return tasks

        tasks = await asyncio.wait_for(download(), self.async_timeout)
        table = await asyncio.to_thread(self._compile, tasks, requests)
        if not table.num_rows:
            return to_dataframe(output.empty_table(), output, self.SOURCE_ID)
        return assemble_frame(
            [(None, table)],
            self._layout,
            variables,
            self.SCHEMA,
            output,
            self.SOURCE_ID,
            long_transform=lambda _, part: part.cast(self.SCHEMA),
        )

    async def _create_tasks(
        self,
        windows: list[tuple[datetime, datetime]],
        requests: list[tuple[datetime, datetime, datetime, datetime]],
    ) -> list[_GOESTask]:
        """List the buckets and keep the files whose scan can hold winds of a
        request's window and that were published within its search window."""
        listings: list[tuple[str, str]] = []
        for source in self.sources:
            bucket = GOES_BUCKETS[source]
            hours: set[datetime] = set()
            for start, end in windows:
                hour = (start - _GOES_SCAN_SLACK).replace(
                    minute=0, second=0, microsecond=0
                )
                while hour <= end:
                    hours.add(hour)
                    hour += timedelta(hours=1)
            listings.extend(
                (bucket, f"{product}/{hour:%Y/%j/%H}/")
                for hour in sorted(hours)
                for product in GOES_PRODUCTS
            )
        listed = await gather_with_concurrency(
            [self._list_objects(bucket, prefix) for bucket, prefix in listings],
            max_workers=self._async_workers,
        )
        tasks: dict[str, _GOESTask] = {}
        for (bucket, _), objects in zip(listings, listed):
            for key, published in objects:
                scan = goes_scan(key.rsplit("/", 1)[-1])
                if scan is None:
                    continue
                if not any(
                    lo - _GOES_SCAN_SLACK <= scan[3] <= hi
                    and search_lo <= published <= search_hi
                    for lo, hi, search_lo, search_hi in requests
                ):
                    continue
                task = _GOESTask(bucket, key, published, *scan[:3])
                tasks[task.uri] = task
        return list(tasks.values())

    async def _list_objects(
        self, bucket: str, prefix: str
    ) -> list[tuple[str, datetime]]:
        """Keys under ``prefix`` with their S3 LastModified (naive UTC)."""
        store = self._stores[bucket]
        return [
            (entry["path"], _naive_utc(entry["last_modified"]))
            async for chunk in store.list_async(prefix=prefix)
            for entry in chunk
        ]

    async def _fetch_remote_file(self, task: _GOESTask) -> str:
        """Download one file into the cache."""
        os.makedirs(self.cache, exist_ok=True)
        return await obstore_fetch_to_cache(
            self._stores[task.bucket],
            task.key,
            self.cache,
            cache_key=self._cache_key(task.uri),
            atomic=True,
        )

    def _compile(
        self,
        tasks: list[_GOESTask],
        requests: list[tuple[datetime, datetime, datetime, datetime]],
    ) -> pa.Table:
        """Decode the downloaded files into one wide table; a wind is kept when
        its time lies in the window of a request whose search window holds the
        file's publication time."""

        def decode(task: _GOESTask) -> pa.Table | None:
            path = self.local_path(task)
            if not os.path.isfile(path):
                return None
            try:
                table = decode_goes_dmw(path, task.product, task.band, task.platform)
            except Exception as error:  # noqa: BLE001
                logger.warning(f"Skipping {task.uri}: {error}")
                return None
            if table is None:
                return None
            stamp = table.column("time").to_numpy().astype("datetime64[ns]")
            keep = np.zeros(len(stamp), dtype=bool)
            for lo, hi, search_lo, search_hi in requests:
                if search_lo <= task.published <= search_hi:
                    keep |= (stamp >= np.datetime64(lo, "ns")) & (
                        stamp <= np.datetime64(hi, "ns")
                    )
            return table.filter(pa.array(keep))

        with ThreadPoolExecutor(self._decode_workers) as pool:
            decoded = list(pool.map(decode, tasks))
        tables = [t for t in decoded if t is not None and t.num_rows]
        return concat_tables(tables) if tables else pa.table({})

    @staticmethod
    def _validate_time(times: list[datetime]) -> None:
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        for t in times:
            if t > now + timedelta(hours=6):
                raise ValueError(
                    f"Requested time {t} is in the future; the winds are published "
                    "20-60 minutes after observation"
                )

    @staticmethod
    def _cache_key(uri: str) -> str:
        return hashlib.sha256(uri.encode()).hexdigest()

    def local_path(self, task: _GOESTask) -> str:
        """Cache path of a downloaded file."""
        return os.path.join(self.cache, self._cache_key(task.uri))

    @property
    def cache(self) -> str:
        """Persistent or per-instance temporary cache directory."""
        return datasource_cache_dir("goes_satwnd", self._cache, self._tmp_cache_hash)

    def cleanup(self) -> None:
        """Remove temporary files when persistent caching is disabled."""
        if not self._cache:
            shutil.rmtree(self.cache, ignore_errors=True)

    @classmethod
    def available(cls, time: datetime | np.datetime64) -> bool:
        """Whether a time can be requested (not more than 6 hours ahead).

        Parameters
        ----------
        time : datetime | np.datetime64
            Requested time.

        Returns
        -------
        bool
            True unless the time is in the future beyond the publication lag.
        """
        try:
            cls._validate_time([_utc(time).to_pydatetime()])
        except ValueError:
            return False
        return True
