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

import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
from loguru import logger

from earth2studio.data.utils import (
    _CleanupAfterLastCall,
    _sync_async,
    async_retry,
    datasource_cache_root,
    gather_with_concurrency,
    obstore_fetch_to_cache,
    obstore_store_from_url,
    prep_data_inputs,
)
from earth2studio.data.utils_bufr import (
    BUFR_DEPENDENCY_KEY,
    civil_time_ns,
    constant_dictionary,
    float_values,
    open_bufr,
    timestamps_ns,
)
from earth2studio.data.utils_ncep import (
    _QUALITY_LIST,
    NCEP_SATWND_PUBLIC_SCHEMA,
    _satwnd_quality,
    _to_long,
    concat_tables,
    to_dataframe,
)
from earth2studio.lexicon.geo_satwnd import GeoObsSatwndLexicon
from earth2studio.utils.imports import check_optional_dependencies
from earth2studio.utils.time import normalize_time_tolerance, timearray_to_datetime
from earth2studio.utils.type import TimeArray, TimeTolerance, VariableArray

# ──────────────────────────────────────────────────────────────────────────
# Stores and feeds
# ──────────────────────────────────────────────────────────────────────────

GOES_BUCKETS = {"goes18": "noaa-goes18", "goes19": "noaa-goes19"}
# Full-disk cloud-tracked winds (one file per band) and clear-sky WV winds
GOES_PRODUCTS = ("ABI-L2-DMWF", "ABI-L2-DMWVF")
WIS2_BUCKET = "wis2globalcache"


@dataclass(frozen=True)
class _WIS2Feed:
    """GTS bulletins of one WMO header group on a WIS2 GTS-to-WIS2 gateway.

    Keys are ``data/<gateway>/data/core/<T>/<T>/<A1>/<A2>/<ii>/<CCCC>/<file>``.
    """

    gateway: str
    group: str
    originators: tuple[str, ...]
    family: str | None  # NCEP typing family; None leaves the winds untyped

    @property
    def prefix(self) -> str:
        return f"data/{self.gateway}/data/core/{self.group}/"


_JMA_GATEWAY = "jp-jma-gts-to-wis2"
_DWD_GATEWAY = "de-dwd-gts-to-wis2"

# Feeds of each source. Both gateways relay some groups; one gateway is read per
# group so the winds are not duplicated.
_WIS2_FEEDS: dict[str, tuple[_WIS2Feed, ...]] = {
    # JMA Himawari AMVs, template 3-10-014
    "himawari": (_WIS2Feed(_JMA_GATEWAY, "I/X/C", ("RJTD",), "himawari"),),
    # EUMETSAT MPEF Meteosat AMVs, template 3-10-077 (IXV Meteosat-9, IUV Meteosat-10)
    "meteosat": (
        _WIS2Feed(_DWD_GATEWAY, "I/X/V", ("EUMG",), "meteosat"),
        _WIS2Feed(_DWD_GATEWAY, "I/U/V", ("EUMG",), "meteosat"),
    ),
    # No validated GDAS report type: only with include_untyped=True
    "meteosat_rapid_scan": (_WIS2Feed(_DWD_GATEWAY, "I/R/V", ("EUMG",), None),),
    "gk2a": (_WIS2Feed(_JMA_GATEWAY, "I/N/V", ("RKSL",), None),),
    "metop": (_WIS2Feed(_DWD_GATEWAY, "I/E/V", ("EUMP", "EUMR"), None),),
}
TYPED_SOURCES = ("goes18", "goes19", "himawari", "meteosat")
UNTYPED_SOURCES = ("gk2a", "meteosat_rapid_scan", "metop")

# The WIS2 global cache keeps a few days of data (about 2-3.4 days observed,
# varying by feed); requests older than this are rejected
_WIS2_MAX_AGE = timedelta(days=3, hours=12)
# GTS bulletin time (``YYGGgg``) relative to the winds it carries
_BULLETIN_SLACK = (timedelta(hours=2), timedelta(hours=1))
# WIS2 bulletins decoded together by one earth2bufr call
_BULLETINS_PER_DECODE = 256
# GOES full-disk scan start relative to the winds of the scan
_GOES_SCAN_SLACK = timedelta(hours=1)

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
_WIS2_NAME = re.compile(
    r"A_[A-Z]{4}\d\d(?P<cccc>[A-Z]{4})(?P<ddhhmm>\d{6})[A-Z]{0,3}"
    r"_C_[A-Z]{4}_(?P<stamp>\d{14})"
)

GEO_SATWND_SCHEMA = pa.schema(
    [
        *NCEP_SATWND_PUBLIC_SCHEMA,
        pa.field(
            "arrival_time",
            pa.timestamp("ns"),
            nullable=True,
            metadata={
                "description": (
                    "Time the source file was published: S3 LastModified of the "
                    "file in its bucket (UTC)"
                )
            },
        ),
    ]
)


@dataclass(frozen=True)
class GeoSatwndTask:
    """One remote wind file to download and decode."""

    source: str
    bucket: str
    key: str
    arrival: datetime
    family: str | None = None
    goes_band: tuple[str, int, str] | None = None  # (product, band, platform)

    @property
    def uri(self) -> str:
        return f"s3://{self.bucket}/{self.key}"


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
    arrival_ns: np.ndarray,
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
            "pres": floats(pres),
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
            "arrival_time": timestamps_ns(arrival_ns),
            "observation_u": pa.array(u),
            "observation_v": pa.array(v),
        }
    )


def _family_subsets(
    family: str | None, satellite_id: np.ndarray, wind_method: np.ndarray
) -> list[str | None]:
    """NCEP subset of each wind of a WIS2 feed; None where it has no GDAS type."""
    if family is None:
        return [None] * len(satellite_id)
    saids, by_method = _FAMILY_SUBSETS[family]
    out: list[str | None] = []
    for said, method in zip(satellite_id, wind_method):
        if np.isfinite(said) and np.isfinite(method) and int(said) in saids:
            out.append(by_method.get(int(method)))
        else:
            out.append(None)
    return out


_TIME_DESCRIPTORS = ("B004001", "B004002", "B004003", "B004004", "B004005", "B004006")


def _amv_batch(
    batch: pa.RecordBatch, family: str | None, arrival_ns: np.ndarray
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
        & (pres > 0)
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
        subset=_family_subsets(family, satellite_id, wind_method),
        # 0-02-163; template 3-10-077 carries the extended 0-02-162 table instead
        height_method=values("B002163")[keep] if "B002163" in first else None,
        satellite_za=values("B007024")[keep],
        arrival_ns=arrival_ns[keep],
        quality_indicators=_satwnd_quality(batch, pairs["B001032"], keep),
        amv_quality_indicators=_satwnd_quality(batch, pairs["B001044"], keep),
    )


_FAILED_MESSAGE = re.compile(r"Source BUFR message (\d+):")


def _decode_combined(
    messages: Sequence[bytes],
    arrival_ns: np.ndarray,
    family: str | None,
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
                index = batch.column("_source_message_index").to_numpy()
                table = _amv_batch(batch, family, arrival_ns[index])
                if table is not None:
                    tables.append(table)
        return tables
    finally:
        os.remove(path)


def decode_bufr_messages(
    messages: Sequence[bytes],
    arrival_ns: np.ndarray,
    family: str | None,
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
    arrival_ns : np.ndarray
        Arrival time of each message's file, int64 ns since the epoch
    family : str | None
        NCEP typing family (``"himawari"``, ``"meteosat"``) or None for untyped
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
            tables = _decode_combined(
                [messages[i] for i in keep], arrival_ns[keep], family, scratch_dir
            )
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
                tables += _decode_combined(
                    [messages[i]], arrival_ns[[i]], family, scratch_dir
                )
            except (ValueError, RuntimeError, OSError) as error:
                failed += 1
                logger.debug(f"Skipping a BUFR message earth2bufr rejects: {error}")
    return (pa.concat_tables(tables) if tables else None), failed


def decode_wis2_files(
    files: Sequence[tuple[str, datetime]], family: str | None, scratch_dir: str
) -> pa.Table | None:
    """Decode the AMVs of WIS2 BUFR files into one wide table.

    Each file is split into its BUFR messages (``BUFR`` ... ``7777`` by the
    Section 0 length, skipping GTS headers); the messages of all files are
    decoded together by :func:`decode_bufr_messages`.

    Parameters
    ----------
    files : Sequence[tuple[str, datetime]]
        Local BUFR files and their S3 LastModified
    family : str | None
        NCEP typing family (``"himawari"``, ``"meteosat"``) or None for untyped
    scratch_dir : str
        Directory for temporary files

    Returns
    -------
    pa.Table | None
        Wide table, or None when the files hold no decodable wind
    """
    messages: list[bytes] = []
    arrival_ns: list[int] = []
    for path, arrival in files:
        with open(path, "rb") as stream:
            split = split_bufr_messages(stream.read())
        messages += split
        arrival_ns += [int(np.datetime64(arrival, "ns").astype(np.int64))] * len(split)
    if not messages:
        return None
    table, failed = decode_bufr_messages(
        messages, np.array(arrival_ns, dtype=np.int64), family, scratch_dir
    )
    if failed:
        logger.warning(
            f"earth2bufr could not decode {failed} of {len(messages)} BUFR "
            f"messages of {len(files)} files; they are skipped"
        )
    return table


def _goes_variables(path: str, names: Sequence[str]) -> dict[str, np.ndarray]:
    with h5py.File(path, "r") as f:
        return {name: np.atleast_1d(np.asarray(f[name][()])) for name in names}


def decode_goes_dmw(
    path: str, product: str, band: int, platform: str, arrival: datetime
) -> pa.Table | None:
    """Decode the good winds of a GOES-R ABI derived motion wind NetCDF file.

    Winds are kept where ``DQF == 0`` and position, pressure, speed and direction
    are valid. Times are truncated to whole seconds, as in the GDAS dump.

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
    arrival : datetime
        S3 LastModified of the file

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
        & (pres > 0)
        & (pres <= 1100)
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
        pres=pres[keep] * 100.0,
        direction=direction[keep],
        speed=speed[keep],
        satellite_id=np.full(n, GOES_SATELLITE_ID[platform], dtype=np.float64),
        wind_method=np.full(n, method, dtype=np.float64),
        subset=[subset] * n,
        height_method=None,
        satellite_za=np.where((zenith >= 0) & (zenith <= 90), zenith, np.nan),
        arrival_ns=np.full(n, np.datetime64(arrival, "ns").astype(np.int64)),
    )


# ──────────────────────────────────────────────────────────────────────────
# Key parsing
# ──────────────────────────────────────────────────────────────────────────


def bulletin_time(name: str) -> tuple[str, datetime] | None:
    """Originator and nominal time of a WMO GTS bulletin file name.

    The heading's ``YYGGgg`` gives the day, hour and minute; the year and month come
    from the file's ``_C_CCCC_<YYYYMMDDhhmmss>`` creation stamp.

    Parameters
    ----------
    name : str
        File name, e.g. ``A_IXCN51RJTD020000_C_RJTD_20261202003931_235.bufr``

    Returns
    -------
    tuple[str, datetime] | None
        ``(CCCC, bulletin time)``, or None when the name is not a bulletin
    """
    match = _WIS2_NAME.search(name)
    if match is None:
        return None
    try:
        issued = datetime.strptime(match["stamp"], "%Y%m%d%H%M%S")
    except ValueError:
        return None
    ddhhmm = match["ddhhmm"]
    day, hour, minute = int(ddhhmm[:2]), int(ddhhmm[2:4]), int(ddhhmm[4:])
    year, month = issued.year, issued.month
    if day > issued.day:  # bulletin of the previous month
        year, month = (year, month - 1) if month > 1 else (year - 1, 12)
    try:
        return match["cccc"], datetime(year, month, day, hour, minute)
    except ValueError:
        return None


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


def _overlaps(
    windows: Sequence[tuple[datetime, datetime]],
    time: datetime,
    before: timedelta,
    after: timedelta,
) -> bool:
    """Whether ``time`` lies in some window widened by ``before`` and ``after``."""
    return any(start - before <= time <= end + after for start, end in windows)


def _naive_utc(value: datetime) -> datetime:
    if value.tzinfo is not None:
        value = value.astimezone(timezone.utc).replace(tzinfo=None)
    return value


@check_optional_dependencies(BUFR_DEPENDENCY_KEY)
class GeoObsSatwnd:
    """Near-real-time geostationary atmospheric motion vectors (AMVs).

    Collects the satellite-derived winds of the geostationary ring from their
    low-latency public feeds and types them as the NCEP GDAS ``satwnd`` dump does,
    so they can stand in for, or extend, the AMVs of :class:`NomadsGDASObsConv` and
    :class:`NNJAObsSatwnd`:

    - ``goes18``, ``goes19``: GOES-R ABI derived motion winds (``ABI-L2-DMWF`` and
      ``ABI-L2-DMWVF`` NetCDF) from the NOAA open-data buckets. Winds with
      ``DQF == 0``. Report types 240 (3.9 um), 245 (IR), 246 (WV cloud top), 247
      (WV clear sky) and 251 (visible), subsets NC005030-39 as in the dump.
    - ``himawari``: JMA Himawari AMVs (GTS group IXC, originator RJTD, BUFR
      template 3-10-014) from the WMO WIS2 global cache. Subsets NC005044-46,
      report types 252 (IR), 242 (visible), 250 (WV).
    - ``meteosat``: EUMETSAT MPEF Meteosat-9/10 AMVs (GTS groups IXV and IUV,
      originator EUMG, template 3-10-077) from the WIS2 global cache. Subsets
      NC005067-69, report types 253 (IR), 243 (visible), 254 (WV).

    GK-2A (``gk2a``), Meteosat rapid-scan (``meteosat_rapid_scan``) and Metop
    (``metop``) winds are also on WIS2 but have no validated GDAS report type;
    they are read only with ``include_untyped=True`` and their ``type`` and
    ``subset`` are null. INSAT winds (IUC) use a BUFR operator earth2bufr does not
    support and are not offered.

    BUFR is decoded with earth2bufr. A file earth2bufr rejects is split into its
    messages, which are decoded one at a time; messages that still fail are
    skipped with a warning.

    Each output row is one wind component in the columns of
    :class:`NNJAObsSatwnd` (``pres`` is the assigned height in Pa, ``class`` is
    ``"SATWND"``, ``type`` the PrepBUFR report type), plus ``arrival_time``, the
    S3 LastModified of the file the wind came from, for latency studies and
    data-cutoff experiments. A wind whose bulletin was sent more than once is
    returned once. No quality control or thinning beyond the producer flags is
    applied.

    Parameters
    ----------
    sources : Sequence[str] | None, optional
        Feeds to read, among ``"goes18"``, ``"goes19"``, ``"himawari"`` and
        ``"meteosat"`` and, with ``include_untyped=True``, ``"gk2a"``,
        ``"meteosat_rapid_scan"`` and ``"metop"``. None reads all typed feeds, and
        the untyped ones too when ``include_untyped`` is set. By default None.
    include_untyped : bool, optional
        Also return winds without a validated GDAS report type (null ``type``),
        by default False.
    time_tolerance : TimeTolerance, optional
        Observation-time window around each requested time. A single value is a
        symmetric window, a tuple ``(lower, upper)`` an asymmetric one. The
        default ``np.timedelta64(1, "h")`` keeps the winds within +/- 1 h, the
        window of NOAA's GDAS satwnd dump; widen it (e.g. 3 h for a whole
        assimilation window) to get every wind the feeds hold.
    cache : bool, optional
        Cache downloaded files locally, by default True.
    verbose : bool, optional
        Print download progress, by default True.
    async_timeout : int, optional
        Timeout in seconds for listing and downloading the files, by default 600.
        Decoding is not bounded.
    async_workers : int, optional
        Maximum concurrent downloads, by default 16.
    decode_workers : int, optional
        Threads decoding the downloaded files, by default 8.
    retries : int, optional
        Retry attempts per failed download with exponential backoff, by default 3.

    Warning
    -------
    These are live feeds for near-real-time use. The WIS2 global cache keeps only
    a few days of data (about 3.4 days at most, less for some feeds), so the
    Himawari and Meteosat winds of older times are gone; requests older than 3.5
    days raise unless only GOES feeds are read. The GOES buckets keep their full
    archive. A +/- 1 h window downloads about 10-30 MB of GOES files and a few MB
    of BUFR bulletins per requested time.

    Note
    ----
    Typing follows NOAA's GDAS satwnd dump: GOES winds were matched one to one
    with it; Himawari IXC IR/visible winds are identical to the dump and WV winds
    agree to 0.5 m/s rms (the nearest dump wind can come from another channel);
    Meteosat-9/10 winds are identical. Meteosat ``height_method`` is null because
    template 3-10-077 carries the extended height-assignment table (0-02-162)
    rather than 0-02-163.

    Licences and attribution:

    - GOES-R: NOAA open data, free to use with attribution to NOAA/NESDIS.
    - WIS2 global cache: WMO core data, free and unrestricted under the WMO
      Unified Data Policy (Resolution 1 (Cg-Ext(2021))).
    - Himawari AMVs: produced by the Japan Meteorological Agency; credit JMA.
    - Meteosat AMVs: produced by EUMETSAT.

    Additional information:

    - https://www.goes-r.gov/products/baseline-derived-motion-winds.html
    - https://registry.opendata.aws/noaa-goes/
    - https://wmo-im.github.io/wis2-guide/
    - https://www.jma.go.jp/jma/jma-eng/satellite/
    - https://www.emc.ncep.noaa.gov/mmb/data_processing/prepbufr.doc/table_2.htm

    Badges
    ------
    region:global dataclass:observation product:wind product:sat provider:noaa provider:eumetsat
    """

    SOURCE_ID = "earth2studio.data.GeoObsSatwnd"
    SCHEMA: pa.Schema = GEO_SATWND_SCHEMA

    def __init__(
        self,
        sources: Sequence[str] | None = None,
        include_untyped: bool = False,
        time_tolerance: TimeTolerance = np.timedelta64(1, "h"),
        cache: bool = True,
        verbose: bool = True,
        async_timeout: int = 600,
        async_workers: int = 16,
        decode_workers: int = 8,
        retries: int = 3,
    ) -> None:
        if sources is None:
            sources = TYPED_SOURCES + (UNTYPED_SOURCES if include_untyped else ())
        elif isinstance(sources, str):
            sources = (sources,)
        for source in sources:
            if source in UNTYPED_SOURCES and not include_untyped:
                raise ValueError(
                    f"Source {source!r} has no validated GDAS report type; pass "
                    "include_untyped=True to read it"
                )
            if source not in TYPED_SOURCES + UNTYPED_SOURCES:
                raise ValueError(
                    f"Unknown source {source!r}, choose from "
                    f"{list(TYPED_SOURCES + UNTYPED_SOURCES)}"
                )
        self._sources = tuple(dict.fromkeys(sources))
        self._include_untyped = include_untyped
        lower, upper = normalize_time_tolerance(time_tolerance)
        self._tolerance_lower = pd.to_timedelta(lower).to_pytimedelta()
        self._tolerance_upper = pd.to_timedelta(upper).to_pytimedelta()
        self._cache = cache
        self._verbose = verbose
        self.async_timeout = async_timeout
        self._async_workers = async_workers
        self._decode_workers = max(1, decode_workers)
        self._retries = retries
        self._tmp_cache_hash: str | None = uuid.uuid4().hex[:8] if not cache else None
        self._calls = _CleanupAfterLastCall(self)
        self._stores = {
            bucket: obstore_store_from_url(
                f"s3://{bucket}", max_pool_connections=async_workers
            )
            for bucket in (
                *(GOES_BUCKETS[s] for s in self._sources if s in GOES_BUCKETS),
                *([WIS2_BUCKET] if self._wis2_feeds else []),
            )
        }

    @property
    def _wis2_feeds(self) -> list[tuple[str, _WIS2Feed]]:
        return [
            (source, feed)
            for source in self._sources
            for feed in _WIS2_FEEDS.get(source, ())
        ]

    def __call__(
        self,
        time: datetime | list[datetime] | TimeArray,
        variable: str | list[str] | VariableArray,
        fields: str | list[str] | pa.Schema | None = None,
    ) -> pd.DataFrame:
        """Fetch geostationary satellite winds.

        Parameters
        ----------
        time : datetime | list[datetime] | TimeArray
            Timestamps to return data for (UTC).
        variable : str | list[str] | VariableArray
            Variables to return, among ``u`` and ``v``.
        fields : str | list[str] | pa.Schema | None, optional
            Schema fields to include in output. None returns all fields.

        Returns
        -------
        pd.DataFrame
            Winds within the time window of each requested time.

        Raises
        ------
        KeyError
            If a variable or field is not known.
        ValueError
            If a requested time is outside the feeds' retention.
        """
        return _sync_async(self.fetch, time, variable, fields)

    async def fetch(
        self,
        time: datetime | list[datetime] | TimeArray,
        variable: str | list[str] | VariableArray,
        fields: str | list[str] | pa.Schema | None = None,
    ) -> pd.DataFrame:
        """Async fetch of geostationary satellite winds.

        Parameters
        ----------
        time : datetime | list[datetime] | TimeArray
            Timestamps to return data for (UTC).
        variable : str | list[str] | VariableArray
            Variables to return, among ``u`` and ``v``.
        fields : str | list[str] | pa.Schema | None, optional
            Schema fields to include in output. None returns all fields.

        Returns
        -------
        pd.DataFrame
            Winds within the time window of each requested time.
        """
        with self._calls:
            return await self._fetch(time, variable, fields)

    async def _fetch(
        self,
        time: datetime | list[datetime] | TimeArray,
        variable: str | list[str] | VariableArray,
        fields: str | list[str] | pa.Schema | None = None,
    ) -> pd.DataFrame:
        time_list, variable_list = prep_data_inputs(time, variable)
        for v in variable_list:
            if v not in GeoObsSatwndLexicon.VOCAB:
                raise KeyError(
                    f"Variable {v!r} not in GeoObsSatwndLexicon, choose from "
                    f"{list(GeoObsSatwndLexicon.VOCAB)}"
                )
        output_fields = self.resolve_fields(fields)
        schema = (
            self.SCHEMA
            if output_fields is None
            else pa.schema([self.SCHEMA.field(name) for name in output_fields])
        )
        self._validate_time(time_list, wis2=bool(self._wis2_feeds))
        windows = _merge_windows(
            time_list, self._tolerance_lower, self._tolerance_upper
        )

        async def download() -> list[GeoSatwndTask]:
            tasks = await self._create_tasks(windows)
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
                desc="Fetching geostationary satellite winds",
                verbose=self._verbose,
            )
            return tasks

        tasks = await asyncio.wait_for(download(), self.async_timeout)
        # Decoding is CPU bound; it runs off the event loop
        table = await asyncio.to_thread(self._compile, tasks, windows)
        table = _to_long(table, variable_list, self.SCHEMA)
        return to_dataframe(table, schema, self.SOURCE_ID)

    async def _create_tasks(
        self, windows: list[tuple[datetime, datetime]]
    ) -> list[GeoSatwndTask]:
        """List the feeds and keep the files that can hold winds in ``windows``."""
        listings: list[tuple[str, str, str, _WIS2Feed | None]] = []
        for source in self._sources:
            if source in GOES_BUCKETS:
                bucket = GOES_BUCKETS[source]
                hours: set[datetime] = set()
                for start, end in windows:
                    hour = (start - _GOES_SCAN_SLACK).replace(
                        minute=0, second=0, microsecond=0
                    )
                    while hour <= end:
                        hours.add(hour)
                        hour += timedelta(hours=1)
                for hour in sorted(hours):
                    for product in GOES_PRODUCTS:
                        prefix = f"{product}/{hour:%Y/%j/%H}/"
                        listings.append((source, bucket, prefix, None))
        for source, wis2_feed in self._wis2_feeds:
            listings.append((source, WIS2_BUCKET, wis2_feed.prefix, wis2_feed))

        listed = await gather_with_concurrency(
            [self._list_objects(bucket, prefix) for _, bucket, prefix, _ in listings],
            max_workers=self._async_workers,
        )
        tasks: dict[str, GeoSatwndTask] = {}
        for (source, bucket, _, feed), objects in zip(listings, listed):
            for key, arrival in objects:
                name = key.rsplit("/", 1)[-1]
                if feed is None:
                    scan = goes_scan(name)
                    if scan is None or not _overlaps(
                        windows, scan[3], _GOES_SCAN_SLACK, timedelta(0)
                    ):
                        continue
                    task = GeoSatwndTask(
                        source, bucket, key, arrival, goes_band=scan[:3]
                    )
                    tasks[task.uri] = task
                else:
                    bulletin = bulletin_time(name)
                    if (
                        bulletin is None
                        or bulletin[0] not in feed.originators
                        or not _overlaps(windows, bulletin[1], *_BULLETIN_SLACK)
                    ):
                        continue
                    task = GeoSatwndTask(
                        source, bucket, key, arrival, family=feed.family
                    )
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

    async def _fetch_remote_file(self, task: GeoSatwndTask) -> str:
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
        self, tasks: list[GeoSatwndTask], windows: list[tuple[datetime, datetime]]
    ) -> pa.Table:
        """Decode the downloaded files into one wide table cut to ``windows``."""
        scratch = os.path.join(self.cache, f"split_{uuid.uuid4().hex[:8]}")
        cached = [t for t in tasks if os.path.isfile(self.local_path(t.uri))]
        # GOES files one by one; WIS2 bulletins are small, so the bulletins of a
        # typing family are decoded together in chunks, paying earth2bufr's
        # per-file cost once per chunk
        jobs: list[tuple[str | None, list[GeoSatwndTask]]] = [
            (None, [t]) for t in cached if t.goes_band is not None
        ]
        families: dict[str | None, list[GeoSatwndTask]] = {}
        for task in cached:
            if task.goes_band is None:
                families.setdefault(task.family, []).append(task)
        for family, members in families.items():
            jobs.extend(
                (family, members[i : i + _BULLETINS_PER_DECODE])
                for i in range(0, len(members), _BULLETINS_PER_DECODE)
            )

        def decode(job: tuple[str | None, list[GeoSatwndTask]]) -> pa.Table | None:
            family, members = job
            try:
                task = members[0]
                if task.goes_band is not None:
                    product, band, platform = task.goes_band
                    return decode_goes_dmw(
                        self.local_path(task.uri), product, band, platform, task.arrival
                    )
                return decode_wis2_files(
                    [(self.local_path(t.uri), t.arrival) for t in members],
                    family,
                    scratch,
                )
            except Exception as error:  # noqa: BLE001
                logger.warning(f"Skipping {members[0].uri} and others: {error}")
                return None

        try:
            with ThreadPoolExecutor(self._decode_workers) as pool:
                decoded = list(pool.map(decode, jobs))
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        tables = [t for t in decoded if t is not None and t.num_rows]
        if not tables:
            return pa.table({})
        table = concat_tables(tables)
        stamp = table.column("time").to_numpy().astype("datetime64[ns]")
        keep = np.zeros(len(stamp), dtype=bool)
        for start, end in windows:
            keep |= (stamp >= np.datetime64(start, "ns")) & (
                stamp <= np.datetime64(end, "ns")
            )
        if not self._include_untyped:
            keep &= table.column("type").is_valid().to_numpy(zero_copy_only=False)
        table = table.filter(pa.array(keep))
        # Re-sent bulletins carry the same winds
        key = table.select(
            [
                "time",
                "lat",
                "lon",
                "pres",
                "satellite_id",
                "wind_method",
                "observation_u",
                "observation_v",
            ]
        ).to_pandas()
        return table.filter(pa.array(~key.duplicated().to_numpy()))

    @classmethod
    def _validate_time(cls, times: list[datetime], wis2: bool = True) -> None:
        """Validate requested times against the feeds' retention.

        Parameters
        ----------
        times : list[datetime]
            Requested times (naive UTC)
        wis2 : bool, optional
            Whether WIS2 feeds are read, by default True
        """
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        for t in times:
            if t > now + timedelta(hours=6):
                raise ValueError(
                    f"Requested time {t} is in the future; the winds are published "
                    "20-60 minutes after observation"
                )
            if wis2 and t < now - _WIS2_MAX_AGE:
                raise ValueError(
                    f"Requested time {t} is older than the WIS2 global cache "
                    f"retention (~{_WIS2_MAX_AGE.days} days); for older times read "
                    "only GOES (sources=['goes18', 'goes19']) or use NNJAObsSatwnd"
                )

    @staticmethod
    def _cache_key(uri: str) -> str:
        return hashlib.sha256(uri.encode()).hexdigest()

    def local_path(self, uri: str) -> str:
        """Return the cache path of a remote file.

        Parameters
        ----------
        uri : str
            ``s3://bucket/key`` of the file

        Returns
        -------
        str
            Local path
        """
        return os.path.join(self.cache, self._cache_key(uri))

    @property
    def cache(self) -> str:
        """Get the appropriate cache location."""
        root = os.path.join(datasource_cache_root(), "geo_satwnd")
        if not self._cache:
            return os.path.join(root, f"tmp_geo_satwnd_{self._tmp_cache_hash}")
        return root

    def cleanup(self) -> None:
        """Remove temporary files when persistent caching is disabled."""
        if not self._cache:
            shutil.rmtree(self.cache, ignore_errors=True)

    @classmethod
    def available(cls, time: datetime | np.datetime64) -> bool:
        """Check if a time is within the retention of the default feeds.

        Parameters
        ----------
        time : datetime | np.datetime64
            Date time to check.

        Returns
        -------
        bool
            True if the time is within the WIS2 global cache retention.
        """
        if isinstance(time, np.datetime64):
            _time = timearray_to_datetime([time])[0]
        else:
            _time = time
        try:
            cls._validate_time([_naive_utc(_time)])
        except ValueError:
            return False
        return True

    @classmethod
    def resolve_fields(
        cls,
        fields: str | list[str] | pa.Schema | None = None,
    ) -> list[str] | None:
        """Resolve and validate the requested output fields.

        Parameters
        ----------
        fields : str | list[str] | pa.Schema | None, optional
            Fields to include in output. None returns all fields.

        Returns
        -------
        list[str] | None
            Validated list of field names, or None for all fields.

        Raises
        ------
        KeyError
            If a field is not in the schema.
        """
        if fields is None:
            return None
        if isinstance(fields, str):
            fields = [fields]
        if isinstance(fields, pa.Schema):
            fields = fields.names
        schema_names = set(cls.SCHEMA.names)
        for f in fields:
            if f not in schema_names:
                raise KeyError(
                    f"Field '{f}' not in {cls.__name__} SCHEMA. "
                    f"Available: {cls.SCHEMA.names}"
                )
        return list(fields)
