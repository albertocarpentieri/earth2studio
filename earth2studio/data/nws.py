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
import gzip
import json
import math
import os
import re
import shutil
import time as _time
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import obstore
import pandas as pd
import pyarrow as pa
from loguru import logger

from earth2studio.data.utils import (
    _CleanupAfterLastCall,
    _sync_async,
    async_retry,
    datasource_cache_root,
    gather_with_concurrency,
    obstore_store_from_url,
    prep_data_inputs,
)
from earth2studio.data.utils_bufr import (
    constant_dictionary,
    masked,
    timestamps_ns,
)
from earth2studio.data.utils_ncep import (
    NCEP_CONVENTIONAL_PUBLIC_SCHEMA,
    assemble_frame,
    resolve_output_schema,
)
from earth2studio.lexicon.nws import NWS_METARLexicon
from earth2studio.utils.time import normalize_time_tolerance, timearray_to_datetime
from earth2studio.utils.type import TimeArray, TimeTolerance, VariableArray

NWS_METAR_STORE_URL = "https://tgftp.nws.noaa.gov"
NWS_METAR_PREFIX = "data/observations/metar/cycles"
AWC_STORE_URL = "https://aviationweather.gov"
AWC_STATIONS_KEY = "data/cache/stations.cache.json.gz"

# Each hourly cycle file is overwritten 24 h after it was started
_MAX_AGE = timedelta(hours=24)
# Refresh the cached station table after this age
_STATION_TABLE_MAX_AGE = timedelta(days=7)
# A report stamped later than this after its file's Last-Modified time is dropped
_MAX_FUTURE = timedelta(minutes=30)

# PrepBUFR conventions shared with NomadsGDASObsConv METAR rows
_MASS_TYPE = 187
_WIND_TYPE = 287
_WIND_CAT = 6
_CLASS = "ADPSFC"
# PrepBUFR quality mark 2: neutral or not checked
_QUALITY_NOT_CHECKED = 2
# NomadsGDASObsConv emits pressure observations at or above this pressure only
_PRESSURE_MIN_HPA = 500.0

_KT = 0.514444  # m/s per knot
_INHG = 33.8639  # hPa per inch of mercury
# Altimeter setting equation of the ICAO standard atmosphere:
# QNH = (p**N + K * elevation)**(1/N), hPa and m.
_ALT_N = 0.190284
_ALT_K = 1013.25**_ALT_N * 0.0065 / 288.15

_STAMP = re.compile(r"^(\d{4})/(\d{2})/(\d{2}) (\d{2}):(\d{2})$")
_HEAD = re.compile(
    r"^(?:(?:METAR|SPECI)\s+)?(COR\s+)?([A-Z][A-Z0-9]{3})\s+(\d{2})(\d{2})(\d{2})Z?\s*(.*)$"
)
_WIND = re.compile(r"^(VRB|\d{3}|///)(\d{2,3}|//)(?:G(\d{2,3}))?(KT|MPS|KMH)$")
_TEMP = re.compile(r"^(M?\d{2})/(M?\d{2})?$")
_QNH = re.compile(r"^([AQ])(\d{4})$")
_TGROUP = re.compile(r"^T([01])(\d{3})(?:([01])(\d{3}))?$")
_SLP = re.compile(r"^SLP(\d{3})$")
_CORRECTION = re.compile(r"^(COR|CC[A-Z])$")
_TREND = {"RMK", "TEMPO", "BECMG", "NOSIG"}
_SPEED = {"KT": _KT, "MPS": 1.0, "KMH": 1.0 / 3.6}


@dataclass
class _NWSMetarTask:
    """One hourly cycle file to download and decode."""

    hour: int
    uri: str
    local_path: str | None = None
    arrival: datetime | None = None


class NWS_METAR:
    """Near-real-time METAR/SPECI surface reports from the NOAA/NWS text feed.

    Downloads the hourly METAR cycle files published by the National Weather
    Service (``https://tgftp.nws.noaa.gov/data/observations/metar/cycles/HHZ.TXT``),
    decodes the plain-text reports and returns them as conventional surface
    observations in the long format of :class:`NomadsGDASObsConv`, with the
    PrepBUFR conventions NCEP uses for METAR reports:

    - type 187 (mass) rows: ``t``, ``q`` and ``pres``, with ``level_cat`` 0 and
      ``elev`` the station elevation
    - type 287 (wind) rows: ``u`` and ``v``, with ``level_cat`` 6 and null
      ``elev``

    Station pressure is computed from the altimeter setting and the station
    elevation (or from the sea-level pressure remark when there is no altimeter
    group), and specific humidity from the dew point at that pressure. Reports
    carry no quality control; ``quality`` and ``pressure_quality`` are PrepBUFR
    quality mark 2 ("not checked").

    METAR text gives no station position. Latitude, longitude and elevation come
    from the station table of the NOAA Aviation Weather Center
    (``https://aviationweather.gov/data/cache/stations.cache.json.gz``), which
    is downloaded on first use and refreshed weekly. Reports from stations not
    in that table are dropped.

    In addition to the columns of :class:`NomadsGDASObsConv`, the output has an
    ``arrival_time`` column: the Last-Modified time of the cycle file a report
    was read from. It is an upper bound on when the report became available.
    ``cycle_time`` is the hour of that cycle file. When one report is found in
    several files, or is corrected, the latest correction is kept, then the
    earliest arrival.

    Parameters
    ----------
    time_tolerance : TimeTolerance, optional
        Time tolerance window for filtering observations. Accepts a single value
        (symmetric +/- window) or a tuple (lower, upper) for asymmetric windows,
        by default np.timedelta64(10, "m").
    cache : bool, optional
        Cache downloaded files locally, by default True. Cycle files are keyed by
        their Last-Modified time, so a file that has changed is downloaded again.
    verbose : bool, optional
        Print download progress, by default True.
    async_timeout : int, optional
        Timeout in seconds for downloading the files, by default 600.
    async_workers : int, optional
        Maximum concurrent async download tasks, by default 8.
    retries : int, optional
        Number of retry attempts per failed download with exponential
        backoff, by default 3.

    Warning
    -------
    This is a live feed with short retention, intended for near-real-time use
    only. Each hourly cycle file accumulates the reports received for one UTC
    hour and is overwritten 24 hours later, so only roughly the last 24 hours
    of observations are available, and reports keep arriving for several hours
    after the hour. Each cycle file is about 1-3 MB.

    Note
    ----
    NOAA data is open and free to use; NOAA requests attribution of the data
    source. Additional information on the data:

    - https://tgftp.nws.noaa.gov/data/observations/metar/cycles/
    - https://aviationweather.gov/data/api/
    - https://www.weather.gov/media/wrh/mesowest/metar_decode_key.pdf

    Badges
    ------
    region:global dataclass:observation product:wind product:temp product:atmos product:insitu provider:noaa
    """

    SOURCE_ID = "NWS_METAR"

    SCHEMA: pa.Schema = pa.schema(
        [
            *NCEP_CONVENTIONAL_PUBLIC_SCHEMA,
            pa.field(
                "arrival_time",
                pa.timestamp("ns"),
                nullable=True,
                metadata={
                    "description": (
                        "Last-Modified time of the NWS cycle file the report was "
                        "read from, an upper bound on when it became available"
                    )
                },
            ),
        ]
    )

    def __init__(
        self,
        time_tolerance: TimeTolerance = np.timedelta64(10, "m"),
        cache: bool = True,
        verbose: bool = True,
        async_timeout: int = 600,
        async_workers: int = 8,
        retries: int = 3,
    ) -> None:
        lower, upper = normalize_time_tolerance(time_tolerance)
        self._tolerance_lower = pd.to_timedelta(lower).to_pytimedelta()
        self._tolerance_upper = pd.to_timedelta(upper).to_pytimedelta()
        self._cache = cache
        self._verbose = verbose
        self.async_timeout = async_timeout
        self._async_workers = async_workers
        self._retries = retries
        self._tmp_cache_hash: str | None = uuid.uuid4().hex[:8] if not cache else None
        self._calls = _CleanupAfterLastCall(self)
        self._store = obstore_store_from_url(
            NWS_METAR_STORE_URL, max_pool_connections=async_workers
        )
        self._station_store = obstore_store_from_url(
            AWC_STORE_URL, max_pool_connections=1
        )

    def __call__(
        self,
        time: datetime | list[datetime] | TimeArray,
        variable: str | list[str] | VariableArray,
        fields: str | list[str] | pa.Schema | None = None,
    ) -> pd.DataFrame:
        """Fetch METAR surface observations.

        Parameters
        ----------
        time : datetime | list[datetime] | TimeArray
            Timestamps to return data for (UTC).
        variable : str | list[str] | VariableArray
            Variables to return. Must be in :class:`NWS_METARLexicon`.
        fields : str | list[str] | pa.Schema | None, optional
            Schema fields to include in output. None returns all fields.

        Returns
        -------
        pd.DataFrame
            Observation data matching the requested time/variable window.

        Raises
        ------
        KeyError
            If a variable is not found in the lexicon.
        ValueError
            If requested time is out of valid range.
        """
        return _sync_async(self.fetch, time, variable, fields)

    async def fetch(
        self,
        time: datetime | list[datetime] | TimeArray,
        variable: str | list[str] | VariableArray,
        fields: str | list[str] | pa.Schema | None = None,
    ) -> pd.DataFrame:
        """Async fetch of METAR surface observations.

        Parameters
        ----------
        time : datetime | list[datetime] | TimeArray
            Timestamps to return data for (UTC).
        variable : str | list[str] | VariableArray
            Variables to return.
        fields : str | list[str] | pa.Schema | None, optional
            Schema fields to include in output.

        Returns
        -------
        pd.DataFrame
            Observation data.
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
            if v not in NWS_METARLexicon.VOCAB:
                raise KeyError(
                    f"Variable '{v}' not in NWS_METARLexicon. "
                    f"Available: {list(NWS_METARLexicon.VOCAB)}"
                )
        schema = resolve_output_schema(
            self.SCHEMA, fields, class_name=type(self).__name__
        )
        self._validate_time(time_list)

        tasks = self._create_tasks(time_list)
        coros = [
            async_retry(
                self.fetch_wrapper,
                task,
                retries=self._retries,
                backoff=1.0,
                task_timeout=120.0,
                exceptions=(OSError, IOError, TimeoutError, ConnectionError),
            )
            for task in tasks
        ]
        coros.append(
            async_retry(
                self._fetch_station_table,
                retries=self._retries,
                backoff=1.0,
                task_timeout=120.0,
                exceptions=(OSError, IOError, TimeoutError, ConnectionError),
            )
        )
        await asyncio.wait_for(
            gather_with_concurrency(
                coros,
                max_workers=self._async_workers,
                desc="Fetching NWS METAR cycle files",
                verbose=self._verbose,
            ),
            self.async_timeout,
        )
        stations = load_station_table(self._station_table_path)
        table = self._compile_table(tasks, stations, time_list)
        return assemble_frame(
            [(None, table)],
            "long",
            variable_list,
            self.SCHEMA,
            schema,
            self.SOURCE_ID,
        )

    def _create_tasks(self, times: list[datetime]) -> list[_NWSMetarTask]:
        """Cycle files that can hold reports in the requested windows.

        The file of hour HH holds reports from about HH-1h to HH+1h, so a window
        [a, b] needs the files of the hours floor(a) to floor(b) + 1h. Hours
        repeat every 24 h, so at most 24 files are fetched.
        """
        hours: set[int] = set()
        for t in times:
            start = (t + self._tolerance_lower).replace(
                minute=0, second=0, microsecond=0
            )
            end = (t + self._tolerance_upper).replace(
                minute=0, second=0, microsecond=0
            ) + timedelta(hours=1)
            n = min(int((end - start) / timedelta(hours=1)) + 1, 24)
            hours.update((start + timedelta(hours=i)).hour for i in range(n))
        return [
            _NWSMetarTask(hour=h, uri=f"{NWS_METAR_PREFIX}/{h:02d}Z.TXT")
            for h in sorted(hours)
        ]

    async def fetch_wrapper(self, task: _NWSMetarTask) -> None:
        """Download one cycle file, recording its local path and arrival time."""
        task.local_path, task.arrival = await self.fetch_array(task.uri)

    async def fetch_array(self, uri: str) -> tuple[str, datetime]:
        """Download a cycle file unless the cached copy has the same Last-Modified
        time.

        Parameters
        ----------
        uri : str
            Object key of the cycle file

        Returns
        -------
        tuple[str, datetime]
            Local path and Last-Modified time (naive UTC) of the file
        """
        os.makedirs(self.cache, exist_ok=True)
        head = await obstore.head_async(self._store, uri)
        path = self._snapshot_path(uri, head["last_modified"])
        if os.path.isfile(path):
            return path, _naive_utc(head["last_modified"])
        result = await obstore.get_async(self._store, uri)
        body = await result.bytes_async()
        last_modified = result.meta["last_modified"]
        path = self._snapshot_path(uri, last_modified)
        _write_atomic(path, bytes(body))
        # Older snapshots of the same file are superseded
        name = os.path.basename(path)
        prefix = name.split("_", 1)[0] + "_"
        for other in os.listdir(self.cache):
            if other.startswith(prefix) and other != name:
                try:
                    os.remove(os.path.join(self.cache, other))
                except OSError:
                    pass
        return path, _naive_utc(last_modified)

    async def _fetch_station_table(self) -> None:
        """Download the AWC station table unless a fresh copy is cached."""
        path = self._station_table_path
        if os.path.isfile(path):
            age = _time.time() - os.path.getmtime(path)
            if age < _STATION_TABLE_MAX_AGE.total_seconds():
                return
        os.makedirs(os.path.dirname(path), exist_ok=True)
        result = await obstore.get_async(self._station_store, AWC_STATIONS_KEY)
        body = await result.bytes_async()
        _write_atomic(path, bytes(body))

    def _compile_table(
        self,
        tasks: list[_NWSMetarTask],
        stations: dict[str, tuple[float, float, float]],
        times: list[datetime],
    ) -> pa.Table:
        """Decode the downloaded cycle files into one wide table for the
        requested windows."""
        best: dict[tuple[str, datetime], tuple] = {}
        for task in tasks:
            if task.local_path is None or task.arrival is None:
                continue
            with open(task.local_path, encoding="ascii", errors="replace") as f:
                text = f.read()
            pairs = read_cycle_file(text)
            cycle = cycle_hour(pairs, task.hour, task.arrival)
            for stamp, report_text in pairs:
                report = parse_report(report_text)
                if report is None:
                    continue
                t = resolve_time(report["day"], report["hour"], report["minute"], stamp)
                if t is None or t > task.arrival + _MAX_FUTURE:
                    continue
                key = (report["sid"], t)
                # Latest correction, then earliest arrival, then a report with an
                # altimeter group, then the longest text, then the text itself
                rank = (
                    -report["cor"],
                    task.arrival,
                    report["alt"] is None,
                    -len(report_text),
                    report_text,
                )
                old = best.get(key)
                if old is None or rank < old[0]:
                    best[key] = (rank, report, cycle)

        windows = [
            (t + self._tolerance_lower, t + self._tolerance_upper) for t in times
        ]
        rows: list[dict[str, Any]] = []
        missing: Counter = Counter()
        for (sid, t), (rank, report, cycle) in best.items():
            if not any(lo <= t <= hi for lo, hi in windows):
                continue
            station = stations.get(sid)
            if station is None:
                missing[sid] += 1
                continue
            rows.extend(report_rows(report, t, rank[1], cycle, station))
        if missing:
            logger.debug(
                f"[{self.SOURCE_ID}] dropped reports of {len(missing)} stations "
                "without metadata"
            )
        rows.sort(key=lambda r: (r["time"], r["station"], r["type"]))
        return rows_to_table(rows)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    @classmethod
    def _validate_time(cls, times: list[datetime]) -> None:
        """Validate requested times against the retention of the NWS feed."""
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        for t in times:
            if t > now + timedelta(hours=1):
                raise ValueError(
                    f"Requested time {t} is in the future. NWS METAR cycle "
                    "files hold reports received so far."
                )
            if t < now - _MAX_AGE:
                raise ValueError(
                    f"Requested time {t} is older than {_MAX_AGE}. The NWS METAR "
                    "cycle files are overwritten after 24 hours."
                )

    # ------------------------------------------------------------------
    # Cache helpers
    # ------------------------------------------------------------------
    def _snapshot_path(self, uri: str, last_modified: datetime) -> str:
        name = os.path.basename(uri).removesuffix(".TXT")
        stamp = _naive_utc(last_modified).strftime("%Y%m%dT%H%M%S")
        return os.path.join(self.cache, f"{name}_{stamp}.TXT")

    @property
    def _station_table_path(self) -> str:
        return os.path.join(self.cache, "stations", "stations.cache.json.gz")

    @property
    def cache(self) -> str:
        """Get the appropriate cache location."""
        root = os.path.join(datasource_cache_root(), "nws_metar")
        if not self._cache:
            return os.path.join(root, f"tmp_nws_metar_{self._tmp_cache_hash}")
        return root

    def cleanup(self) -> None:
        """Remove temporary files when persistent caching is disabled."""
        if not self._cache:
            shutil.rmtree(self.cache, ignore_errors=True)

    @classmethod
    def available(cls, time: datetime | np.datetime64) -> bool:
        """Check if a date time is within the retention of the NWS feed.

        Parameters
        ----------
        time : datetime | np.datetime64
            Date time to check.

        Returns
        -------
        bool
            True if the time falls within the last 24 hours.
        """
        if isinstance(time, np.datetime64):
            _time_ = timearray_to_datetime([time])[0]
        else:
            _time_ = time
        try:
            cls._validate_time([_time_])
        except ValueError:
            return False
        return True

    @classmethod
    def resolve_fields(
        cls,
        fields: str | list[str] | pa.Schema | None = None,
    ) -> pa.Schema:
        """Resolve and validate the requested output fields.

        Parameters
        ----------
        fields : str | list[str] | pa.Schema | None, optional
            Fields to include in output. None returns all fields.

        Returns
        -------
        pa.Schema
            Subset of :attr:`SCHEMA`.

        Raises
        ------
        KeyError
            If a field is not in the schema.
        TypeError
            If a schema field has a different type than in :attr:`SCHEMA`.
        """
        return resolve_output_schema(cls.SCHEMA, fields, class_name=cls.__name__)


# ----------------------------------------------------------------------
# Station table
# ----------------------------------------------------------------------
def load_station_table(path: str) -> dict[str, tuple[float, float, float]]:
    """Read the AWC station table.

    Parameters
    ----------
    path : str
        Path of ``stations.cache.json.gz`` (gzip JSON list with ``icaoId``,
        ``lat``, ``lon`` and ``elev`` in m)

    Returns
    -------
    dict[str, tuple[float, float, float]]
        ICAO identifier to (latitude, longitude in [0, 360), elevation in m)
    """
    with gzip.open(path, "rt", encoding="utf-8") as f:
        entries = json.load(f)
    out: dict[str, tuple[float, float, float]] = {}
    for e in entries:
        sid, lat, lon, elev = e.get("icaoId"), e.get("lat"), e.get("lon"), e.get("elev")
        if not sid or lat is None or lon is None or elev is None:
            continue
        # The highest airport is at 4,411 m; larger values are entries in feet
        if not (-90 <= lat <= 90 and -180 <= lon <= 360 and -500 <= elev <= 4500):
            continue
        out.setdefault(sid, (float(lat), float(lon) % 360.0, float(elev)))
    return out


# ----------------------------------------------------------------------
# Cycle file and report parsing
# ----------------------------------------------------------------------
def read_cycle_file(text: str) -> list[tuple[datetime, str]]:
    """Unique (NWS time stamp, report) pairs of a cycle file.

    A cycle file is a sequence of blocks separated by blank lines; the first line
    of a block is the observation time as decoded by NWS (``YYYY/MM/DD hh:mm``)
    and the report follows without the METAR/SPECI keyword.
    """
    pairs: dict[tuple[datetime, str], None] = {}
    for block in text.split("\n\n"):
        lines = block.strip().split("\n")
        if len(lines) < 2:
            continue
        m = _STAMP.match(lines[0].strip())
        if not m:
            continue
        try:
            year, month, day, hour, minute = (int(g) for g in m.groups())
            stamp = datetime(year, month, day, hour, minute)
        except ValueError:
            continue
        pairs[(stamp, " ".join(" ".join(lines[1:]).split()))] = None
    return list(pairs)


def cycle_hour(
    pairs: list[tuple[datetime, str]], hour: int, arrival: datetime
) -> datetime:
    """The UTC hour a cycle file belongs to: hour ``hour`` on the most frequent
    date among the time stamps of that hour in its :func:`read_cycle_file`
    ``pairs``, else the latest such hour not after the file's Last-Modified
    time."""
    dates: Counter = Counter()
    for stamp, _ in pairs:
        if stamp.hour == hour:
            dates[stamp.date()] += 1
    if dates:
        day = dates.most_common(1)[0][0]
        return datetime(day.year, day.month, day.day, hour)
    cycle = arrival.replace(hour=hour, minute=0, second=0, microsecond=0)
    return cycle - timedelta(days=1) if cycle > arrival else cycle


def resolve_time(day: int, hour: int, minute: int, ref: datetime) -> datetime | None:
    """The time of a day/hour/minute group in the month that puts it closest to
    ``ref``."""
    best = None
    for dm in (-1, 0, 1):
        y, mo = ref.year, ref.month + dm
        if mo < 1:
            y, mo = y - 1, 12
        elif mo > 12:
            y, mo = y + 1, 1
        try:
            t = datetime(y, mo, day, hour, minute)
        except ValueError:
            continue
        if best is None or abs(t - ref) < abs(best - ref):
            best = t
    return best


def _celsius(s: str) -> float:
    return 0.0 - float(s[1:]) if s.startswith("M") else float(s)


def parse_report(text: str) -> dict[str, Any] | None:
    """Parse one METAR/SPECI report.

    Parameters
    ----------
    text : str
        Report text, with or without the METAR/SPECI keyword

    Returns
    -------
    dict[str, Any] | None
        None for a report without station/time group or a NIL report. Otherwise
        keys ``sid``, ``day``, ``hour``, ``minute``, ``auto``, ``cor`` (0 original,
        1 COR/CCA, 2 CCB, ...), ``wdir`` (deg, None for VRB), ``wspd``, ``gust``
        (m/s), ``vrb``, ``T``, ``Td`` (C), ``alt`` (altimeter setting, hPa) and
        ``slp`` (sea-level pressure, hPa); absent values are None.
    """
    m = _HEAD.match(text)
    if not m:
        return None
    # The end-of-report sign "=" can be attached to the last group
    tokens = m.group(6).replace("=", " ").split()
    if "NIL" in tokens[:3]:
        return None
    r: dict[str, Any] = {
        "sid": m.group(2),
        "day": int(m.group(3)),
        "hour": int(m.group(4)),
        "minute": int(m.group(5)),
        "auto": False,
        "cor": 1 if m.group(1) else 0,
        "wdir": None,
        "wspd": None,
        "gust": None,
        "vrb": False,
        "T": None,
        "Td": None,
        "alt": None,
        "slp": None,
    }
    if r["day"] < 1 or r["day"] > 31 or r["hour"] > 23 or r["minute"] > 59:
        return None
    # Modifiers after the time group: AUTO, COR and the Canadian CCA/CCB/...
    i = 0
    while i < len(tokens) and i < 3:
        if tokens[i] == "AUTO":
            r["auto"] = True
        elif _CORRECTION.match(tokens[i]):
            cor = 1 if tokens[i] == "COR" else ord(tokens[i][2]) - ord("A") + 1
            r["cor"] = max(r["cor"], cor)
        else:
            break
        i += 1
    end = next((j for j in range(i, len(tokens)) if tokens[j] in _TREND), len(tokens))
    body = tokens[i:end]
    # The remarks follow RMK, which can come after a trend group
    remarks = tokens[tokens.index("RMK", end) + 1 :] if "RMK" in tokens[end:] else []
    t_seen = False
    for tok in body:
        if r["wspd"] is None and not t_seen:
            w = _WIND.match(tok)
            if w:
                if w.group(2) != "//" and w.group(1) != "///":
                    r["wspd"] = float(w.group(2)) * _SPEED[w.group(4)]
                    r["gust"] = (
                        float(w.group(3)) * _SPEED[w.group(4)] if w.group(3) else None
                    )
                    r["vrb"] = w.group(1) == "VRB"
                    r["wdir"] = None if r["vrb"] else float(w.group(1))
                continue
        td = _TEMP.match(tok)
        if td and not t_seen:
            t_seen = True
            r["T"] = _celsius(td.group(1))
            r["Td"] = _celsius(td.group(2)) if td.group(2) else None
            continue
        q = _QNH.match(tok)
        # With both an A and a Q group the A group is kept (0.01 inHg < 1 hPa)
        if q and (r["alt"] is None or q.group(1) == "A"):
            v = float(q.group(2))
            r["alt"] = v / 100.0 * _INHG if q.group(1) == "A" else v
    for k, tok in enumerate(remarks):
        tg = _TGROUP.match(tok)
        if tg:
            # Tenths of a degree; used when within 1 degree of the body group
            t10 = (-1.0 if tg.group(1) == "1" else 1.0) * float(tg.group(2)) / 10.0
            t10 += 0.0
            if r["T"] is None or abs(t10 - r["T"]) <= 1.0:
                r["T"] = t10
                if tg.group(3):
                    d10 = (-1.0 if tg.group(3) == "1" else 1.0) * float(tg.group(4))
                    d10 = d10 / 10.0 + 0.0
                    if r["Td"] is None or abs(d10 - r["Td"]) <= 1.0:
                        r["Td"] = d10
            continue
        s = _SLP.match(tok)
        if s:
            v = float(s.group(1)) / 10.0
            r["slp"] = v + (1000.0 if v < 50.0 else 900.0)
        elif tok == "COR" and k + 1 < len(remarks) and remarks[k + 1].isdigit():
            r["cor"] = max(r["cor"], 1)
    if r["alt"] is not None and not 850.0 <= r["alt"] <= 1090.0:
        r["alt"] = None
    return r


# ----------------------------------------------------------------------
# Physical conversions
# ----------------------------------------------------------------------
def station_pressure_from_altimeter(alt_hpa: float, elev_m: float) -> float | None:
    """Invert the altimeter setting equation: pressure (hPa) at the station
    elevation."""
    x = alt_hpa**_ALT_N - _ALT_K * elev_m
    return x ** (1.0 / _ALT_N) if x > 0 else None


def station_pressure_from_mslp(
    mslp_hpa: float, elev_m: float, t_k: float | None
) -> float | None:
    """Invert the reduction to mean sea level with a 6.5 K/km lapse rate, for
    stations below 800 m (hPa)."""
    if elev_m > 800:
        return None
    t0 = (t_k if t_k is not None else 288.15) + 0.0065 * elev_m
    return mslp_hpa * (1.0 - 0.0065 * elev_m / t0) ** 5.257


def specific_humidity(t_k: float, td_k: float, p_pa: float) -> float | None:
    """Specific humidity (kg/kg) from the dew point; None if the dew point is
    more than 0.5 K above the temperature."""
    if td_k > t_k + 0.5:
        return None
    td_k = min(td_k, t_k)
    e = 611.2 * math.exp(17.67 * (td_k - 273.15) / (td_k - 29.65))
    return 0.622 * e / (p_pa - 0.378 * e)


def wind_components(
    wdir: float | None, wspd: float | None
) -> tuple[float, float] | None:
    """(u, v) in m/s from the direction the wind blows from and its speed."""
    if wdir is None or wspd is None or not 0 <= wdir <= 360 or not 0 <= wspd <= 150:
        return None
    r = math.radians(wdir)
    return -wspd * math.sin(r) + 0.0, -wspd * math.cos(r) + 0.0


def report_rows(
    report: dict[str, Any],
    t: datetime,
    arrival: datetime,
    cycle: datetime,
    station: tuple[float, float, float],
) -> list[dict[str, Any]]:
    """Wide rows of one parsed report: the type 187 mass row and, with a wind
    direction or a calm wind, the type 287 wind row.

    Parameters
    ----------
    report : dict[str, Any]
        Output of :func:`parse_report`
    t : datetime
        Observation time
    arrival : datetime
        Arrival time of the report
    cycle : datetime
        Hour of the cycle file the report was read from
    station : tuple[float, float, float]
        Latitude, longitude in [0, 360) and elevation (m) of the station

    Returns
    -------
    list[dict[str, Any]]
        Rows with the station pressure in hPa (``pob``), temperature in K,
        specific humidity in kg/kg and wind components in m/s; empty if the
        report has no usable pressure.
    """
    lat, lon, elev = station
    p = None
    if report["alt"] is not None:
        p = station_pressure_from_altimeter(report["alt"], elev)
    elif report["slp"] is not None:
        t_k = report["T"] + 273.15 if report["T"] is not None else None
        p = station_pressure_from_mslp(report["slp"], elev, t_k)
    if p is None or not 300.0 <= p <= 1100.0:
        return []
    base = {
        "time": t,
        "arrival_time": arrival,
        "cycle_time": cycle,
        "station": report["sid"],
        "lat": lat,
        "lon": lon,
        "station_elev": elev,
        "pob": p,
        "t": None,
        "q": None,
        "u": None,
        "v": None,
    }
    tc = (
        report["T"]
        if report["T"] is not None and -90.0 <= report["T"] <= 60.0
        else None
    )
    q = None
    if tc is not None and report["Td"] is not None:
        q = specific_humidity(tc + 273.15, report["Td"] + 273.15, p * 100.0)
    rows = [
        dict(
            base,
            type=_MASS_TYPE,
            level_cat=0,
            elev=elev,
            t=None if tc is None else tc + 273.15,
            q=q,
        )
    ]
    # A variable direction (VRB) with a non-zero speed gives no wind components
    wdir = 0.0 if report["wspd"] == 0.0 else report["wdir"]
    uv = wind_components(wdir, report["wspd"])
    if uv is not None:
        rows.append(
            dict(
                base, type=_WIND_TYPE, level_cat=_WIND_CAT, elev=None, u=uv[0], v=uv[1]
            )
        )
    return rows


def rows_to_table(rows: list[dict[str, Any]]) -> pa.Table:
    """Wide Arrow table of :func:`report_rows` rows, with the
    ``observation_<variable>`` and ``quality_<variable>`` columns of the NCEP
    long-format conversion."""
    n = len(rows)

    def floats(name: str) -> tuple[np.ndarray, np.ndarray]:
        values = np.array(
            [np.nan if r[name] is None else r[name] for r in rows], dtype=np.float64
        )
        return values, ~np.isnan(values)

    def times(name: str) -> pa.Array:
        values = np.array([r[name] for r in rows], dtype="datetime64[ns]")
        return timestamps_ns(values.astype(np.int64))

    def uint16(values: np.ndarray, valid: np.ndarray | None = None) -> pa.Array:
        return masked(values.astype(np.uint16), valid, pa.uint16())

    quality = np.full(n, _QUALITY_NOT_CHECKED)
    pob, _ = floats("pob")
    elev, elev_valid = floats("elev")
    station_elev, _ = floats("station_elev")
    lat = np.array([r["lat"] for r in rows], dtype=np.float32)
    lon = np.array([r["lon"] for r in rows], dtype=np.float32)
    types = np.array([r["type"] for r in rows], dtype=np.uint16)
    columns: dict[str, pa.Array] = {
        "time": times("time"),
        "report_time": times("time"),
        "pres": pa.array((pob * 100.0).astype(np.float32), type=pa.float32()),
        "elev": masked(elev.astype(np.float32), elev_valid, pa.float32()),
        "type": uint16(types),
        "level_cat": uint16(np.array([r["level_cat"] for r in rows])),
        "class": constant_dictionary(_CLASS, n),
        "lat": pa.array(lat, type=pa.float32()),
        "lon": pa.array(lon, type=pa.float32()),
        "report_lat": pa.array(lat, type=pa.float32()),
        "report_lon": pa.array(lon, type=pa.float32()),
        "station": pa.array([r["station"] for r in rows], type=pa.string())
        .dictionary_encode()
        .cast(pa.dictionary(pa.int32(), pa.string())),
        "station_elev": pa.array(station_elev.astype(np.float32), type=pa.float32()),
        "pressure_quality": uint16(quality),
        "cycle_time": times("cycle_time"),
        "arrival_time": times("arrival_time"),
    }
    pres_valid = (types == _MASS_TYPE) & (pob >= _PRESSURE_MIN_HPA)
    observations = {
        "t": floats("t"),
        "q": floats("q"),
        "pres": (pob * 100.0, pres_valid),
        "u": floats("u"),
        "v": floats("v"),
    }
    for variable, (values, valid) in observations.items():
        columns[f"observation_{variable}"] = masked(
            values.astype(np.float32), valid, pa.float32()
        )
        columns[f"quality_{variable}"] = uint16(quality, valid)
    return pa.table(columns)


def _naive_utc(value: datetime) -> datetime:
    if value.tzinfo is not None:
        value = value.astimezone(timezone.utc).replace(tzinfo=None)
    return value


def _write_atomic(path: str, body: bytes) -> None:
    tmp = f"{path}.{uuid.uuid4().hex[:8]}.part"
    with open(tmp, "wb") as f:
        f.write(body)
    os.replace(tmp, path)
