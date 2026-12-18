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

"""METAR/SPECI reports from NOAA's incoming GTS feed, as NCEP PrepBUFR METAR rows.

Builds on :class:`earth2studio.data.NOAAGTSObsConv`: the same receipt index, bulletin
transport, time windows and layouts, for the plain-text (TAC) SA/SP bulletins that the
BUFR decoder of that source skips.
"""

from __future__ import annotations

import gzip
import json
import math
import os
import re
import time as _time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import numpy as np
import obstore
import pandas as pd
import pyarrow as pa
from loguru import logger

from earth2studio.data.noaa_gts import NOAAGTSObsConv, _utc
from earth2studio.data.utils import (
    async_retry,
    obstore_store_from_url,
    prep_data_inputs,
)
from earth2studio.lexicon.noaa_gts import NOAAGTSMetarLexicon
from earth2studio.utils.type import TimeTolerance

AWC_STORE_URL = "https://aviationweather.gov"
AWC_STATIONS_KEY = "data/cache/stations.cache.json.gz"
# Refresh the cached station table after this age
_STATION_TABLE_MAX_AGE = timedelta(days=7)

# PrepBUFR conventions of METAR reports in their original event, as
# NNJAObsConv(original_event=True) returns them
_MASS_TYPE = 187
_WIND_TYPE = 287
_WIND_CAT = 6
_CLASS = "ADPSFC"
# PrepBUFR quality mark 2: neutral or not checked
_QUALITY_NOT_CHECKED = 2
# The ``pres`` variable holds station pressures at or above this pressure only
_PRESSURE_MIN_PA = 50000.0
# Synthetic six-hourly assimilation cycle of a report, (cycle - 3 h, cycle + 3 h]
_CYCLE = timedelta(hours=6)

_KT = 0.514444  # m/s per knot
_INHG = 33.8639  # hPa per inch of mercury
# Altimeter setting equation of the ICAO standard atmosphere:
# QNH = (p**N + K * elevation)**(1/N), hPa and m.
_ALT_N = 0.190284
_ALT_K = 1013.25**_ALT_N * 0.0065 / 288.15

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
_BULLETIN_HEADING = re.compile(
    r"^(S[AP])[A-Z]{2}\d{2}\s+[A-Z]{4}\s+(\d{2})(\d{2})(\d{2})(?:\s+([A-Z]{3}))?\s*$"
)


class NOAAGTSMetar(NOAAGTSObsConv):
    """METAR/SPECI surface reports from NOAA's international incoming GTS index.

    Reads the plain-text (TAC) SA (METAR) and SP (SPECI) bulletins of the receipt
    index that :class:`NOAAGTSObsConv` serves for BUFR, with the same transport,
    receipt window, report-time window and layouts, and returns the reports as the
    NCEP PrepBUFR gives METAR reports in their original event
    (``NNJAObsConv(original_event=True)``, the frames :class:`HealDAv2` takes):

    - type 187 (mass) rows: dry-bulb temperature ``t`` (not the virtual temperature
      of later PrepBUFR events), specific humidity ``q`` and station pressure
      ``pres``; ``level_cat`` 0 and ``elev`` the station elevation
    - type 287 (wind) rows: ``u`` and ``v``; ``level_cat`` 6 and null ``elev``
      (consumers place surface winds 10 m above ``station_elev``)
    - ``class`` ADPSFC; every row carries the station pressure in the ``pres``
      column, the ``pres`` variable only on mass rows at or above 500 hPa
    - quality marks 2 ("not checked") on every observation and on the pressure, as
      in the original event, so HealDA's quality screen (marks up to 2) keeps them;
      no quality control is applied
    - ``cycle_time`` is synthetic: the six-hourly cycle whose window
      ``(cycle - 3h, cycle + 3h]`` holds the report time

    Station pressure is computed from the altimeter setting and the station
    elevation (or from the sea-level pressure remark without an altimeter group),
    specific humidity from the dew point at that pressure with NCEP's Tetens
    constants, and temperature from the ``Tsnnnsnnn`` remark (tenths of a degree)
    where present. METAR text gives no station position: latitude, longitude and
    elevation come from the NOAA Aviation Weather Center station table
    (``https://aviationweather.gov/data/cache/stations.cache.json.gz``), downloaded
    on first use and refreshed weekly; reports of stations not in it are dropped.
    Within a bulletin a corrected report (``COR``, ``CCx``) replaces the original.

    Parameters
    ----------
    time_tolerance : TimeTolerance, optional
        Report-time window, default +/-10 minutes.
    receipt_tolerance : TimeTolerance, optional
        Receipt search extension, default (-3 hours, +24 hours).
    as_of : datetime, optional
        Receipt cutoff in UTC. Defaults to the start of each fetch.
    layout : {"long", "wide"}, optional
        GDAS-compatible layout, default "wide".
    cache : bool, optional
        Retain downloaded bulletins and the station table in the Earth2Studio
        cache, default True.
    errors : {"warn", "raise"}, optional
        Invalid bulletin handling, default "warn". Index failures always raise.
    max_pages : int, optional
        Page limit per index query, default 10000. Exceeding it raises.
    verbose : bool, optional
        Log returned row counts, default True.
    async_workers : int, optional
        Maximum concurrent downloads, default 16.
    async_timeout : float, optional
        Fetch cancellation deadline in seconds, default 600.
    retries : int, optional
        Retries for index and payload requests, default 3.
    index_timeout : float, optional
        Per-request index timeout in seconds, default 180.

    Note
    ----
    - https://wis2node.globaldata.nws.noaa.gov/collections/gtsdata
    - https://aviationweather.gov/data/api/
    - https://www.weather.gov/media/wrh/mesowest/metar_decode_key.pdf
    - https://www.emc.ncep.noaa.gov/mmb/data_processing/prepbufr.doc/table_2.htm

    Warning
    -------
    A six-hour window is several thousand small bulletins. This is a rolling
    incoming feed, not a complete or quality-controlled GDAS replacement.

    Badges
    ------
    region:global dataclass:observation product:wind product:temp product:atmos product:insitu provider:noaa
    """

    SOURCE_ID = "earth2studio.data.NOAAGTSMetar"
    LEXICON = NOAAGTSMetarLexicon  # type: ignore[assignment]
    lexicon = NOAAGTSMetarLexicon  # type: ignore[assignment]

    def __init__(
        self,
        time_tolerance: TimeTolerance = np.timedelta64(10, "m"),
        receipt_tolerance: TimeTolerance = (
            np.timedelta64(-3, "h"),
            np.timedelta64(24, "h"),
        ),
        as_of: datetime | None = None,
        layout: Literal["long", "wide"] = "wide",
        cache: bool = True,
        errors: Literal["warn", "raise"] = "warn",
        max_pages: int = 10000,
        verbose: bool = True,
        async_workers: int | None = None,
        async_timeout: float = 600,
        retries: int = 3,
        index_timeout: float = 180,
    ) -> None:
        # Text decoding is light; it runs on the fetch's worker thread
        super().__init__(
            time_tolerance=time_tolerance,
            receipt_tolerance=receipt_tolerance,
            as_of=as_of,
            layout=layout,
            cache=cache,
            errors=errors,
            max_pages=max_pages,
            verbose=verbose,
            async_workers=async_workers,
            decode_workers=1,
            async_timeout=async_timeout,
            retries=retries,
            index_timeout=index_timeout,
        )
        self._stations: dict[str, tuple[float, float, float]] | None = None
        # Per fetch: highest correction of each station report and its rows
        self._corrections: dict[tuple[str, datetime], tuple[int, set[tuple]]] = {}
        self._reference: datetime | None = None

    @classmethod
    def _index_filters(cls) -> list[dict[str, str]]:
        """METAR (SA) and SPECI (SP) bulletins."""
        return [{"t1t2": "SA"}, {"t1t2": "SP"}]

    async def _fetch(self, time: Any, variable: Any, fields: Any) -> pd.DataFrame:
        await async_retry(
            self._fetch_station_table,
            retries=self.retries,
            exceptions=(OSError, TimeoutError, ConnectionError),
        )
        self._stations = load_station_table(self._station_table_path)
        self._corrections = {}
        # Day-of-month groups are resolved against the latest requested time
        times, _ = prep_data_inputs(time, variable)
        self._reference = max(_utc(t) for t in times).to_pydatetime()
        return await super()._fetch(time, variable, fields)

    def _assemble(
        self,
        pieces: list[Any],
        variables: list[str],
        schema: pa.Schema,
        output: pa.Schema,
    ) -> pd.DataFrame:
        """Keep, of a report sent in several bulletins, its latest correction.

        A corrected report (``COR``/``CCx`` in the report or the bulletin heading)
        is sent again in another bulletin; the rows of an older version of a report
        are dropped when the latest version is among the selected rows.
        """
        corrected = {k: v for k, v in self._corrections.items() if v[0] > 0}
        if corrected and pieces:
            table = pa.concat_tables([piece for _, piece in pieces])
            rows = table.to_pylist()
            keys = [(r["station"], r["report_time"]) for r in rows]
            fingerprints = [_fingerprint(r) for r in rows]
            present: dict[tuple[str, datetime], bool] = {}
            for key, fingerprint in zip(keys, fingerprints):
                if key in corrected and fingerprint in corrected[key][1]:
                    present[key] = True
            keep = [
                key not in corrected
                or not present.get(key)
                or fingerprint in corrected[key][1]
                for key, fingerprint in zip(keys, fingerprints)
            ]
            pieces = [(None, table.filter(pa.array(keep)))]
        return super()._assemble(pieces, variables, schema, output)

    def _record_correction(
        self, sid: str, t: datetime, cor: int, rows: list[dict[str, Any]]
    ) -> None:
        """Track the highest correction of a station report across bulletins."""
        key = (sid, pd.Timestamp(t).to_pydatetime())
        fingerprints = {_fingerprint(row) for row in rows}
        best = self._corrections.get(key)
        if best is None or cor > best[0]:
            self._corrections[key] = (cor, fingerprints)
        elif cor == best[0]:
            best[1].update(fingerprints)

    @property
    def _station_table_path(self) -> str:
        return os.path.join(self.cache, "stations", "stations.cache.json.gz")

    async def _fetch_station_table(self) -> None:
        """Download the AWC station table unless a fresh copy is cached."""
        path = Path(self._station_table_path)
        if path.is_file():
            age = _time.time() - path.stat().st_mtime
            if age < _STATION_TABLE_MAX_AGE.total_seconds():
                return
        path.parent.mkdir(parents=True, exist_ok=True)
        store = obstore_store_from_url(AWC_STORE_URL, max_pool_connections=1)
        result = await obstore.get_async(store, AWC_STATIONS_KEY)
        body = bytes(await result.bytes_async())
        partial = path.with_suffix(f".{os.getpid()}.part")
        partial.write_bytes(body)
        os.replace(partial, path)

    def _decode(self, path: str | Path) -> list[dict[str, Any]]:
        """Rows of the reports of one SA/SP bulletin."""
        if self._stations is None:
            self._stations = load_station_table(self._station_table_path)
        text = Path(path).read_bytes().decode("ascii", errors="replace")
        if self.as_of is not None:
            reference = _utc(self.as_of).to_pydatetime()
        else:
            reference = (
                self._reference or _utc(pd.Timestamp.now(tz="UTC")).to_pydatetime()
            )
        rows: list[dict[str, Any]] = []
        missing = 0
        for report, t in parse_bulletin(text, reference):
            station = self._stations.get(report["sid"])
            if station is None:
                missing += 1
                continue
            station_rows = report_rows(report, t, station)
            if station_rows:
                self._record_correction(report["sid"], t, report["cor"], station_rows)
            rows.extend(station_rows)
        if missing:
            logger.debug(
                f"[{self.SOURCE_ID}] {path}: {missing} reports of stations without "
                "metadata dropped"
            )
        return rows


# ----------------------------------------------------------------------
# Station table and report parsing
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
def synthetic_cycle(t: datetime) -> datetime:
    """The six-hourly cycle whose window ``(cycle - 3h, cycle + 3h]`` holds ``t``."""
    shifted = t - _CYCLE / 2
    day = shifted.replace(hour=0, minute=0, second=0, microsecond=0)
    steps = -((day - shifted) // _CYCLE)
    return day + steps * _CYCLE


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
    """Specific humidity (kg/kg) from the dew point, with NCEP's Tetens
    saturation vapor pressure over liquid water; None if the dew point is more
    than 0.5 K above the temperature."""
    if td_k > t_k + 0.5:
        return None
    td_k = min(td_k, t_k)
    e = 610.78 * math.exp(17.269 * (td_k - 273.16) / (td_k - 35.86))
    if e >= p_pa:
        return None
    return 0.622 * e / (p_pa - 0.378 * e)


def wind_components(
    wdir: float | None, wspd: float | None
) -> tuple[float, float] | None:
    """(u, v) in m/s from the direction the wind blows from and its speed."""
    if wdir is None or wspd is None or not 0 <= wdir <= 360 or not 0 <= wspd <= 150:
        return None
    r = math.radians(wdir)
    return -wspd * math.sin(r) + 0.0, -wspd * math.cos(r) + 0.0


def parse_bulletin(
    text: str, reference: datetime
) -> list[tuple[dict[str, Any], datetime]]:
    """Reports of a METAR/SPECI GTS bulletin and their observation times.

    The bulletin is the abbreviated heading (``TTAAii CCCC YYGGgg [BBB]``), an
    optional ``METAR``/``SPECI`` line and reports ending with ``=``, which may be
    continued over several lines. A ``CCx`` heading marks a corrected bulletin. Of a
    report given twice for one station and time, the latest correction is kept.

    Parameters
    ----------
    text : str
        Bulletin text
    reference : datetime
        Time the day/hour/minute groups are resolved against (naive UTC); the
        heading time is taken in the month that puts it closest to it

    Returns
    -------
    list[tuple[dict[str, Any], datetime]]
        Parsed reports (:func:`parse_report`) and their times
    """
    lines = [line.strip() for line in text.replace("\r", "\n").split("\n")]
    lines = [line for line in lines if line]
    matches = ((i, _BULLETIN_HEADING.match(line)) for i, line in enumerate(lines[:4]))
    start, heading = next(((i, m) for i, m in matches if m is not None), (0, None))
    if heading is None:
        return []
    issued = resolve_time(int(heading[2]), int(heading[3]), int(heading[4]), reference)
    if issued is None:
        return []
    bulletin_cor = 1 if heading[5] and heading[5].startswith("CC") else 0
    body = " ".join(lines[start + 1 :])
    best: dict[tuple[str, datetime], tuple[int, dict[str, Any]]] = {}
    for chunk in body.split("="):
        tokens = chunk.split()
        if (
            tokens
            and tokens[0] in ("METAR", "SPECI")
            and len(tokens) > 1
            and (tokens[1] in ("METAR", "SPECI"))
        ):
            tokens = tokens[1:]
        if not tokens:
            continue
        report = parse_report(" ".join(tokens))
        if report is None:
            continue
        t = resolve_time(report["day"], report["hour"], report["minute"], issued)
        if t is None or t > issued + timedelta(hours=1):
            continue
        report["cor"] = max(report["cor"], bulletin_cor)
        key = (report["sid"], t)
        if key not in best or report["cor"] >= best[key][0]:
            best[key] = (report["cor"], report)
    return [(report, t) for (_, t), (_, report) in best.items()]


def _fingerprint(row: dict[str, Any]) -> tuple:
    """Report type and observed values of a row, at the output precision."""
    return (row["type"],) + tuple(
        (
            None
            if row.get(f"observation_{v}") is None
            else float(np.float32(row[f"observation_{v}"]))
        )
        for v in ("t", "q", "pres", "u", "v")
    )


def report_rows(
    report: dict[str, Any],
    t: datetime,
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
    station : tuple[float, float, float]
        Latitude, longitude in [0, 360) and elevation (m) of the station

    Returns
    -------
    list[dict[str, Any]]
        Rows in the wide NCEP conventional layout (SI units); empty if the report
        has no usable pressure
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
    pres = p * 100.0
    stamp = pd.Timestamp(t)
    common: dict[str, Any] = {
        "time": stamp,
        "report_time": stamp,
        "cycle_time": pd.Timestamp(synthetic_cycle(t)),
        "pres": pres,
        "level_cat": 0,
        "class": _CLASS,
        "lat": lat,
        "lon": lon,
        "report_lat": lat,
        "report_lon": lon,
        "station": report["sid"],
        "station_elev": elev,
        "pressure_quality": _QUALITY_NOT_CHECKED,
        "radius_curvature": None,
        "geoid_undulation": None,
    }
    mass: dict[str, Any] = dict(common, type=_MASS_TYPE, elev=elev)
    tc = (
        report["T"]
        if report["T"] is not None and -90.0 <= report["T"] <= 60.0
        else None
    )
    values: dict[str, float | None] = {"t": None, "q": None, "pres": None}
    if tc is not None:
        values["t"] = tc + 273.15
        if report["Td"] is not None:
            values["q"] = specific_humidity(tc + 273.15, report["Td"] + 273.15, pres)
    if pres >= _PRESSURE_MIN_PA:
        values["pres"] = pres
    for name, value in values.items():
        if value is not None:
            mass[f"observation_{name}"] = value
            mass[f"quality_{name}"] = _QUALITY_NOT_CHECKED
    rows = [mass]
    # A variable direction (VRB) with a non-zero speed gives no wind components
    wdir = 0.0 if report["wspd"] == 0.0 else report["wdir"]
    uv = wind_components(wdir, report["wspd"])
    if uv is not None:
        wind = dict(common, type=_WIND_TYPE, level_cat=_WIND_CAT, elev=None)
        for name, value in zip(("u", "v"), uv):
            wind[f"observation_{name}"] = value
            wind[f"quality_{name}"] = _QUALITY_NOT_CHECKED
        rows.append(wind)
    return rows
