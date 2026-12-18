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

import asyncio
import gzip
import json
import math
import pathlib
import shutil
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from earth2studio.data import NWSMetar
from earth2studio.data import nws as nws_module
from earth2studio.lexicon import NWSMetarLexicon

NOW = datetime.now(timezone.utc).replace(tzinfo=None)
# A full hour 3 h ago: its cycle file and the next one are complete
HOUR = NOW.replace(minute=0, second=0, microsecond=0) - timedelta(hours=3)
LIVE_TIME = NOW - timedelta(hours=2)

STATIONS = [
    {"icaoId": "KDEN", "lat": 39.85, "lon": -104.66, "elev": 1656},
    {"icaoId": "EGLL", "lat": 51.48, "lon": -0.45, "elev": 25},
    {"icaoId": "KMCX", "lat": 40.7, "lon": -86.77, "elev": 206},
    {"icaoId": "CYVR", "lat": 49.19, "lon": -123.18, "elev": 4},
    # Elevation in feet: rejected
    {"icaoId": "KC24", "lat": 37.7, "lon": -113.1, "elev": 8680},
    {"icaoId": None, "lat": 34.5, "lon": -72.6, "elev": 0},
]


def _stamp(t: datetime) -> str:
    return t.strftime("%Y/%m/%d %H:%M")


def _group(t: datetime) -> str:
    return t.strftime("%d%H%MZ")


def cycle_text(hour: datetime) -> str:
    """Sample cycle file of ``hour``: blocks of NWS time stamp and report."""
    t0 = hour - timedelta(minutes=5)
    t1 = hour + timedelta(minutes=53)
    reports = [
        (t0, f"KDEN {_group(t0)} 27010KT 10SM CLR 05/M05 A3000"),
        # Duplicate block
        (t0, f"KDEN {_group(t0)} 27010KT 10SM CLR 05/M05 A3000"),
        (t1, f"KDEN {_group(t1)} 00000KT 10SM CLR 04/M06 A3001 RMK T00441061"),
        (t1, f"EGLL {_group(t1)} 24010KT 9999 FEW030 08/04 Q1019 NOSIG"),
        # Correction of the EGLL report: replaces it
        (t1, f"EGLL {_group(t1)} CCA 24012KT 9999 FEW030 09/04 Q1019 NOSIG"),
        # Variable wind with a speed: no wind components
        (t1, f"CYVR {_group(t1)} VRB03KT 15SM 08/ Q1013"),
        # Station without metadata, NIL report, garbage
        (t1, f"ZZZZ {_group(t1)} 27010KT 9999 10/05 Q1010"),
        (t1, f"KMCX {_group(t1)} NIL"),
        (t1, "THIS IS NOT A REPORT"),
        # No pressure: dropped
        (t1, f"KMCX {_group(t1)} AUTO 00000KT 7SM CLR M02/M03"),
    ]
    return "\n".join(f"{_stamp(t)}\n{r}\n" for t, r in reports)


def stations_body() -> bytes:
    return gzip.compress(json.dumps(STATIONS).encode())


class _Result:
    def __init__(self, body: bytes, last_modified: datetime):
        self._body = body
        self.meta = {"last_modified": last_modified}

    async def bytes_async(self) -> bytes:
        return self._body


@pytest.fixture
def mock_feed(monkeypatch, tmp_path):
    """Serve sample cycle files and the station table instead of the network."""
    monkeypatch.setenv("EARTH2STUDIO_DATA_CACHE", str(tmp_path))
    calls = {"head": [], "get": []}
    last_modified = (HOUR + timedelta(hours=1, minutes=10)).replace(tzinfo=timezone.utc)

    def body(key: str) -> bytes:
        if key == nws_module.AWC_STATIONS_KEY:
            return stations_body()
        hh = int(key.rsplit("/", 1)[1][:2])
        for back in range(24):
            hour = HOUR + timedelta(hours=1) - timedelta(hours=back)
            if hour.hour == hh:
                return cycle_text(hour).encode()
        raise AssertionError(key)

    async def head_async(store, key):
        calls["head"].append(key)
        return {"path": key, "last_modified": last_modified}

    async def get_async(store, key):
        calls["get"].append(key)
        return _Result(body(key), last_modified)

    monkeypatch.setattr(nws_module.obstore, "head_async", head_async)
    monkeypatch.setattr(nws_module.obstore, "get_async", get_async)
    return calls


@pytest.mark.live(timeout=120)
@pytest.mark.parametrize(
    "time,variable",
    [
        (LIVE_TIME, "t"),
        ([LIVE_TIME, LIVE_TIME - timedelta(hours=1)], ["t", "q", "pres", "u", "v"]),
    ],
)
def test_nws_metar_fetch(time, variable):
    ds = NWSMetar(time_tolerance=timedelta(minutes=30), cache=False, layout="long")
    df = ds(time, variable)

    assert list(df.columns) == ds.SCHEMA.names
    assert not df.empty
    variable = [variable] if isinstance(variable, str) else variable
    assert set(df["variable"].unique()).issubset(set(variable))
    assert set(df["type"].unique()).issubset({187, 287})
    assert (df["lat"] >= -90).all() and (df["lat"] <= 90).all()
    assert (df["lon"] >= 0).all() and (df["lon"] < 360).all()
    assert (df["arrival_time"] >= df["time"] - timedelta(minutes=30)).all()


@pytest.mark.live(timeout=120)
@pytest.mark.parametrize("cache", [True, False])
def test_nws_metar_cache(cache):
    ds = NWSMetar(time_tolerance=timedelta(minutes=30), cache=cache)
    cache_path = pathlib.Path(ds.cache)
    df = ds(LIVE_TIME, ["t", "pres"])
    assert not df.empty
    assert cache_path.is_dir() == cache

    df2 = ds(LIVE_TIME, "t")
    assert not df2.empty

    try:
        shutil.rmtree(cache_path)
    except FileNotFoundError:
        pass


def test_nws_metar_call_mock(mock_feed):
    ds = NWSMetar(
        time_tolerance=timedelta(minutes=30), cache=True, verbose=False, layout="long"
    )
    variables = ["t", "q", "pres", "u", "v"]
    df = ds(HOUR, variables)

    assert list(df.columns) == ds.SCHEMA.names
    assert df.attrs["source"] == "earth2studio.data.NWSMetar"
    # The file of hour HH holds reports from about HH-1h to HH+1h
    hours = {f"{(HOUR + timedelta(hours=h)).hour:02d}Z" for h in (-1, 0, 1)}
    assert {k.rsplit("/", 1)[1][:3] for k in mock_feed["head"]} == hours
    assert sorted(set(df["station"].astype(str))) == ["CYVR", "EGLL", "KDEN"]

    t0 = HOUR - timedelta(minutes=5)
    kden = df[(df["station"] == "KDEN") & (df["time"] == t0)]
    obs = dict(zip(kden["variable"].astype(str), kden["observation"]))
    assert set(obs) == set(variables)
    assert obs["t"] == pytest.approx(278.15)
    # 30.00 inHg at 1656 m is about 832 hPa
    assert obs["pres"] == pytest.approx(83200.0, abs=100.0)
    assert 0 < obs["q"] < 0.01
    assert obs["u"] == pytest.approx(10 * 0.514444, rel=1e-5)
    assert abs(obs["v"]) < 1e-5

    mass = kden[kden["variable"] == "t"].iloc[0]
    assert (mass["type"], mass["level_cat"], mass["class"]) == (187, 0, "ADPSFC")
    assert mass["elev"] == 1656.0 and mass["station_elev"] == 1656.0
    assert mass["lat"] == pytest.approx(39.85)
    assert mass["lon"] == pytest.approx(255.34, abs=1e-3)
    assert (mass["quality"], mass["pressure_quality"]) == (2, 2)
    assert mass["report_time"] == mass["time"]
    assert pd.isna(mass["radius_curvature"])
    wind = kden[kden["variable"] == "u"].iloc[0]
    assert (wind["type"], wind["level_cat"]) == (287, 6)
    assert pd.isna(wind["elev"]) and wind["station_elev"] == 1656.0
    assert wind["pres"] == mass["pres"]

    # Synthetic six-hourly cycle (cycle - 3h, cycle + 3h]; the arrival time is
    # the Last-Modified time of the file the report was read from
    assert mass["cycle_time"] == (pd.Timestamp(t0) - pd.Timedelta(hours=3)).ceil("6h")
    assert mass["arrival_time"] == HOUR + timedelta(hours=1, minutes=10)

    # Remark group gives tenths of a degree (report of the previous hour's file)
    late = df[(df["station"] == "KDEN") & (df["time"] == HOUR - timedelta(minutes=7))]
    assert late[late["variable"] == "t"]["observation"].iloc[0] == pytest.approx(
        277.55, abs=1e-3
    )
    # Calm wind: zero components
    assert (late[late["variable"].isin(["u", "v"])]["observation"] == 0).all()

    # Correction replaces the original report
    egll = df[(df["station"] == "EGLL") & (df["variable"] == "t")]
    assert egll["observation"].tolist() == [pytest.approx(282.15)]

    # Variable wind with a speed: no wind rows; no dew point: no q row
    cyvr = df[df["station"] == "CYVR"]
    assert set(cyvr["variable"].astype(str)) == {"t", "pres"}

    # Times outside the tolerance window are excluded
    assert (df["time"] >= HOUR - timedelta(minutes=30)).all()
    assert (df["time"] <= HOUR + timedelta(minutes=30)).all()
    assert df[df["time"] == HOUR + timedelta(minutes=53)].empty

    # Second call reuses the cached files: head requests only
    n_get = len(mock_feed["get"])
    df2 = asyncio.run(ds.fetch(HOUR, "t", fields=["time", "station", "observation"]))
    assert list(df2.columns) == ["time", "station", "observation"]
    assert len(mock_feed["get"]) == n_get
    assert len(df2) == len(df[df["variable"] == "t"])


def test_nws_metar_wide_layout(mock_feed):
    ds = NWSMetar(time_tolerance=timedelta(minutes=30), verbose=False)
    df = ds(HOUR, ["u", "v", "q", "t", "pres"])
    assert list(df.columns) == ds._wide_schema(["u", "v", "q", "t", "pres"]).names
    assert "observation" not in df.columns
    assert set(df["type"]) == {187, 287}
    t0 = HOUR - timedelta(minutes=5)
    kden = df[(df["station"] == "KDEN") & (df["time"] == t0)].set_index("type")
    mass, wind = kden.loc[187], kden.loc[287]
    assert mass["observation_t"] == pytest.approx(278.15)
    assert mass["observation_pres"] == pytest.approx(83200.0, abs=100.0)
    assert pd.isna(mass["observation_u"]) and pd.isna(wind["observation_t"])
    assert wind["observation_u"] == pytest.approx(10 * 0.514444, rel=1e-5)
    assert pd.isna(wind["observation_pres"]) and wind["pres"] == mass["pres"]
    assert (mass["quality_t"], mass["quality_pres"], mass["pressure_quality"]) == (
        2,
        2,
        2,
    )
    assert pd.isna(mass["quality_u"]) and wind["quality_u"] == 2
    assert mass["elev"] == 1656.0 and pd.isna(wind["elev"])
    assert (mass["level_cat"], wind["level_cat"]) == (0, 6)

    # Only rows holding a requested variable; fields project the wide schema
    winds = ds(HOUR, ["u", "v"], fields=["time", "type", "observation_u"])
    assert list(winds.columns) == ["time", "type", "observation_u"]
    assert set(winds["type"]) == {287}
    with pytest.raises(KeyError):
        ds(HOUR, "t", fields=["observation_u"])
    with pytest.raises(ValueError):
        ds(HOUR, ["t", "t"])


def test_nws_metar_wide_window(mock_feed):
    ds = NWSMetar(time_tolerance=timedelta(hours=1), verbose=False, layout="long")
    df = ds([HOUR, HOUR + timedelta(minutes=30)], ["u", "t"])
    assert list(df["variable"].astype(str).unique()) == ["u", "t"]
    t1 = HOUR + timedelta(minutes=53)
    assert not df[df["time"] == t1].empty
    assert not df.duplicated(["station", "time", "variable"]).any()


@pytest.mark.parametrize("cache", [False, True])
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("fail", [False, True])
def test_nws_metar_cleanup(mock_feed, monkeypatch, cache, use_async, fail):
    ds = NWSMetar(cache=cache, verbose=False)
    cache_path = pathlib.Path(ds.cache)
    assert not cache_path.exists()

    if fail:

        async def failing(*args, **kwargs):
            cache_path.mkdir(parents=True, exist_ok=True)
            (cache_path / "partial").write_bytes(b"data")
            raise ValueError("download failed")

        monkeypatch.setattr(nws_module.obstore, "get_async", failing)

    def fetch():
        if use_async:
            return asyncio.run(ds.fetch(HOUR, "t"))
        return ds(HOUR, "t")

    if fail:
        with pytest.raises(ValueError, match="download failed"):
            fetch()
    else:
        assert not fetch().empty
    assert cache_path.exists() == cache


def test_nws_metar_cache_refresh(mock_feed, monkeypatch):
    ds = NWSMetar(verbose=False, layout="long")
    ds(HOUR, "t")
    cache_path = pathlib.Path(ds.cache)
    hh = f"{HOUR.hour:02d}Z"
    assert len(list(cache_path.glob(f"{hh}_*.TXT"))) == 1

    # A changed file is downloaded again and replaces the older snapshot
    newer = (HOUR + timedelta(hours=2)).replace(tzinfo=timezone.utc)
    original = nws_module.obstore.get_async

    async def head_async(store, key):
        return {"path": key, "last_modified": newer}

    async def get_async(store, key):
        result = await original(store, key)
        result.meta["last_modified"] = newer
        return result

    monkeypatch.setattr(nws_module.obstore, "head_async", head_async)
    monkeypatch.setattr(nws_module.obstore, "get_async", get_async)
    df = ds(HOUR, "t")
    snapshots = list(cache_path.glob(f"{hh}_*.TXT"))
    assert [p.name for p in snapshots] == [f"{hh}_{newer:%Y%m%dT%H%M%S}.TXT"]
    assert (df["arrival_time"] == newer.replace(tzinfo=None)).all()


def test_nws_metar_parse_report():
    report = nws_module.parse_report(
        "KMCX 010955Z AUTO 00000KT 7SM CLR M02/M03 A3023 RMK AO2 SLP245 T10181030"
    )
    assert (report["sid"], report["day"], report["hour"], report["minute"]) == (
        "KMCX",
        1,
        9,
        55,
    )
    assert report["auto"] and report["cor"] == 0
    assert report["wspd"] == 0.0 and report["wdir"] == 0.0
    assert report["T"] == pytest.approx(-1.8) and report["Td"] == pytest.approx(-3.0)
    assert report["alt"] == pytest.approx(30.23 * 33.8639)
    assert report["slp"] == pytest.approx(1024.5)

    corrected = nws_module.parse_report("CYVR 010900Z CCB VRB03KT 15SM 08/ Q1013")
    assert corrected["cor"] == 2 and corrected["vrb"] and corrected["wdir"] is None
    assert corrected["T"] == 8.0 and corrected["Td"] is None
    assert corrected["alt"] == 1013.0
    assert nws_module.parse_report("KABC 010900Z NIL") is None
    assert nws_module.parse_report("KABC 320900Z 27010KT 10/05 A3000") is None

    trend = nws_module.parse_report(
        "EGLL 010950Z 24010KT 9999 FEW030 08/04 Q1019 NOSIG RMK SLP245 T00810042"
    )
    assert trend["alt"] == 1019.0
    assert trend["T"] == pytest.approx(8.1) and trend["Td"] == pytest.approx(4.2)

    end_sign = nws_module.parse_report("EDDF 010950Z 24010KT CAVOK 08/04 Q1019=")
    assert end_sign["alt"] == 1019.0
    mps = nws_module.parse_report("UUEE 010950Z 24005MPS CAVOK M00/M00 Q1019")
    assert mps["wspd"] == 5.0
    assert math.copysign(1.0, mps["T"]) == 1.0

    # Altimeter out of range is dropped; the SLP remark gives the pressure
    slp = nws_module.parse_report("KABC 010955Z 00000KT 10/05 A2000 RMK SLP950")
    assert slp["alt"] is None and slp["slp"] == pytest.approx(995.0)
    rows = nws_module.report_rows(
        slp, datetime(2026, 1, 1), datetime(2026, 1, 1), (0, 0, 0)
    )
    assert rows[0]["pob"] == pytest.approx(995.0)


def test_nws_metar_helpers(tmp_path):
    path = tmp_path / "stations.cache.json.gz"
    path.write_bytes(stations_body())
    stations = nws_module.load_station_table(str(path))
    assert set(stations) == {"KDEN", "EGLL", "KMCX", "CYVR"}
    assert stations["EGLL"] == (51.48, pytest.approx(359.55), 25.0)

    assert nws_module.station_pressure_from_altimeter(1013.25, 0.0) == pytest.approx(
        1013.25
    )
    assert nws_module.station_pressure_from_mslp(1000.0, 900.0, None) is None
    assert nws_module.specific_humidity(280.0, 285.0, 1e5) is None
    assert nws_module.wind_components(None, 5.0) is None
    assert nws_module.resolve_time(31, 23, 50, datetime(2026, 1, 1, 0, 5)) == (
        datetime(2025, 12, 31, 23, 50)
    )
    assert nws_module.resolve_time(1, 0, 5, datetime(2025, 12, 31, 23, 50)) == (
        datetime(2026, 1, 1, 0, 5)
    )

    pairs = nws_module.read_cycle_file(cycle_text(HOUR) + "\nbad stamp\nKDEN\n")
    assert len(pairs) == 9
    # Six-hourly cycles (cycle - 3h, cycle + 3h]
    for t, cycle in (
        (datetime(2026, 1, 1, 3), datetime(2026, 1, 1, 0)),
        (datetime(2026, 1, 1, 3, 1), datetime(2026, 1, 1, 6)),
        (datetime(2026, 1, 1, 21, 30), datetime(2026, 1, 2, 0)),
        (datetime(2026, 1, 1, 0), datetime(2026, 1, 1, 0)),
    ):
        assert nws_module.synthetic_cycle(t) == cycle
    # NCEP Tetens: dew point 280 K at 1000 hPa is about 6.19 g/kg
    assert nws_module.specific_humidity(285.0, 280.0, 1e5) == pytest.approx(
        6.19e-3, rel=5e-3
    )


def test_nws_metar_schema_fields():
    schema = NWSMetar.resolve_fields(None)
    assert schema.names[-1] == "arrival_time"
    assert schema.names[:-1] == nws_module.NCEP_CONVENTIONAL_PUBLIC_SCHEMA.names
    assert NWSMetar.resolve_fields("observation").names == ["observation"]
    subset = pa.schema([NWSMetar.SCHEMA.field("time")])
    assert NWSMetar.resolve_fields(subset) == subset
    with pytest.raises(KeyError):
        NWSMetar.resolve_fields("nonexistent_field")
    with pytest.raises(TypeError):
        NWSMetar.resolve_fields(pa.schema([pa.field("time", pa.string())]))


@pytest.mark.timeout(15)
def test_nws_metar_exceptions():
    ds = NWSMetar(verbose=False)
    with pytest.raises(KeyError):
        ds(HOUR, "nonexistent_var")
    with pytest.raises(ValueError):
        ds(NOW + timedelta(hours=3), "t")
    with pytest.raises(ValueError):
        ds(NOW - timedelta(hours=30), "t")


def test_nws_metar_available():
    assert NWSMetar.available(HOUR)
    assert NWSMetar.available(np.datetime64(HOUR))
    assert not NWSMetar.available(NOW + timedelta(hours=3))
    assert not NWSMetar.available(datetime(2020, 1, 1))
    assert not NWSMetar.available(np.datetime64("2020-01-01"))


def test_nws_metar_lexicon():
    assert set(NWSMetarLexicon.VOCAB) == {"t", "q", "pres", "u", "v"}
    key, modifier = NWSMetarLexicon["u"]
    assert key == "wind::u"
    frame = pd.DataFrame({"observation": [1.0]})
    assert modifier(frame) is frame
