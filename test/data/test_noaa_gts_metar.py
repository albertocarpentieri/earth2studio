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

import gzip
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock

import numpy as np
import pandas as pd
import pytest

import earth2studio.data.noaa_gts as gts_module
import earth2studio.data.noaa_gts_metar as module
from earth2studio.data import NOAAGTSMetar, fetch_dataframe
from earth2studio.data.utils_ncep import _conv_stream_schema
from earth2studio.lexicon import NOAAGTSMetarLexicon

TIME = datetime(2026, 11, 25, 12)
LIVE_TIME = datetime.now(timezone.utc) - timedelta(hours=1)
VARIABLES = ["t", "q", "u", "v", "pres"]

STATIONS = [
    {"icaoId": "KDEN", "lat": 39.85, "lon": -104.66, "elev": 1656},
    {"icaoId": "EGLL", "lat": 51.48, "lon": -0.45, "elev": 25},
    {"icaoId": "KMCX", "lat": 40.7, "lon": -86.77, "elev": 206},
    {"icaoId": "CYVR", "lat": 49.19, "lon": -123.18, "elev": 4},
    # Elevation in feet: rejected
    {"icaoId": "KC24", "lat": 37.7, "lon": -113.1, "elev": 8680},
    {"icaoId": None, "lat": 34.5, "lon": -72.6, "elev": 0},
]

# SAUS bulletin of 25 Nov 2026 11:55 UTC, CRLF and continuation lines as received
BULLETIN = (
    "SAUS70 KWBC 251155\r\r\n"
    "METAR\r\r\n"
    "KDEN 251153Z 27010KT 10SM CLR 05/M05 A3000 RMK AO2\r\r\n"
    "     SLP120 T00501050=\r\r\n"
    "CYVR 251200Z VRB03KT 15SM 08/ Q1013=\r\r\n"
    "ZZZZ 251200Z 27010KT 9999 10/05 Q1010=\r\r\n"
    "KMCX 251155Z NIL=\r\r\n"
    "KMCX 251155Z AUTO 00000KT 7SM CLR M02/M03=\r\r\n"
)
# Corrected bulletin: the EGLL report replaces the original one
ORIGINAL = (
    "SAUK01 EGRR 251150\r\r\nMETAR\r\r\nEGLL 251150Z 24010KT 9999 08/04 Q1019=\r\r\n"
)
CORRECTED = (
    "SAUK01 EGRR 251150 CCA\r\r\nMETAR\r\r\n"
    "EGLL 251150Z 24012KT 9999 FEW030 09/04 Q1019 NOSIG=\r\r\n"
)


def stations_body() -> bytes:
    return gzip.compress(json.dumps(STATIONS).encode())


@pytest.fixture
def bulletins(tmp_path, monkeypatch):
    """Index records and payloads of the SA bulletins; fresh cached station table."""
    monkeypatch.setenv("EARTH2STUDIO_DATA_CACHE", str(tmp_path / "cache"))
    payloads = {}
    for name, text in (("a", BULLETIN), ("b", ORIGINAL), ("c", CORRECTED)):
        path = tmp_path / name
        path.write_bytes(text.encode())
        payloads[f"wis2-data/incoming/{name}"] = str(path)

    async def fetch(store, key, cache, **kwargs):
        return payloads[key]

    monkeypatch.setattr(gts_module, "obstore_fetch_to_cache", fetch)

    def install(source):
        table = Path(source._station_table_path)
        table.parent.mkdir(parents=True, exist_ok=True)
        table.write_bytes(stations_body())
        source._records = AsyncMock(
            return_value=[
                {"s3_obj": key, "time": "20261125115800Z"} for key in payloads
            ]
        )
        return source

    return install


@pytest.mark.live(timeout=1800)
@pytest.mark.parametrize("variable", ["t", VARIABLES])
def test_noaa_gts_metar_fetch(variable):
    source = NOAAGTSMetar(
        time_tolerance=np.timedelta64(5, "m"), cache=False, verbose=False
    )
    frame = source(LIVE_TIME, variable)
    assert isinstance(frame, pd.DataFrame)
    assert len(frame) > 500
    assert set(frame["type"].unique()) <= {187, 287}
    assert frame["quality_t"].dropna().eq(2).all()
    assert frame["pres"].notna().all()


@pytest.mark.timeout(30)
@pytest.mark.parametrize("layout", ["wide", "long"])
def test_noaa_gts_metar_call_mock(bulletins, layout):
    source = bulletins(
        NOAAGTSMetar(layout=layout, as_of=TIME, verbose=False, errors="raise")
    )
    frame = source(TIME, VARIABLES)
    schema = (
        source.SCHEMA if layout == "long" else _conv_stream_schema(VARIABLES, "test")
    )
    assert list(frame) == schema.names
    assert frame.dtypes.tolist() == [pd.ArrowDtype(f.type) for f in schema]
    assert frame.attrs == {"source": source.SOURCE_ID}
    if layout == "long":
        # KDEN: t q pres u v; EGLL: t q pres u v; CYVR: t pres (VRB with speed)
        assert len(frame) == 12
        assert frame["quality"].eq(2).all()
        return
    # Stations without metadata, NIL reports and reports without pressure dropped
    assert sorted(frame["station"].unique()) == ["CYVR", "EGLL", "KDEN"]
    assert frame.groupby("type").size().to_dict() == {187: 3, 287: 2}
    assert frame["pres"].notna().all() and frame["pressure_quality"].eq(2).all()
    assert frame["cycle_time"].eq(pd.Timestamp(TIME)).all()
    mass = frame[frame["type"] == 187].set_index("station")
    wind = frame[frame["type"] == 287].set_index("station")
    # Dry-bulb temperature from the T group; elevation of the station
    assert mass.loc["KDEN", "observation_t"] == pytest.approx(278.15)
    assert mass.loc["KDEN", "elev"] == 1656
    assert mass.loc["KDEN", "pres"] == pytest.approx(
        module.station_pressure_from_altimeter(30.0 * 33.8639, 1656) * 100
    )
    assert mass.loc["KDEN", "quality_t"] == 2 and mass.loc["KDEN", "level_cat"] == 0
    # The corrected EGLL bulletin replaces the original
    assert mass.loc["EGLL", "observation_t"] == pytest.approx(282.15)
    assert wind.loc["EGLL", "observation_u"] == pytest.approx(
        12 * 0.514444 * math.sin(math.radians(60)), rel=1e-4
    )
    assert pd.isna(wind.loc["EGLL", "elev"]) and wind.loc["EGLL", "level_cat"] == 6
    assert wind.loc["KDEN", "quality_u"] == 2
    assert "CYVR" not in wind.index
    assert pd.isna(mass.loc["CYVR", "observation_q"])
    # Outside the time window
    late = bulletins(
        NOAAGTSMetar(time_tolerance=np.timedelta64(2, "m"), as_of=TIME, verbose=False)
    )
    assert sorted(late(TIME, "t")["station"]) == ["CYVR"]


@pytest.mark.timeout(30)
def test_noaa_gts_metar_healda_adapter_and_loader(bulletins):
    adapter = pytest.importorskip("healda.observations.adapters.e2s_nnja")
    conv = pytest.importorskip("healda.observations.loaders.nnja_conventional")
    import asyncio

    frame = fetch_dataframe(
        bulletins(NOAAGTSMetar(as_of=TIME, verbose=False)),
        np.array([TIME], dtype="datetime64[ns]"),
        np.array(VARIABLES),
    )
    tables = adapter.analysis_tables(prepbufr=frame, ir_channels=None)[
        "prepbufr_tables"
    ]
    loader = conv.NNJAConvLoader(
        normalize=False,
        include_gpsro=False,
        obs_context_hours=(-45, 3),
        prepbufr_table_source=tables,
    )
    result = asyncio.run(loader.sel_time(pd.DatetimeIndex(frame.attrs["request_time"])))
    observations = result["obs_v2"][0].to_pandas()
    # Every value passes the quality and pressure checks of the loader:
    # KDEN t q ps u v, EGLL t q ps u v, CYVR t ps
    assert len(observations) == 12


def test_noaa_gts_metar_index_filters():
    assert NOAAGTSMetar._index_filters() == [{"t1t2": "SA"}, {"t1t2": "SP"}]
    families = {f["t1t2"] for f in gts_module.NOAAGTSObsConv._index_filters()}
    assert families == {"IS", "IO", "IU"}


def test_noaa_gts_metar_parse_report():
    report = module.parse_report(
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

    corrected = module.parse_report("CYVR 010900Z CCB VRB03KT 15SM 08/ Q1013")
    assert corrected["cor"] == 2 and corrected["vrb"] and corrected["wdir"] is None
    assert corrected["T"] == 8.0 and corrected["Td"] is None
    assert corrected["alt"] == 1013.0
    assert module.parse_report("KABC 010900Z NIL") is None
    assert module.parse_report("KABC 320900Z 27010KT 10/05 A3000") is None

    mps = module.parse_report("UUEE 010950Z 24005MPS CAVOK M00/M00 Q1019")
    assert mps["wspd"] == 5.0
    assert math.copysign(1.0, mps["T"]) == 1.0
    # Altimeter out of range is dropped; the SLP remark gives the pressure
    slp = module.parse_report("KABC 010955Z 00000KT 10/05 A2000 RMK SLP950")
    assert slp["alt"] is None and slp["slp"] == pytest.approx(995.0)
    rows = module.report_rows(slp, datetime(2026, 1, 1), (0.0, 0.0, 0.0))
    assert rows[0]["pres"] == pytest.approx(99500.0)


def test_noaa_gts_metar_parse_bulletin():
    reports = module.parse_bulletin(BULLETIN, TIME)
    assert [r["sid"] for r, _ in reports] == ["KDEN", "CYVR", "ZZZZ", "KMCX"]
    # Continuation line joined: the T group refines the temperature
    assert reports[0][0]["T"] == pytest.approx(5.0)
    assert reports[0][1] == datetime(2026, 11, 25, 11, 53)
    # A CCx heading marks every report of the bulletin as corrected
    ((corrected, _),) = module.parse_bulletin(CORRECTED, TIME)
    assert corrected["cor"] >= 1
    assert module.parse_bulletin("no heading\r\nKDEN 251153Z", TIME) == []


def test_noaa_gts_metar_helpers(tmp_path):
    path = tmp_path / "stations.cache.json.gz"
    path.write_bytes(stations_body())
    stations = module.load_station_table(str(path))
    assert set(stations) == {"KDEN", "EGLL", "KMCX", "CYVR"}
    assert stations["EGLL"] == (51.48, pytest.approx(359.55), 25.0)
    assert module.station_pressure_from_altimeter(1013.25, 0.0) == pytest.approx(
        1013.25
    )
    assert module.station_pressure_from_mslp(1000.0, 900.0, None) is None
    assert module.specific_humidity(280.0, 285.0, 1e5) is None
    assert module.wind_components(None, 5.0) is None
    assert module.resolve_time(31, 23, 50, datetime(2026, 1, 1, 0, 5)) == (
        datetime(2025, 12, 31, 23, 50)
    )
    for t, cycle in (
        (datetime(2026, 1, 1, 3), datetime(2026, 1, 1, 0)),
        (datetime(2026, 1, 1, 3, 1), datetime(2026, 1, 1, 6)),
        (datetime(2026, 1, 1, 21, 30), datetime(2026, 1, 2, 0)),
    ):
        assert module.synthetic_cycle(t) == cycle
    # NCEP Tetens: dew point 280 K at 1000 hPa is about 6.19 g/kg
    assert module.specific_humidity(285.0, 280.0, 1e5) == pytest.approx(
        6.19e-3, rel=5e-3
    )


def test_noaa_gts_metar_lexicon():
    assert set(NOAAGTSMetarLexicon.VOCAB) == {"t", "q", "pres", "u", "v"}
    key, modifier = NOAAGTSMetarLexicon["u"]
    frame = pd.DataFrame({"observation": [1.0]})
    assert modifier(frame) is frame
