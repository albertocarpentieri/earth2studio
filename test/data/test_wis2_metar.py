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
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from earth2studio.data import WIS2Metar, fetch_dataframe
from earth2studio.data import wis2 as wis2_module
from earth2studio.data import wis2_metar as module
from earth2studio.data.utils_ncep import _conv_stream_schema

pytestmark = pytest.mark.timeout(30)

TIME = datetime(2026, 11, 25, 12)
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

# SAUS bulletin of 25 Nov 2026 11:55 UTC, CRLF and continuation lines as relayed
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


def _notice(id, ttaaii, cccc, minute):
    return {
        "id": id,
        "properties": {
            "pubtime": (TIME + timedelta(minutes=minute)).isoformat() + "Z",
            "data_id": id,
            "metadata_id": "test-gateway",
            "topic": f"{module.WIS2_METAR_TOPICS[0]}/X/X/01/{cccc}",
            "gts": {"ttaaii": ttaaii, "cccc": cccc},
        },
        "links": [{"rel": "canonical", "href": f"https://payload.test/{id}"}],
    }


@pytest.fixture
def replay(monkeypatch, tmp_path):
    """WIS2 replay of three SA bulletins and a non-METAR notice; no network."""
    monkeypatch.setenv("EARTH2STUDIO_DATA_CACHE", str(tmp_path))
    notices = [
        _notice("b", "SAUK01", "EGRR", -6),
        _notice("a", "SAUS70", "KWBC", -4),
        _notice("c", "SAUK01", "EGRR", -2),
        _notice("x", "SMUS01", "KWBC", -1),
    ]
    payloads = {
        "https://payload.test/a": BULLETIN.encode(),
        "https://payload.test/b": ORIGINAL.encode(),
        "https://payload.test/c": CORRECTED.encode(),
        module.AWC_STATIONS_KEY: gzip.compress(json.dumps(STATIONS).encode()),
    }
    requests = []

    @asynccontextmanager
    async def get(client, url, **kwargs):
        requests.append((url, kwargs))
        if url == WIS2Metar.BASE_URL:
            topic = kwargs["params"]["topic"]
            features = [
                n for n in notices if n["properties"]["topic"].startswith(topic)
            ]
            body = json.dumps(
                {
                    "features": features,
                    "numberMatched": len(features),
                    "numberReturned": len(features),
                    "links": [],
                }
            ).encode()
        else:
            body = payloads[url]

        async def chunks(size):
            for start in range(0, len(body), size):
                yield body[start : start + size]

        yield SimpleNamespace(
            raise_for_status=lambda: None,
            headers={},
            content=SimpleNamespace(iter_chunked=chunks),
        )

    class _Result:
        async def bytes_async(self):
            return payloads[module.AWC_STATIONS_KEY]

    async def get_async(store, key):
        requests.append((key, {}))
        return _Result()

    monkeypatch.setattr(wis2_module.aiohttp.ClientSession, "get", get)
    monkeypatch.setattr(module.obstore, "get_async", get_async)
    return SimpleNamespace(requests=requests)


@pytest.mark.parametrize("layout", ["wide", "long"])
def test_wis2_metar_call_layouts(replay, layout):
    source = WIS2Metar(layout=layout, verbose=False, errors="raise")
    frame = source(TIME, VARIABLES)
    schema = (
        source.SCHEMA if layout == "long" else _conv_stream_schema(VARIABLES, "test")
    )
    assert pa.Schema.from_pandas(frame).remove_metadata() == schema.remove_metadata()
    assert frame.attrs["source"] == source.SOURCE_ID
    # Only SA/SP payloads and the station table are downloaded
    fetched = [u for u, _ in replay.requests if u != WIS2Metar.BASE_URL]
    assert "https://payload.test/x" not in fetched
    assert module.AWC_STATIONS_KEY in fetched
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
    assert mass.loc["KDEN", "elev"] == 1656 and mass.loc["KDEN", "level_cat"] == 0
    assert mass.loc["KDEN", "pres"] == pytest.approx(
        module.station_pressure_from_altimeter(30.0 * 33.8639, 1656) * 100
    )
    # The corrected EGLL bulletin replaces the original
    assert mass.loc["EGLL", "observation_t"] == pytest.approx(282.15)
    assert wind.loc["EGLL", "observation_u"] == pytest.approx(
        12 * 0.514444 * math.sin(math.radians(60)), rel=1e-4
    )
    assert pd.isna(wind.loc["EGLL", "elev"]) and wind.loc["EGLL", "level_cat"] == 6
    assert "CYVR" not in wind.index


def test_wis2_metar_windows_and_topics(replay):
    source = WIS2Metar(
        time_tolerance=(timedelta(minutes=-2), timedelta(0)), verbose=False
    )
    assert sorted(source(TIME, "t")["station"]) == ["CYVR"]
    topics = {kw["params"]["topic"] for _, kw in replay.requests if "params" in kw}
    assert topics == set(module.WIS2_METAR_TOPICS)
    assert WIS2Metar._accept_notice({"properties": {"gts": {"ttaaii": "SPUS70"}}})
    assert not WIS2Metar._accept_notice({"properties": {"gts": {"ttaaii": "SMUS01"}}})


def test_wis2_metar_healda_adapter_and_loader(replay):
    adapter = pytest.importorskip("healda.observations.adapters.e2s_nnja")
    conv = pytest.importorskip("healda.observations.loaders.nnja_conventional")
    frame = fetch_dataframe(
        WIS2Metar(cache=False, verbose=False),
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
    # Every value passes the loader: KDEN t q ps u v, EGLL t q ps u v, CYVR t ps
    assert len(result["obs_v2"][0].to_pandas()) == 12


def test_wis2_metar_parse_report():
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
    assert report["T"] == pytest.approx(-1.8) and report["Td"] == pytest.approx(-3.0)
    assert report["alt"] == pytest.approx(30.23 * 33.8639)
    corrected = module.parse_report("CYVR 010900Z CCB VRB03KT 15SM 08/ Q1013")
    assert corrected["cor"] == 2 and corrected["wdir"] is None
    assert module.parse_report("KABC 010900Z NIL") is None
    slp = module.parse_report("KABC 010955Z 00000KT 10/05 A2000 RMK SLP950")
    assert slp["alt"] is None and slp["slp"] == pytest.approx(995.0)
    rows = module.report_rows(slp, datetime(2026, 1, 1), (0.0, 0.0, 0.0))
    assert rows[0]["pres"] == pytest.approx(99500.0)


def test_wis2_metar_parse_bulletin_and_helpers(tmp_path):
    reports = module.parse_bulletin(BULLETIN, TIME)
    assert [r["sid"] for r, _ in reports] == ["KDEN", "CYVR", "ZZZZ", "KMCX"]
    assert reports[0][1] == datetime(2026, 11, 25, 11, 53)
    ((corrected, _),) = module.parse_bulletin(CORRECTED, TIME)
    assert corrected["cor"] >= 1
    assert module.parse_bulletin("no heading\r\nKDEN 251153Z", TIME) == []
    path = tmp_path / "stations.cache.json.gz"
    path.write_bytes(gzip.compress(json.dumps(STATIONS).encode()))
    stations = module.load_station_table(str(path))
    assert set(stations) == {"KDEN", "EGLL", "KMCX", "CYVR"}
    assert module.synthetic_cycle(datetime(2026, 1, 1, 3, 1)) == datetime(2026, 1, 1, 6)
    assert module.specific_humidity(285.0, 280.0, 1e5) == pytest.approx(
        6.19e-3, rel=5e-3
    )
