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

import json
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from earth2studio.data import NOAAGTSObsGPSRO, WIS2ObsGPSRO
from earth2studio.data import wis2 as wis2_mod
from earth2studio.data import wis2_gpsro as mod
from earth2studio.data.utils_ncep import _NCEP_GPSRO_WIDE_SCHEMA
from earth2studio.lexicon import WIS2ObsGPSROLexicon

pytestmark = pytest.mark.timeout(30)

TIME = datetime(2026, 12, 18)
VARIABLES = ["gps", "gps_refractivity"]
LIVE_TIME = (datetime.now(timezone.utc) - timedelta(hours=6)).replace(
    tzinfo=None, minute=0, second=0, microsecond=0
)

_FREQUENCY = pa.struct(
    [
        ("B002121", pa.float64()),
        ("B007040", pa.float64()),
        ("B015037", pa.float64()),
        ("B008023", pa.float64()),
        ("B015037", pa.float64()),
        ("B008023", pa.float64()),
    ]
)
_LEVEL = pa.struct(
    [
        ("B005001", pa.float64()),
        ("B006001", pa.float64()),
        ("B005021", pa.float64()),
        ("B031001", pa.list_(_FREQUENCY)),
        ("B033007", pa.float64()),
    ]
)
_REFRACTIVITY = pa.struct(
    [
        ("B007007", pa.float64()),
        ("B015036", pa.float64()),
        ("B008023", pa.float64()),
        ("B015036", pa.float64()),
        ("B008023", pa.float64()),
        ("B033007", pa.float64()),
    ]
)


def occultation_batch(said=(750, 269), minute=(-5, -4), refractivity=True):
    """A decoded template 3-10-026 batch under WMO names, one occultation per row."""
    n = len(said)
    levels = [
        [
            # Level 0: L1, L2 and ionosphere-corrected (MEFR 0) entries
            {
                "B005001": 10.0,
                "B006001": -20.0,
                "B005021": 0.0,
                "B031001": [
                    (1.5e9, 6.38e6, 0.020, 13, 1e-4, 13),
                    (1.2e9, 6.38e6, 0.021, 13, 1e-4, 13),
                    (0.0, 6.38e6, 0.022, 13, 1e-4, 13),
                ],
                "B033007": 100.0,
            },
            # Level 1: no corrected entry, so its last entry is used
            {
                "B005001": None,
                "B006001": None,
                "B005021": 0.0,
                "B031001": [
                    (1.5e9, 6.39e6, 0.010, 13, 1e-4, 13),
                    (1.2e9, 6.39e6, 0.011, 13, 1e-4, 13),
                ],
                "B033007": 100.0,
            },
        ]
        for _ in range(n)
    ]
    refr = [
        (
            [(1000.0, 300.0, 13, 1.0, 13, 100.0), (2000.0, 250.0, 13, 1.0, 13, 100.0)]
            if refractivity
            else []
        )
        for _ in range(n)
    ]
    stamps = [TIME + timedelta(minutes=m, seconds=30) for m in minute]
    columns = {
        "B001007": pa.array(said, pa.float64()),
        "B004001": pa.array([float(s.year) for s in stamps]),
        "B004002": pa.array([float(s.month) for s in stamps]),
        "B004003": pa.array([float(s.day) for s in stamps]),
        "B004004": pa.array([float(s.hour) for s in stamps]),
        "B004005": pa.array([float(s.minute) for s in stamps]),
        "B004006": pa.array([float(s.second) for s in stamps]),
        "B033039": pa.array([8192.0] * n),
        "B033007": pa.array([95.0] * n),
        "B001050": pa.array([7.0] * n),
        "B005001": pa.array([11.0] * n),
        "B006001": pa.array([-21.0] * n),
        "B010035": pa.array([6.37e6] * n),
        "B010036": pa.array([15.0] * n),
        "B031002": pa.array(levels, pa.list_(_LEVEL)),
        "B031002_2": pa.array(refr, pa.list_(_REFRACTIVITY)),
        "_source_message_index": pa.array([0] * n, pa.int64()),
        "_source_subset_index": pa.array(range(n), pa.int64()),
    }
    return pa.RecordBatch.from_pydict(columns)


def test_wis2_gpsro_rows():
    rows = mod.gpsro_rows(occultation_batch())
    frame = pd.DataFrame(rows)
    gps = frame[frame["observation_gps"].notna()]
    assert np.allclose(gps["observation_gps"], [0.022, 0.011] * 2)
    # Impact parameter minus the local radius of curvature
    assert np.allclose(gps["elev"], [10_000.0, 20_000.0] * 2)
    # The level's tangent point, else the occultation's reference point
    assert np.allclose(gps["lat"], [10.0, 11.0] * 2)
    assert np.allclose(gps["lon"], [340.0, 339.0] * 2)
    assert gps["type"].tolist() == [750, 750, 269, 269]
    assert gps["station"].tolist() == ["07500007"] * 2 + ["02690007"] * 2
    assert (gps["quality_gps"] == 8192).all()
    assert (frame["class"] == "GPSRO").all()
    assert (frame["report_time"] == frame["time"]).all()
    assert (frame["cycle_time"] == pd.Timestamp(TIME)).all()
    refr = frame[frame["observation_gps_refractivity"].notna()]
    assert np.allclose(refr["observation_gps_refractivity"], [300.0, 250.0] * 2)
    assert np.allclose(refr["elev"], [1000.0, 2000.0] * 2)
    assert np.allclose(refr["lat"], 11.0)
    assert not mod.gpsro_rows(occultation_batch(refractivity=False)) == []
    with pytest.raises(ValueError):
        mod.gpsro_rows(pa.RecordBatch.from_pydict({"B001007": [1.0]}))


def test_wis2_gpsro_decode_bufr(tmp_path, monkeypatch):
    path = tmp_path / "bulletin.bin"
    path.write_bytes(b"IUTA14 KWBC 180001\r\r\n" + b"BUFR" * 8)
    messages = [
        SimpleNamespace(
            descriptors=descriptors, offset=0, size_bytes=8, source_message_index=i
        )
        for i, descriptors in enumerate(
            [["3-10-026"], ["0-01-016", "3-10-026"], ["3-07-080"], ["3-10-026"]]
        )
    ]
    monkeypatch.setattr(
        mod.earth2bufr,
        "get_metadata",
        Mock(return_value=SimpleNamespace(messages=messages)),
    )
    opened = []

    @contextmanager
    def open_bufr(selected, strict):
        opened.append(strict)
        if len(opened) == 3:
            raise ValueError("unsupported operator 2-08-032")
        yield SimpleNamespace(
            iter_batches=lambda **kwargs: [occultation_batch((750,), (-5,))]
        )

    monkeypatch.setattr(mod.earth2bufr, "open_bufr", open_bufr)
    with pytest.warns(RuntimeWarning, match="message 3"):
        rows = mod.decode_gpsro_bufr(path)
    # The third template is skipped, the fourth message fails and is skipped
    assert opened == [False, False, False]
    assert len(rows) == 8
    monkeypatch.setattr(
        mod.earth2bufr,
        "get_metadata",
        Mock(return_value=SimpleNamespace(messages=[])),
    )
    with pytest.raises(ValueError):
        mod.decode_gpsro_bufr(path)


def _notice(name, minute, topic, data_id=None):
    return {
        "id": name,
        "properties": {
            "pubtime": (TIME + timedelta(minutes=minute)).isoformat() + "Z",
            "data_id": data_id or name,
            "metadata_id": "test",
            "topic": topic,
        },
        "links": [{"rel": "canonical", "href": f"https://payload.test/{name}"}],
    }


@pytest.fixture
def replay(monkeypatch, tmp_path):
    """Fake WIS2 index and payloads; payload bytes name the decoded batch."""
    monkeypatch.setenv("EARTH2STUDIO_DATA_CACHE", str(tmp_path))
    gateway = "cache/a/wis2/jp-jma-gts-to-wis2/data/core/I/U/T/A/14/KWBC"
    cma = f"cache/a/wis2/cn-cma/{mod._SPACE}/fy-3e/gnos-2"
    notices = {
        # COSMIC-2 and FY-3E in one bulletin, and the FY-3E bulletin again later
        # from CMA's own topic
        gateway: [_notice("a", 10, gateway)],
        cma: [_notice("b", 40, cma)],
    }
    payloads = {"a": [(750, 524), (-5, -4)], "b": [(524,), (-4,)]}
    requests = []

    @asynccontextmanager
    async def get(client, url, params=None, **kwargs):
        requests.append((url, params))
        if url == WIS2ObsGPSRO.BASE_URL:
            start, end = (
                pd.Timestamp(s).tz_localize(None) for s in params["datetime"].split("/")
            )
            features = [
                n
                for topic, group in notices.items()
                if topic.startswith(params["topic"])
                for n in group
                if start
                <= pd.Timestamp(n["properties"]["pubtime"]).tz_localize(None)
                <= end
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
            body = url.rsplit("/", 1)[-1].encode()

        async def chunks(size):
            yield body

        yield SimpleNamespace(
            raise_for_status=lambda: None,
            headers={},
            content=SimpleNamespace(iter_chunked=chunks),
        )

    def decode(path):
        said, minute = payloads[Path(path).read_bytes().decode()]
        return mod.gpsro_rows(occultation_batch(said, minute))

    monkeypatch.setattr(wis2_mod.aiohttp.ClientSession, "get", get)
    monkeypatch.setattr(mod, "decode_gpsro_bufr", decode)
    return SimpleNamespace(requests=requests, notices=notices)


@pytest.mark.parametrize("layout", ["wide", "long"])
def test_wis2_gpsro_call_mock(replay, layout):
    source = WIS2ObsGPSRO(layout=layout, verbose=False)
    frame = source(TIME, VARIABLES)
    assert frame.attrs["source"] == source.SOURCE_ID
    if layout == "long":
        assert list(frame.columns) == source.SCHEMA.names
        assert set(frame["variable"]) == set(VARIABLES)
        assert len(frame) == 8
        return
    assert list(frame.columns) == [*_NCEP_GPSRO_WIDE_SCHEMA.names, "publication_time"]
    # FY-3E arrives on two topics: returned once, from the earliest publication
    assert len(frame) == 8
    assert frame.groupby("type")["publication_time"].first().to_dict() == {
        524: pd.Timestamp(TIME + timedelta(minutes=10)),
        750: pd.Timestamp(TIME + timedelta(minutes=10)),
    }
    # One index query per topic prefix
    topics = [p["topic"] for url, p in replay.requests if url == source.BASE_URL]
    assert topics == [f"cache/a/wis2/{t}" for t in mod.WIS2_GPSRO_TOPICS]
    # Projection and an occultation-time window excluding the second profile
    source = WIS2ObsGPSRO(
        time_tolerance=(np.timedelta64(-5, "m"), np.timedelta64(-4, "m")),
        verbose=False,
    )
    frame = source(TIME, "gps", fields=["time", "type", "observation_gps"])
    assert list(frame.columns) == ["time", "type", "observation_gps"]
    assert frame["type"].tolist() == [750, 750]
    # Publications searched up to 15 minutes after the requested time: only the
    # gateway bulletin
    source = WIS2ObsGPSRO(
        search_tolerance=(np.timedelta64(-30, "m"), np.timedelta64(15, "m")),
        verbose=False,
    )
    frame = source(TIME, "gps")
    assert (frame["publication_time"] == TIME + timedelta(minutes=10)).all()


def test_wis2_gpsro_exceptions(replay):
    with pytest.raises(ValueError):
        WIS2ObsGPSRO(topics=[])
    with pytest.raises(ValueError):
        WIS2ObsGPSRO(topics=["cache/a/wis2", " "])
    with pytest.raises(ValueError):
        WIS2ObsGPSRO(layout="tall")
    source = WIS2ObsGPSRO(verbose=False)
    with pytest.raises(KeyError):
        source(TIME, "t")
    with pytest.raises(KeyError):
        source(TIME, "gps", fields=["observation"])
    with pytest.raises(ValueError):
        WIS2ObsGPSRO(verbose=False)(TIME, ["gps", "gps"])


def test_wis2_gpsro_accept_notice():
    def notice(topic, heading=None):
        props = {"topic": topic}
        if heading:
            props["gts"] = {"ttaaii": heading}
        return {"properties": props}

    for topic in mod.WIS2_GPSRO_TOPICS:
        assert WIS2ObsGPSRO._accept_notice(notice(f"cache/a/wis2/{topic}/14/KWBC"))
    assert WIS2ObsGPSRO._accept_notice(notice("origin/a/wis2/x/core", "IUTE14"))
    assert not WIS2ObsGPSRO._accept_notice(
        notice("cache/a/wis2/int-eumetsat/data/core/weather/x/metop-b/iasi", "IUXX01")
    )


@pytest.mark.timeout(30)
@pytest.mark.parametrize("layout", ["wide", "long"])
def test_noaa_gts_gpsro_call_mock(tmp_path, monkeypatch, layout):
    monkeypatch.setenv("EARTH2STUDIO_DATA_CACHE", str(tmp_path))
    source = NOAAGTSObsGPSRO(
        as_of=TIME + timedelta(hours=1), layout=layout, verbose=False
    )
    records = [
        # The same bulletin received twice (a retransmission) and another bulletin
        {"s3_obj": "wis2-data/incoming/IUTA/14/EKMI/a", "time": "20261218003000Z"},
        {"s3_obj": "wis2-data/incoming/IUTA/14/EKMI/a2", "time": "20261218002000Z"},
        {"s3_obj": "wis2-data/incoming/IUTB/14/KWSP/b", "time": "20261218001000Z"},
    ]
    monkeypatch.setattr(source, "_records", AsyncMock(return_value=records))
    payloads = {"a": b"ekmi", "a2": b"ekmi", "b": b"kwsp"}

    async def fetch(store, key, directory, **kwargs):
        path = Path(directory) / key.rsplit("/", 1)[-1]
        path.write_bytes(payloads[path.name])
        return str(path)

    def decode(path):
        said = 269 if Path(path).read_bytes() == b"ekmi" else 267
        return mod.gpsro_rows(occultation_batch((said,), (-5,)))

    monkeypatch.setattr(mod, "decode_gpsro_bufr", decode)
    import earth2studio.data.noaa_gts as noaa_mod

    monkeypatch.setattr(noaa_mod, "obstore_fetch_to_cache", fetch)
    frame = source(TIME, VARIABLES)
    if layout == "long":
        assert list(frame.columns) == source.SCHEMA.names
        assert len(frame) == 8
        return
    assert list(frame.columns) == [*_NCEP_GPSRO_WIDE_SCHEMA.names, "receipt_time"]
    assert len(frame) == 8
    assert frame.groupby("type")["receipt_time"].first().to_dict() == {
        267: pd.Timestamp(TIME + timedelta(minutes=10)),
        269: pd.Timestamp(TIME + timedelta(minutes=20)),
    }


def test_noaa_gts_gpsro_filters():
    source = NOAAGTSObsGPSRO(verbose=False)
    filters = source._index_filters()
    assert len(filters) == 12 * len(mod.NOAA_GTS_GPSRO_ORIGINATORS)
    assert {"t1t2": "IU", "a1a2": "TA", "cccc": "EKMI"} in filters
    filters = NOAAGTSObsGPSRO(originators=None, verbose=False)._index_filters()
    assert filters[0] == {"t1t2": "IU", "a1a2": "TA"} and len(filters) == 12
    with pytest.raises(ValueError):
        NOAAGTSObsGPSRO(originators=["KWBC1"])
    with pytest.raises(ValueError):
        NOAAGTSObsGPSRO(originators=[])


@pytest.mark.live(timeout=1800)
def test_wis2_gpsro_fetch():
    source = WIS2ObsGPSRO(cache=False, verbose=False)
    frame = source(LIVE_TIME, VARIABLES)
    assert list(frame.columns) == [*_NCEP_GPSRO_WIDE_SCHEMA.names, "publication_time"]
    assert not frame.empty
    assert (frame["class"] == "GPSRO").all()
    assert frame["observation_gps"].dropna().between(0, 0.1).all()
    assert (frame["publication_time"] >= frame["time"]).all()


@pytest.mark.live(timeout=1800)
def test_noaa_gts_gpsro_fetch():
    source = NOAAGTSObsGPSRO(layout="long", cache=False, verbose=False)
    frame = source(LIVE_TIME, "gps")
    assert list(frame.columns) == source.SCHEMA.names
    assert not frame.empty
    assert set(frame["variable"]) == {"gps"}
    assert (frame["receipt_time"] >= frame["time"]).all()


def test_wis2_gpsro_lexicon():
    key, modifier = WIS2ObsGPSROLexicon["gps"]
    assert key == "gpsro::15037"
    frame = pd.DataFrame({"a": [1]})
    assert modifier(frame) is frame
