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
import json
import pathlib
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from earth2studio.data import GOESSatwnd, WIS2Satwnd, fetch_dataframe
from earth2studio.data import geo_satwnd as gs
from earth2studio.data import wis2 as wis2_module
from earth2studio.data.utils_ncep import _NCEP_SATWND_WIDE_SCHEMA
from earth2studio.lexicon import GeoSatwndLexicon

pytestmark = pytest.mark.timeout(30)

TIME = datetime(2026, 11, 30, 12)
NOW = datetime.now(timezone.utc).replace(tzinfo=None)


# ──────────────────────────────────────────────────────────────────────────
# Fakes: earth2bufr batches, WIS2 replay and GOES-R NetCDF
# ──────────────────────────────────────────────────────────────────────────


def amv_batch(
    obs: datetime, said: int, swcm: int, n: int = 3, gnap: bool = True, message: int = 0
) -> pa.RecordBatch:
    """Flat earth2bufr batch of an AMV template, repeated names as earth2bufr emits."""

    def col(value):
        return pa.array(np.full(n, value, dtype=np.float64))

    columns = [
        ("B001007", col(said)),
        ("B002023", col(swcm)),
        ("B004001", col(obs.year)),
        ("B004002", col(obs.month)),
        ("B004003", col(obs.day)),
        ("B004004", col(obs.hour)),
        ("B004005", col(obs.minute)),
        ("B004006", col(0)),
        ("B005001", pa.array(np.linspace(-5, 5, n))),
        ("B006001", col(140.0)),
        ("B007004", pa.array([20000.0] * (n - 1) + [None])),  # last: no height
        ("B011001", col(180.0)),  # from the south
        ("B011002", col(5.0)),
        ("B002163", col(14)),
        ("B007024", col(12.5)),
        # A later occurrence: must not be read
        ("B007004", col(99999.0)),
        ("B011001", col(0.0)),
    ]
    if gnap:
        columns += [
            ("B001032", col(101)),
            ("B033007", col(81)),
            ("B001032", col(102)),
            ("B033007", col(85)),
        ]
    else:
        columns += [("B001044", col(1)), ("B033007", col(90))]
    columns.append(("_source_message_index", pa.array(np.full(n, message, np.uint64))))
    names = [name for name, _ in columns]
    return pa.RecordBatch.from_arrays([c for _, c in columns], names=names)


def bufr_message(tag: bytes) -> bytes:
    """Bytes framed as a BUFR message: Section 0 length, payload ``tag``, 7777."""
    return b"BUFR" + (len(tag) + 12).to_bytes(3, "big") + b"\x04" + tag + b"7777"


class FakeBufr:
    def __init__(self, batches):
        self._batches = batches

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def iter_batches(self, **kwargs):
        return iter(self._batches)


def fake_open_bufr(winds: dict[bytes, list[tuple]], obs: datetime):
    """earth2bufr stand-in: each message's payload tag selects its batches
    (``(said, swcm, gnap)`` per batch); a ``bad`` message is rejected."""

    def open_bufr(path):
        messages = gs.split_bufr_messages(pathlib.Path(path).read_bytes())
        batches = []
        for index, message in enumerate(messages):
            tag = message[8:-4]
            if tag == b"bad":
                raise ValueError(f"Source BUFR message {index}: Unsupported operator")
            for said, swcm, gnap in winds[tag]:
                batches.append(amv_batch(obs, said, swcm, gnap=gnap, message=index))
        return FakeBufr(batches)

    return open_bufr


def _notice(id, ttaaii, cccc, topic, minute=20):
    return {
        "id": id,
        "properties": {
            "pubtime": (TIME + timedelta(minutes=minute)).isoformat() + "Z",
            "data_id": id,
            "metadata_id": "test-gateway",
            "topic": topic,
            "gts": {"ttaaii": ttaaii, "cccc": cccc},
        },
        "links": [{"rel": "canonical", "href": f"https://payload.test/{id}"}],
    }


@pytest.fixture
def replay(monkeypatch, tmp_path):
    """WIS2 replay with Himawari, Meteosat and a non-AMV notice; earth2bufr faked."""
    monkeypatch.setenv("EARTH2STUDIO_DATA_CACHE", str(tmp_path))
    jma, dwd = gs.WIS2_SATWND_FEEDS["himawari"][0], gs.WIS2_SATWND_FEEDS["meteosat"][0]
    notices = {
        jma[0]: [
            _notice("hima", "IXCN51", "RJTD", jma[0]),
            # Re-published bulletin: its winds are returned once
            _notice("hima-again", "IXCN51", "RJTD", jma[0], minute=30),
            # Another originator: rejected before download
            _notice("other", "IXCN51", "XXXX", jma[0]),
        ],
        dwd[0]: [
            _notice("meteo", "IXVA01", "EUMG", dwd[0]),
            # Not an AMV bulletin
            _notice("synop", "ISMD01", "EUMG", dwd[0]),
        ],
    }
    payloads = {
        "https://payload.test/hima": b"GTS header\r\r\n" + bufr_message(b"ixc"),
        # Same winds under another GTS header: other bytes, winds dropped as repeats
        "https://payload.test/hima-again": b"GTS header 2\r\r\n" + bufr_message(b"ixc"),
        "https://payload.test/meteo": bufr_message(b"ixv"),
    }
    requests = []

    @asynccontextmanager
    async def get(client, url, **kwargs):
        requests.append((url, kwargs))
        if url == WIS2Satwnd.BASE_URL:
            topic = kwargs["params"]["topic"]
            features = sorted(
                notices.get(topic, []), key=lambda n: n["properties"]["pubtime"]
            )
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

    obs = TIME + timedelta(minutes=10)
    # Himawari-9 IR; Meteosat-9 WV and a GK-2A wind that GDAS does not type
    monkeypatch.setattr(wis2_module.aiohttp.ClientSession, "get", get)
    monkeypatch.setattr(
        gs,
        "open_bufr",
        fake_open_bufr(
            {b"ixc": [(174, 1, True)], b"ixv": [(56, 3, False), (811, 1, True)]}, obs
        ),
    )
    return SimpleNamespace(requests=requests, obs=obs)


def write_goes_file(path, scan: datetime, n: int = 4) -> None:
    """GOES-R DMW file with ``n`` winds at the scan time; the last one has DQF 1."""
    seconds = (scan - datetime(2000, 1, 1, 12)).total_seconds() + 20.7
    with h5py.File(path, "w") as f:
        f["lat"] = np.linspace(-10, 10, n)
        f["lon"] = np.full(n, -75.0)
        f["pressure"] = np.full(n, 250.0, dtype=np.float32)
        f["wind_speed"] = np.full(n, 10.0, dtype=np.float32)
        f["wind_direction"] = np.full(n, 270.0, dtype=np.float32)  # from the west
        f["time"] = np.full(n, seconds)
        f["DQF"] = np.array([0] * (n - 1) + [1], dtype=np.int8)
        f["local_zenith_angle"] = np.full(n, 30.0, dtype=np.float32)


# ──────────────────────────────────────────────────────────────────────────
# WIS2Satwnd
# ──────────────────────────────────────────────────────────────────────────


def test_wis2_satwnd_layouts_typing_and_selection(replay):
    source = WIS2Satwnd(verbose=False)
    wide = source(TIME, ["u", "v"])
    assert pa.Schema.from_pandas(wide).remove_metadata() == (
        _NCEP_SATWND_WIDE_SCHEMA.remove_metadata()
    )
    assert wide.attrs["source"] == source.SOURCE_ID
    downloaded = sorted(
        url for url, _ in replay.requests if url.startswith("https://payload.test/")
    )
    # Notices of other originators and non-AMV bulletins are not downloaded
    assert downloaded == [
        "https://payload.test/hima",
        "https://payload.test/hima-again",
        "https://payload.test/meteo",
    ]
    # Himawari: 3 (re-published once); Meteosat: 3 typed, the GK-2A rows of the
    # bulletin are dropped. A wind without a height keeps a null pressure
    assert len(wide) == 6
    assert sorted(wide["subset"].unique()) == ["NC005044", "NC005069"]
    assert wide["pres"].isna().sum() == 2
    assert wide["quality"].isna().all()
    assert (wide["class"] == "SATWND").all()
    hima = wide[wide["satellite_id"] == 174]
    assert hima["observation_u"].tolist() == pytest.approx([0.0] * 3, abs=1e-5)
    assert hima["observation_v"].tolist() == pytest.approx([5.0] * 3)
    assert hima["pres"].tolist()[:2] == [20000.0, 20000.0]
    assert (hima["height_method"] == 14).all()
    assert (hima["time"] == pd.Timestamp(replay.obs)).all()
    quality = hima["quality_indicators"].iloc[0]
    assert [q["application"] for q in quality] == [101, 102]
    assert [q["confidence"] for q in quality] == [81.0, 85.0]
    meteo = wide[wide["satellite_id"] == 56]
    assert meteo["amv_quality_indicators"].iloc[0][0]["confidence"] == 90.0
    # Synthetic six-hourly cycle (cycle - 3h, cycle + 3h]
    cycle = (pd.Timestamp(replay.obs) - pd.Timedelta(hours=3)).ceil("6h")
    assert (wide["cycle_time"] == cycle).all()

    long = WIS2Satwnd(layout="long", verbose=False)(TIME, ["u", "v"])
    assert (
        pa.Schema.from_pandas(long).remove_metadata() == source.SCHEMA.remove_metadata()
    )
    counts = long[long["variable"] == "u"].groupby("type").size().to_dict()
    assert counts == {252: 3, 254: 3}

    projected = source(TIME, ["u", "v"], fields=["time", "observation_v"])
    assert list(projected.columns) == ["time", "observation_v"]
    with pytest.raises(KeyError):
        source(TIME, "t")


def test_wis2_satwnd_feeds_and_windows(replay):
    source = WIS2Satwnd(sources="meteosat", verbose=False)
    assert source._topics() == tuple(t for t, _, _ in gs.WIS2_SATWND_FEEDS["meteosat"])
    frame = source(TIME, "u")
    assert set(frame["satellite_id"]) == {56}
    topics = {kw["params"]["topic"] for url, kw in replay.requests if "params" in kw}
    assert topics == set(source._topics())
    # Winds outside the observation window are not returned
    late = WIS2Satwnd(
        verbose=False, time_tolerance=(timedelta(minutes=-5), timedelta(minutes=5))
    )
    assert late(TIME, "u").empty
    with pytest.raises(ValueError, match="sources"):
        WIS2Satwnd(sources=["gk2a"])
    assert WIS2Satwnd._accept_notice(
        {"properties": {"gts": {"ttaaii": "IUVA01", "cccc": "EUMG"}}}
    )
    assert not WIS2Satwnd._accept_notice({"properties": {}})


def test_wis2_satwnd_healda_adapter_keeps_typed_winds(replay):
    adapter = pytest.importorskip("healda.observations.adapters.e2s_nnja")
    frame = fetch_dataframe(
        WIS2Satwnd(cache=False, verbose=False),
        np.array([TIME], dtype="datetime64[ns]"),
        np.array(["u", "v"]),
    )
    tables = adapter.analysis_tables(satwnd=frame, ir_channels=None)
    satwnd = pa.concat_tables(list(tables["satwnd_tables"].values()))
    # The adapter resolves the GSI report types from subset, SAID and SWCM
    assert sorted(set(satwnd["gsi_observation_type"].to_pylist())) == [252, 254]
    assert satwnd.num_rows == 6


# ──────────────────────────────────────────────────────────────────────────
# GOESSatwnd
# ──────────────────────────────────────────────────────────────────────────


def test_goes_satwnd_call_mock(tmp_path, monkeypatch):
    monkeypatch.setenv("EARTH2STUDIO_DATA_CACHE", str(tmp_path))
    scan = TIME.replace(minute=0)
    published = TIME + timedelta(minutes=25)
    key = (
        f"ABI-L2-DMWF/{scan:%Y/%j/%H}/OR_ABI-L2-DMWF-M6C14_G19_"
        f"s{scan:%Y%j%H%M%S}0_e{scan:%Y%j%H%M%S}0_c{scan:%Y%j%H%M%S}0.nc"
    )
    late = key.replace("C14", "C02")
    listings = {"ABI-L2-DMWF": [(key, published), (late, TIME + timedelta(hours=5))]}

    async def list_objects(self, bucket, prefix):
        for start, objects in listings.items():
            if prefix.startswith(start) and f"{scan:%Y/%j/%H}" in prefix:
                return objects
        return []

    downloaded = []

    async def fetch_remote(self, task):
        path = pathlib.Path(self.local_path(task))
        path.parent.mkdir(parents=True, exist_ok=True)
        downloaded.append(task.key)
        write_goes_file(path, scan)
        return str(path)

    monkeypatch.setattr(GOESSatwnd, "_list_objects", list_objects)
    monkeypatch.setattr(GOESSatwnd, "_fetch_remote_file", fetch_remote)

    source = GOESSatwnd(sources=["goes19"], verbose=False)
    wide = source(TIME, ["u", "v"])
    # Published after the search window: not downloaded
    assert downloaded == [key]
    # NNJAObsSatwnd's wide columns; ``class`` is dictionary-encoded as there
    assert list(wide.columns) == _NCEP_SATWND_WIDE_SCHEMA.names
    assert len(wide) == 3  # the DQF 1 wind is dropped
    assert (wide["subset"] == "NC005030").all()
    assert (wide["satellite_id"] == 273).all()
    assert wide["observation_u"].tolist() == pytest.approx([10.0] * 3)
    assert wide["observation_v"].tolist() == pytest.approx([0.0] * 3, abs=1e-5)
    assert (wide["pres"] == 25000.0).all()
    assert (wide["lon"] == 285.0).all()
    assert (wide["time"] == pd.Timestamp(scan + timedelta(seconds=20))).all()

    long = GOESSatwnd(sources=["goes19"], layout="long", verbose=False)(TIME, "u")
    assert list(long.columns) == source.SCHEMA.names
    assert (long["type"] == 245).all() and len(long) == 3


def test_goes_satwnd_listing_window(tmp_path, monkeypatch):
    monkeypatch.setenv("EARTH2STUDIO_DATA_CACHE", str(tmp_path))
    seen = []

    async def list_objects(self, bucket, prefix):
        seen.append(prefix)
        return []

    monkeypatch.setattr(GOESSatwnd, "_list_objects", list_objects)
    source = GOESSatwnd(
        sources=["goes18"],
        time_tolerance=(timedelta(hours=-2), timedelta(0)),
        verbose=False,
    )
    frame = source(TIME, "v")
    assert frame.empty and list(frame.columns) == _NCEP_SATWND_WIDE_SCHEMA.names
    hours = sorted({p.split("/", 1)[1] for p in seen})
    # Window start minus the scan slack up to the window end
    assert hours == [f"{TIME - timedelta(hours=h):%Y/%j/%H}/" for h in (3, 2, 1, 0)]
    assert {p.split("/", 1)[0] for p in seen} == set(gs.GOES_PRODUCTS)


@pytest.mark.parametrize("cache", [False, True])
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("fail", [False, True])
def test_goes_satwnd_cleanup(tmp_path, monkeypatch, cache, use_async, fail):
    monkeypatch.setenv("EARTH2STUDIO_DATA_CACHE", str(tmp_path))
    source = GOESSatwnd(cache=cache, verbose=False)
    cache_path = pathlib.Path(source.cache)

    async def create_tasks(windows, requests):
        cache_path.mkdir(parents=True, exist_ok=True)
        (cache_path / "partial.nc").write_bytes(b"data")
        if fail:
            raise ValueError("listing failed")
        return []

    monkeypatch.setattr(source, "_create_tasks", create_tasks)

    def fetch():
        if use_async:
            return asyncio.run(source.fetch(TIME, "u"))
        return source(TIME, "u")

    if fail:
        with pytest.raises(ValueError, match="listing failed"):
            fetch()
    else:
        assert isinstance(fetch(), pd.DataFrame)
    assert cache_path.exists() == cache


def test_goes_satwnd_exceptions_and_available():
    with pytest.raises(ValueError, match="sources"):
        GOESSatwnd(sources=["himawari"])
    with pytest.raises(ValueError, match="layout"):
        GOESSatwnd(layout="tall")
    source = GOESSatwnd(verbose=False)
    with pytest.raises(KeyError):
        source(TIME, "t")
    with pytest.raises(ValueError, match="future"):
        source(NOW + timedelta(days=2), "u")
    assert GOESSatwnd.available(TIME)
    assert GOESSatwnd.available(np.datetime64(TIME))
    assert not GOESSatwnd.available(NOW + timedelta(days=2))


# ──────────────────────────────────────────────────────────────────────────
# Decoding helpers
# ──────────────────────────────────────────────────────────────────────────


def test_geo_satwnd_split_fallback(tmp_path, monkeypatch):
    good, bad, vis = bufr_message(b"good"), bufr_message(b"bad"), bufr_message(b"vis")
    path = tmp_path / "bulletin"
    path.write_bytes(b"GTS header\r\r\n" + good + b"\r\r\n" + bad + vis + b"junk")
    assert gs.split_bufr_messages(path.read_bytes()) == [good, bad, vis]
    winds = {b"good": [(174, 1, True)], b"vis": [(174, 2, True)]}
    monkeypatch.setattr(gs, "open_bufr", fake_open_bufr(winds, TIME))
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    # The rejected message is dropped; the others decode
    table = gs.decode_amv_file(str(path), str(scratch))
    # Three winds per message; the third has no height (null pressure)
    assert table.column("type").to_pylist() == [252] * 3 + [242] * 3
    assert table.column("pres").null_count == 2
    assert not any(scratch.iterdir())

    # An error that names no message: each message is decoded on its own
    def reject_groups(name):
        if len(gs.split_bufr_messages(pathlib.Path(name).read_bytes())) > 1:
            raise ValueError("Source BUFR message group 0..2: unsupported")
        return fake_open_bufr(winds, TIME)(name)

    monkeypatch.setattr(gs, "open_bufr", reject_groups)
    table, failed = gs.decode_bufr_messages([good, bad, vis], str(scratch))
    assert failed == 1 and table.num_rows == 6

    def reject(name):
        raise ValueError("unsupported")

    monkeypatch.setattr(gs, "open_bufr", reject)
    assert gs.decode_amv_file(str(path), str(scratch)) is None
    empty = tmp_path / "empty"
    empty.write_bytes(b"no bufr here")
    assert gs.decode_amv_file(str(empty), str(scratch)) is None


def test_geo_satwnd_typing_and_names():
    saids = np.array([174.0, 174.0, 174.0, 173.0, 56.0, 57.0, 811.0, np.nan])
    methods = np.array([1.0, 2.0, 5.0, 3.0, 2.0, 4.0, 1.0, 1.0])
    assert gs._typed_subsets(saids, methods) == [
        "NC005044",
        "NC005045",
        "NC005046",
        "NC005046",
        "NC005068",
        "NC005069",
        None,
        None,
    ]
    assert gs.SUBSET_REPORT_TYPE["NC005044"] == 252
    assert gs.SUBSET_REPORT_TYPE["NC005067"] == 253
    name = (
        "OR_ABI-L2-DMWVF-M6C08_G19_s20263380500216_e20263380509524_"
        "c20263380540250.nc"
    )
    assert gs.goes_scan(name) == ("DMWVF", 8, "G19", datetime(2026, 12, 4, 5, 0, 21))
    assert gs.goes_scan(name.replace("C08", "C13")) is None


def test_geo_satwnd_lexicon():
    for variable in ("u", "v"):
        key, modifier = GeoSatwndLexicon[variable]
        assert key == f"satwnd::{variable}"
        frame = pd.DataFrame({"observation": [1.0]})
        assert modifier(frame) is frame
    with pytest.raises(KeyError):
        GeoSatwndLexicon["t"]
