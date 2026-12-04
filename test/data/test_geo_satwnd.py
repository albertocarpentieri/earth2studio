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
import pathlib
from datetime import datetime, timedelta, timezone

import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from earth2studio.data import GeoObsSatwnd
from earth2studio.data import geo_satwnd as gs
from earth2studio.lexicon import GeoObsSatwndLexicon

NOW = datetime.now(timezone.utc).replace(tzinfo=None, minute=0, second=0, microsecond=0)
LIVE_TIME = NOW - timedelta(hours=6)
# Requested time of the mocked fetches
MOCK_TIME = NOW - timedelta(hours=12)


# ──────────────────────────────────────────────────────────────────────────
# Fixtures: synthetic GOES NetCDF and earth2bufr batches
# ──────────────────────────────────────────────────────────────────────────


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


class FakeBufr:
    def __init__(self, batches):
        self._batches = batches

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def iter_batches(self, **kwargs):
        return iter(self._batches)


# ──────────────────────────────────────────────────────────────────────────
# Live tests
# ──────────────────────────────────────────────────────────────────────────


@pytest.mark.live(timeout=300)
@pytest.mark.parametrize("sources", [["goes19"], ["himawari", "meteosat"]])
def test_geo_satwnd_fetch(sources):
    ds = GeoObsSatwnd(sources=sources, cache=False, verbose=False)
    df = ds(LIVE_TIME, ["u", "v"])

    assert list(df.columns) == ds.SCHEMA.names
    assert not df.empty
    assert set(df["variable"].unique()) == {"u", "v"}
    assert df["type"].notna().all()
    assert (df["lat"] >= -90).all() and (df["lat"] <= 90).all()
    assert (df["lon"] >= 0).all() and (df["lon"] < 360).all()
    assert (df["time"] >= LIVE_TIME - timedelta(hours=1)).all()
    assert (df["time"] <= LIVE_TIME + timedelta(hours=1)).all()
    assert (df["arrival_time"] > df["time"]).all()


@pytest.mark.live(timeout=300)
@pytest.mark.parametrize("cache", [True, False])
def test_geo_satwnd_cache(cache):
    ds = GeoObsSatwnd(
        sources=["himawari"],
        time_tolerance=timedelta(minutes=30),
        cache=cache,
        verbose=False,
    )
    cache_path = pathlib.Path(ds.cache)
    df = ds(LIVE_TIME, "u")
    assert not df.empty
    assert cache_path.is_dir() == cache
    df2 = ds(LIVE_TIME, "u")
    assert len(df2) == len(df)


# ──────────────────────────────────────────────────────────────────────────
# Mocked tests
# ──────────────────────────────────────────────────────────────────────────


@pytest.mark.timeout(30)
def test_geo_satwnd_call_mock(tmp_path, monkeypatch):
    monkeypatch.setenv("EARTH2STUDIO_DATA_CACHE", str(tmp_path))
    scan = MOCK_TIME.replace(minute=0)
    arrival = MOCK_TIME + timedelta(minutes=25)
    goes_key = (
        f"ABI-L2-DMWF/{scan:%Y/%j/%H}/OR_ABI-L2-DMWF-M6C14_G19_"
        f"s{scan:%Y%j%H%M%S}0_e{scan:%Y%j%H%M%S}0_c{scan:%Y%j%H%M%S}0.nc"
    )
    stamp = (MOCK_TIME + timedelta(minutes=40)).strftime("%Y%m%d%H%M%S")
    ddhhmm = MOCK_TIME.strftime("%d%H%M")
    hima_key = (
        "data/jp-jma-gts-to-wis2/data/core/I/X/C/N/51/RJTD/"
        f"A_IXCN51RJTD{ddhhmm}_C_RJTD_{stamp}_1.bufr"
    )
    # Same bulletin sent again: its winds are returned once
    hima_resent = hima_key.replace("_1.bufr", "_2.bufr")
    meteo_key = (
        "data/de-dwd-gts-to-wis2/data/core/I/X/V/A/01/EUMG/"
        f"A_IXVA01EUMG{ddhhmm}_C_EDZW_{stamp}_9"
    )
    far = (MOCK_TIME - timedelta(hours=6)).strftime("%d%H%M")
    listings = {
        "ABI-L2-DMWF": [(goes_key, arrival)],
        "data/jp-jma-gts-to-wis2/data/core/I/X/C/": [
            (hima_key, arrival),
            (hima_resent, arrival),
            # Outside the window: not downloaded
            (hima_key.replace(ddhhmm, far), arrival),
            # Another originator: not downloaded
            (hima_key.replace("RJTD/A_IXCN51RJTD", "XXXX/A_IXCN51XXXX"), arrival),
        ],
        "data/de-dwd-gts-to-wis2/data/core/I/X/V/": [(meteo_key, arrival)],
    }

    async def list_objects(self, bucket, prefix):
        for start, objects in listings.items():
            if prefix.startswith(start):
                return objects
        return []

    downloaded = []

    async def fetch_remote(self, task):
        path = pathlib.Path(self.local_path(task.uri))
        path.parent.mkdir(parents=True, exist_ok=True)
        downloaded.append(task.key)
        if task.goes_band is not None:
            write_goes_file(path, scan)
        else:
            tag = b"ixc" if "/I/X/C/" in task.key else b"ixv"
            path.write_bytes(b"GTS header\r\r\n" + bufr_message(tag))
        return str(path)

    obs = MOCK_TIME + timedelta(minutes=10)

    # Himawari-9 IR; Meteosat-9 WV and a GK-2A wind that has no type
    open_bufr = fake_open_bufr(
        {b"ixc": [(174, 1, True)], b"ixv": [(56, 3, False), (811, 1, True)]}, obs
    )

    monkeypatch.setattr(GeoObsSatwnd, "_list_objects", list_objects)
    monkeypatch.setattr(GeoObsSatwnd, "_fetch_remote_file", fetch_remote)
    monkeypatch.setattr(gs, "open_bufr", open_bufr)

    ds = GeoObsSatwnd(sources=["goes19", "himawari", "meteosat"], verbose=False)
    df = ds(MOCK_TIME, ["u", "v"])

    assert sorted(downloaded) == sorted([goes_key, hima_key, hima_resent, meteo_key])
    assert list(df.columns) == ds.SCHEMA.names
    # GOES: 3 good winds; Himawari: 2 with a height (re-sent once); Meteosat: 2
    # typed (the GK-2A rows of the Meteosat file are untyped and dropped)
    counts = df[df["variable"] == "u"].groupby("type").size().to_dict()
    assert counts == {245: 3, 252: 2, 254: 2}
    assert df["subset"].dropna().isin(["NC005030", "NC005044", "NC005069"]).all()

    goes = df[(df["satellite_id"] == 273)].set_index("variable")
    assert goes.loc["u", "observation"].tolist() == pytest.approx([10.0] * 3)
    assert goes.loc["v", "observation"].tolist() == pytest.approx([0.0] * 3, abs=1e-5)
    assert (goes["pres"] == 25000.0).all()
    assert (goes["lon"] == 285.0).all()
    assert (goes["time"] == pd.Timestamp(scan + timedelta(seconds=20))).all()
    assert (goes["arrival_time"] == pd.Timestamp(arrival)).all()

    hima = df[df["satellite_id"] == 174].set_index("variable")
    assert hima.loc["v", "observation"].tolist() == pytest.approx([5.0, 5.0])
    assert (hima["pres"] == 20000.0).all()
    assert (hima["height_method"] == 14).all()
    assert (hima["time"] == pd.Timestamp(obs)).all()
    quality = hima["quality_indicators"].iloc[0]
    assert [q["application"] for q in quality] == [101, 102]
    assert [q["confidence"] for q in quality] == [81.0, 85.0]

    meteo = df[df["satellite_id"] == 56]
    assert meteo["amv_quality_indicators"].iloc[0][0]["confidence"] == 90.0

    # Untyped feeds and rows
    ds = GeoObsSatwnd(sources=["meteosat", "gk2a"], include_untyped=True, verbose=False)
    df = ds(MOCK_TIME, "u", fields=["satellite_id", "type", "observation"])
    assert list(df.columns) == ["satellite_id", "type", "observation"]
    assert df[df["satellite_id"] == 811]["type"].isna().all()
    assert len(df[df["satellite_id"] == 811]) == 2


@pytest.mark.timeout(15)
def test_geo_satwnd_tolerance_mock(tmp_path, monkeypatch):
    monkeypatch.setenv("EARTH2STUDIO_DATA_CACHE", str(tmp_path))
    scan = MOCK_TIME.replace(minute=0)
    seen = []

    async def list_objects(self, bucket, prefix):
        seen.append(prefix)
        return []

    monkeypatch.setattr(GeoObsSatwnd, "_list_objects", list_objects)
    ds = GeoObsSatwnd(
        sources=["goes18"],
        time_tolerance=(timedelta(hours=-2), timedelta(0)),
        verbose=False,
    )
    df = ds(MOCK_TIME, "v")
    assert df.empty and list(df.columns) == ds.SCHEMA.names
    hours = sorted({p.split("/", 1)[1] for p in seen})
    expected = [
        f"{scan - timedelta(hours=h):%Y/%j/%H}/" for h in (3, 2, 1, 0)
    ]  # window start minus the scan slack up to the window end
    assert hours == expected
    assert {p.split("/", 1)[0] for p in seen} == set(gs.GOES_PRODUCTS)


@pytest.mark.parametrize("cache", [False, True])
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("fail", [False, True])
def test_geo_satwnd_cleanup(tmp_path, monkeypatch, cache, use_async, fail):
    monkeypatch.setenv("EARTH2STUDIO_DATA_CACHE", str(tmp_path))
    ds = GeoObsSatwnd(sources=["himawari"], cache=cache, verbose=False)
    cache_path = pathlib.Path(ds.cache)
    assert not cache_path.exists()

    async def create_tasks(windows):
        cache_path.mkdir(parents=True, exist_ok=True)
        (cache_path / "partial.bufr").write_bytes(b"data")
        if fail:
            raise ValueError("listing failed")
        return []

    monkeypatch.setattr(ds, "_create_tasks", create_tasks)

    def fetch():
        if use_async:
            return asyncio.run(ds.fetch(MOCK_TIME, "u"))
        return ds(MOCK_TIME, "u")

    if fail:
        with pytest.raises(ValueError, match="listing failed"):
            fetch()
    else:
        assert isinstance(fetch(), pd.DataFrame)
    assert cache_path.exists() == cache


@pytest.mark.timeout(15)
def test_geo_satwnd_split_fallback(tmp_path, monkeypatch):
    good, bad, vis = bufr_message(b"good"), bufr_message(b"bad"), bufr_message(b"vis")
    first, second = tmp_path / "first", tmp_path / "second"
    first.write_bytes(b"GTS header\r\r\n" + good + b"\r\r\n" + bad + b"junk")
    second.write_bytes(vis)
    assert gs.split_bufr_messages(first.read_bytes()) == [good, bad]
    obs = MOCK_TIME
    arrivals = [MOCK_TIME + timedelta(minutes=30), MOCK_TIME + timedelta(minutes=40)]
    monkeypatch.setattr(
        gs,
        "open_bufr",
        fake_open_bufr({b"good": [(174, 1, True)], b"vis": [(174, 2, True)]}, obs),
    )
    scratch = tmp_path / "split"
    # The rejected message is dropped; the other messages of both files decode
    table = gs.decode_wis2_files(
        [(str(first), arrivals[0]), (str(second), arrivals[1])], "himawari", scratch
    )
    # Two winds per message: the third has no height
    assert table.column("type").to_pylist() == [252] * 2 + [242] * 2
    assert (
        table.column("arrival_time").to_pylist()
        == [arrivals[0]] * 2 + [arrivals[1]] * 2
    )
    assert not any(scratch.iterdir())

    # An error that names no message: each message is decoded on its own
    def reject_groups(path):
        if len(gs.split_bufr_messages(pathlib.Path(path).read_bytes())) > 1:
            raise ValueError("Source BUFR message group 0..2: unsupported")
        return fake_open_bufr(
            {b"good": [(174, 1, True)], b"vis": [(174, 2, True)]}, obs
        )(path)

    monkeypatch.setattr(gs, "open_bufr", reject_groups)
    table, failed = gs.decode_bufr_messages(
        [good, bad, vis], np.zeros(3, dtype=np.int64), None, scratch
    )
    assert failed == 1 and table.num_rows == 4
    assert table.column("type").null_count == 4

    def reject(path):
        raise ValueError("unsupported")

    monkeypatch.setattr(gs, "open_bufr", reject)
    assert gs.decode_wis2_files([(str(first), obs)], None, scratch) is None
    empty = tmp_path / "empty"
    empty.write_bytes(b"no bufr here")
    assert gs.decode_wis2_files([(str(empty), obs)], None, scratch) is None


@pytest.mark.timeout(15)
def test_geo_satwnd_typing():
    saids = np.array([174.0, 174.0, 174.0, 173.0, 811.0, np.nan])
    methods = np.array([1.0, 2.0, 5.0, 3.0, 1.0, 1.0])
    assert gs._family_subsets("himawari", saids, methods) == [
        "NC005044",
        "NC005045",
        "NC005046",
        "NC005046",
        None,
        None,
    ]
    assert gs._family_subsets("meteosat", np.array([56.0, 57.0]), np.array([2, 4])) == [
        "NC005068",
        "NC005069",
    ]
    assert gs._family_subsets(None, saids, methods) == [None] * 6
    assert gs.SUBSET_REPORT_TYPE["NC005044"] == 252
    assert gs.SUBSET_REPORT_TYPE["NC005067"] == 253


@pytest.mark.timeout(15)
def test_geo_satwnd_key_parsing():
    name = "A_IXCN51RJTD020000_C_RJTD_20261202003931_235.bufr"
    assert gs.bulletin_time(name) == ("RJTD", datetime(2026, 12, 2, 0, 0))
    # Bulletin of the last day of the previous month
    name = "A_IXVA01EUMG302330_C_EDZW_20261201000040_89178550"
    assert gs.bulletin_time(name) == ("EUMG", datetime(2026, 11, 30, 23, 30))
    name = "A_IXVA01EUMG311230CCA_C_EDZW_20270101000040_1"
    assert gs.bulletin_time(name) == ("EUMG", datetime(2026, 12, 31, 12, 30))
    assert gs.bulletin_time("index.html") is None

    name = (
        "OR_ABI-L2-DMWVF-M6C08_G19_s20263380500216_e20263380509524_"
        "c20263380540250.nc"
    )
    assert gs.goes_scan(name) == ("DMWVF", 8, "G19", datetime(2026, 12, 4, 5, 0, 21))
    assert gs.goes_scan(name.replace("C08", "C13")) is None


@pytest.mark.timeout(15)
def test_geo_satwnd_exceptions():
    with pytest.raises(ValueError, match="include_untyped"):
        GeoObsSatwnd(sources=["gk2a"])
    with pytest.raises(ValueError, match="Unknown source"):
        GeoObsSatwnd(sources=["insat"])

    ds = GeoObsSatwnd(verbose=False)
    with pytest.raises(KeyError):
        ds(LIVE_TIME, "t")
    with pytest.raises(KeyError):
        ds.resolve_fields(["nonexistent"])
    with pytest.raises(ValueError):
        ds(NOW + timedelta(days=2), "u")
    with pytest.raises(ValueError, match="retention"):
        ds(NOW - timedelta(days=10), "u")

    assert ds.resolve_fields(None) is None
    assert ds.resolve_fields("lat") == ["lat"]
    assert ds.resolve_fields(ds.SCHEMA) == ds.SCHEMA.names


@pytest.mark.timeout(15)
def test_geo_satwnd_available():
    assert GeoObsSatwnd.available(LIVE_TIME)
    assert GeoObsSatwnd.available(np.datetime64(LIVE_TIME))
    assert not GeoObsSatwnd.available(datetime(2020, 1, 1))
    assert not GeoObsSatwnd.available(NOW + timedelta(days=2))


@pytest.mark.timeout(15)
def test_geo_satwnd_lexicon():
    for variable in ("u", "v"):
        key, modifier = GeoObsSatwndLexicon[variable]
        assert key == f"satwnd::{variable}"
        frame = pd.DataFrame({"observation": [1.0]})
        assert modifier(frame) is frame
    with pytest.raises(KeyError):
        GeoObsSatwndLexicon["t"]
