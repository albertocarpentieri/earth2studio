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

"""Low-latency GPS radio occultation from WIS2 and NOAA's GTS gateway.

Both sources decode WMO BUFR template 3-10-026 into the GPS-RO rows of the NCEP
decoder (:func:`earth2studio.data.utils_ncep.decode_gpsro`), so the profiles carry
the conventions of :class:`NomadsGDASObsConv` and :class:`NNJAObsConv`.
"""

from __future__ import annotations

import copy
import tempfile
import warnings
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import aiohttp
import numpy as np
import pandas as pd
import pyarrow as pa

from earth2studio.data.noaa_gts import NOAAGTSObsConv
from earth2studio.data.utils_bufr import default_decode_threads, earth2bufr
from earth2studio.data.utils_ncep import (
    NCEP_CONVENTIONAL_PUBLIC_SCHEMA,
    _conv_stream_schema,
    _gpsro_batch,
    resolve_output_schema,
)
from earth2studio.data.wis2 import _WIS2Base
from earth2studio.lexicon.wis2_gpsro import WIS2ObsGPSROLexicon
from earth2studio.utils.type import TimeArray, TimeTolerance, VariableArray

# ──────────────────────────────────────────────────────────────────────────
# Decoding
# ──────────────────────────────────────────────────────────────────────────

_TEMPLATE = 310026
# Template 3-10-026 descriptors -> the NCEP GPS-RO dump mnemonics of the same
# descriptors, so the NCEP decoding (level selection, heights, ids) is reused as is
_TOP_LEVEL = {
    "B001007": "SAID",
    "B001050": "PTID",
    "B033039": "QFRO",
    "B010035": "ELRC",
    "B010036": "GEODU",
    "B005001": "CLATH",
    "B006001": "CLONH",
    "B004001": "YEAR",
    "B004002": "MNTH",
    "B004003": "DAYS",
    "B004004": "HOUR",
    "B004005": "MINU",
    "B004006": "SECO",
    "B033007": "PCCF",
}
_NESTED = {
    "B005001": "CLATH",
    "B006001": "CLONH",
    "B005021": "BEARAZ",
    "B031001": "DRF8BIT",
    "B033007": "PCCF",
    "B002121": "MEFR",
    "B007040": "IMPP",
    "B015037": "BNDA",
    "B008023": "FOST",
    "B007007": "HEIT",
    "B015036": "ARFR",
}
_EMPTY_LEVELS = pa.list_(
    pa.struct(
        [
            pa.field("CLATH", pa.float64()),
            pa.field("CLONH", pa.float64()),
            pa.field(
                "DRF8BIT",
                pa.list_(
                    pa.struct(
                        [
                            pa.field("MEFR", pa.float64()),
                            pa.field("IMPP", pa.float64()),
                            pa.field("BNDA", pa.float64()),
                        ]
                    )
                ),
            ),
        ]
    )
)
_EMPTY_REFRACTIVITY = pa.list_(
    pa.struct([pa.field("HEIT", pa.float64()), pa.field("ARFR", pa.float64())])
)
_VARIABLES = ("gps", "gps_refractivity")
_ROW_COLUMNS = (
    "time",
    "elev",
    "type",
    "class",
    "lat",
    "lon",
    "station",
    "radius_curvature",
    "geoid_undulation",
    *(f"{kind}_{v}" for v in _VARIABLES for kind in ("observation", "quality")),
)
_ALL_TIMES = (np.iinfo(np.int64).min, np.iinfo(np.int64).max)


def _rename(array: pa.Array) -> pa.Array:
    """Rename the struct fields of a replication to NCEP mnemonics, recursively."""
    if pa.types.is_list(array.type):
        return pa.ListArray.from_arrays(
            array.offsets, _rename(array.values), mask=array.is_null()
        )
    if pa.types.is_struct(array.type):
        names = [_NESTED.get(f.name, f.name) for f in array.type]
        children = [_rename(array.field(i)) for i in range(array.type.num_fields)]
        return pa.StructArray.from_arrays(
            children, names=names, mask=array.is_null() if array.null_count else None
        )
    return array


def _ncep_batch(batch: pa.RecordBatch) -> pa.RecordBatch:
    """A template 3-10-026 batch under the NCEP GPS-RO mnemonics.

    Top-level elements are read from their first occurrence (the occultation's
    reference point, time and overall confidence); the first 0-31-002 replication
    (bending angle per level) becomes ``DRF16BIT`` and the second (refractivity per
    height) ``DRF16BIT_2``. A third (retrieved temperature/humidity) is not read.
    """
    names = batch.schema.names
    columns: dict[str, pa.Array] = {}
    for index, name in enumerate(names):
        target = _TOP_LEVEL.get(name)
        if target is not None and target not in columns:
            columns[target] = batch.column(index)
    missing = {"SAID", "ELRC", "CLATH", "CLONH", "YEAR"} - set(columns)
    if missing:
        raise ValueError(f"template 3-10-026 batch lacks {sorted(missing)}")
    replications = [i for i, n in enumerate(names) if n.startswith("B031002")]
    n = batch.num_rows
    columns["DRF16BIT"] = (
        _rename(batch.column(replications[0]))
        if replications
        else pa.array([[]] * n, type=_EMPTY_LEVELS)
    )
    columns["DRF16BIT_2"] = (
        _rename(batch.column(replications[1]))
        if len(replications) > 1
        else pa.array([[]] * n, type=_EMPTY_REFRACTIVITY)
    )
    for name in ("_source_message_index", "_source_subset_index"):
        columns[name] = batch.column(name)
    return pa.RecordBatch.from_pydict(columns)


def gpsro_rows(batch: pa.RecordBatch) -> list[dict[str, Any]]:
    """Wide GPS-RO rows of a decoded template 3-10-026 batch.

    One row per bending-angle level (``observation_gps``, the level's last
    ionosphere-corrected value, else its last value, at ``elev`` = impact parameter
    minus the local radius of curvature) and one per refractivity level
    (``observation_gps_refractivity`` at its geometric height), exactly as
    :func:`earth2studio.data.utils_ncep.decode_gpsro` decodes the NCEP dump. Each
    row also carries ``report_time`` (the occultation time, used for time windows)
    and ``cycle_time`` (the GDAS cycle whose window ``(cycle - 3 h, cycle + 3 h]``
    holds the occultation).

    Parameters
    ----------
    batch : pa.RecordBatch
        Batch decoded by earth2bufr with ``fixed_replication="structural"``

    Returns
    -------
    list[dict[str, Any]]
        Rows
    """
    table = _gpsro_batch(_ncep_batch(batch), _VARIABLES, _ALL_TIMES)
    if table is None or not table.num_rows:
        return []
    stamp = pd.DatetimeIndex(table.column("time").to_numpy())
    cycle = (stamp - pd.Timedelta(hours=3)).ceil("6h")
    table = table.select(list(_ROW_COLUMNS))
    table = table.append_column("report_time", table.column("time")).append_column(
        "cycle_time", pa.array(cycle.to_numpy().astype("datetime64[ns]"))
    )
    rows = table.to_pylist()
    for row in rows:
        # Dictionary-encoded columns come back as plain values
        row["class"] = "GPSRO"
    return rows


def decode_gpsro_bufr(path: str | Path) -> list[dict[str, Any]]:
    """Decode the radio occultations (template 3-10-026) of a BUFR file into rows.

    Messages are decoded one at a time; other templates are skipped, and a message
    earth2bufr cannot decode warns (``RuntimeWarning``) and is skipped. File
    errors raise.

    Parameters
    ----------
    path : str | Path
        Local BUFR file, with or without GTS envelopes

    Returns
    -------
    list[dict[str, Any]]
        Rows of :func:`gpsro_rows`
    """
    default_decode_threads()
    messages = earth2bufr.get_metadata(path).messages
    if not messages:
        raise ValueError(f"No BUFR messages in {path}")
    rows: list[dict[str, Any]] = []
    with open(path, "rb") as stream:
        for message in messages:
            context = f"{path}, message {message.source_message_index}"
            try:
                descriptors = {int(d.replace("-", "")) for d in message.descriptors}
                if _TEMPLATE not in descriptors:
                    continue
                with tempfile.TemporaryDirectory() as directory:
                    selected = Path(directory) / "message.bufr"
                    stream.seek(message.offset)
                    selected.write_bytes(stream.read(message.size_bytes))
                    with earth2bufr.open_bufr(selected, strict=False) as bufr:
                        for batch in bufr.iter_batches(fixed_replication="structural"):
                            rows.extend(gpsro_rows(batch))
            except (ValueError, TypeError, OverflowError, RuntimeError) as exc:
                warnings.warn(f"{context}: {exc}", RuntimeWarning, stacklevel=2)
    return rows


def _first_copies(frame: pd.DataFrame, availability: str) -> pd.DataFrame:
    """Each occultation (``station``, ``time``) from its earliest available copy."""
    if frame.empty or availability not in frame.columns:
        return frame
    copies = (
        frame[["station", "time", availability]]
        .drop_duplicates()
        .sort_values(availability, kind="stable")
        .drop_duplicates(["station", "time"])
    )
    keep = frame.merge(copies, how="left", indicator=True)["_merge"] == "both"
    return frame[keep.to_numpy()].reset_index(drop=True)


# ──────────────────────────────────────────────────────────────────────────
# WIS2 (extends the WIS2 source family)
# ──────────────────────────────────────────────────────────────────────────

_PUBLICATION_FIELD = pa.field(
    "publication_time",
    pa.timestamp("ns"),
    nullable=True,
    metadata={
        "description": (
            "WIS2 notification publication time (pubtime, UTC) of the file the "
            "occultation was decoded from"
        )
    },
)
_SPACE = "data/core/weather/space-based-observations"
# Topics of the radio occultation feeds, below the ``cache/a/wis2`` or
# ``origin/a/wis2`` root
WIS2_GPSRO_TOPICS = (
    # GTS IUT bulletins relayed by JMA: COSMIC-2 (KWBC), PAZ and other missions
    # processed by UCAR (KWNO), KOMPSAT-5 (KNES), FY-3 GNOS (BAWX)
    "jp-jma-gts-to-wis2/data/core/I/U/T",
    # EUMETSAT: Metop-B/C GRAS, Metop-SG-A1 RO and Spire (EUMETSAT processing)
    f"int-eumetsat/{_SPACE}/metop-b/gras",
    f"int-eumetsat/{_SPACE}/metop-c/gras",
    f"int-eumetsat/{_SPACE}/metop-sga1/ro",
    f"int-eumetsat/{_SPACE}/lemur-2/stratos",
    # CMA FY-3E GNOS-2, also relayed by JMA as BAWX bulletins
    f"cn-cma/{_SPACE}/fy-3e/gnos-2",
)
_RO_SEGMENTS = ("gras", "ro", "stratos", "gnos-2")


class WIS2ObsGPSRO(_WIS2Base):
    """GPS radio occultation (bending angle, refractivity) published through WIS2.

    Retrieves the GNSS radio occultation profiles exchanged in near real time on the
    WMO Information System, BUFR template 3-10-026, from the topics of
    :data:`WIS2_GPSRO_TOPICS`: COSMIC-2, PAZ, KOMPSAT-5 and FY-3 GNOS GTS bulletins
    relayed by JMA, EUMETSAT's Metop-B/C GRAS, Metop-SG-A1 and Spire bending angles,
    and CMA's FY-3E GNOS-2. Discovery uses the WIS2 Global Replay service hosted by
    Environment and Climate Change Canada, as the other WIS2 sources; payloads are
    read from the WIS2 global cache by default (EUMETSAT's origin links require a
    Data Store account).

    Rows follow :class:`NomadsGDASObsConv` GPS-RO decoding: one ``gps`` row per
    bending-angle level (rad; the level's last ionosphere-corrected value, else its
    last value) with ``elev`` the impact parameter minus the local radius of
    curvature, one ``gps_refractivity`` row per refractivity level (N units) with
    ``elev`` its geometric height, ``type`` the receiver satellite identifier
    (0-01-007), ``station`` the satellite and transmitter (0-01-050) identifiers,
    ``quality_<var>`` the QFRO flags (0-33-039, not a 0-15 quality mark) and
    ``cycle_time`` the GDAS cycle whose window holds the occultation.
    ``publication_time`` is the WIS2 publication time of the file, so a case can be
    cut at any data cutoff with ``search_tolerance``. EUMETSAT's bending-angle
    products carry no refractivity profile. An occultation published more than once
    (several feeds or global caches) is returned once, from its earliest
    publication. No quality control is applied.

    Parameters
    ----------
    time_tolerance : TimeTolerance, optional
        Observation-time offsets from the requested time, default (-30 minutes, 0).
        A timedelta gives symmetric bounds; a pair gives (lower, upper) offsets.
        Whole profiles are kept, selected by their occultation time.
    layout : {"wide", "long"}, optional
        Output layout, default "wide", the GPS-RO stream of HealDAv2, with
        observation/quality columns per variable.
    topics : Sequence[str] | None, optional
        Topic prefixes to search. None (default) searches the global cache copies
        of :data:`WIS2_GPSRO_TOPICS` (``cache/a/wis2/<topic>``); pass
        ``origin/a/wis2/<topic>`` prefixes to read from the publishers instead.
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
        Independent publication-time offsets, default (-30 minutes, +3 hours):
        occultations are published 20 minutes to a few hours after observation.
        Future bounds are capped at now, so ``(time_tolerance[0], h)`` gives the data
        available ``h`` after the requested time.

    Warning
    -------
    The global cache keeps a few days of data. A (-3 h, +3 h) window holds about
    2,200 occultations; with every cache copy and non-RO bulletin of the JMA
    gateway topic, fetching it reads a few thousand files (about 10 minutes cold).

    Note
    ----
    WMO core data, free and unrestricted under the WMO Unified Data Policy
    (Resolution 1 (Cg-Ext(2021))); credit the producers (UCAR/NOAA, EUMETSAT, CMA,
    JMA, KMA, Spire).

    - https://wmo-im.github.io/wis2-guide/
    - https://library.wmo.int/idurl/4/35625 (BUFR template 3-10-026)

    Badges
    ------
    region:global dataclass:observation product:temp product:atmos product:sat provider:eumetsat
    """

    SOURCE_ID = "earth2studio.data.WIS2ObsGPSRO"
    SCHEMA = NCEP_CONVENTIONAL_PUBLIC_SCHEMA.append(_PUBLICATION_FIELD)
    LEXICON = WIS2ObsGPSROLexicon
    lexicon = WIS2ObsGPSROLexicon

    def __init__(
        self,
        time_tolerance: TimeTolerance = (
            np.timedelta64(-30, "m"),
            np.timedelta64(0, "m"),
        ),
        layout: Literal["wide", "long"] = "wide",
        topics: Sequence[str] | None = None,
        cache: bool = True,
        verbose: bool = True,
        async_workers: int = 16,
        async_timeout: float = 600,
        retries: int = 3,
        errors: Literal["warn", "raise"] = "warn",
        search_tolerance: TimeTolerance = (
            np.timedelta64(-30, "m"),
            np.timedelta64(3, "h"),
        ),
    ) -> None:
        if topics is None:
            topics = tuple(f"cache/a/wis2/{t}" for t in WIS2_GPSRO_TOPICS)
        elif isinstance(topics, str):
            topics = (topics,)
        if not topics:
            raise ValueError("topics must not be empty")
        super().__init__(
            time_tolerance=time_tolerance,
            layout=layout,
            topic=topics[0],
            cache=cache,
            verbose=verbose,
            async_workers=async_workers,
            async_timeout=async_timeout,
            retries=retries,
            errors=errors,
            search_tolerance=search_tolerance,
        )
        for topic in topics:
            if not isinstance(topic, str) or not topic.strip():
                raise ValueError("topics must be nonempty prefixes")
        self.topics = tuple(topics)

    def __call__(
        self,
        time: datetime | list[datetime] | TimeArray,
        variable: str | list[str] | VariableArray,
        fields: str | list[str] | pa.Schema | None = None,
    ) -> pd.DataFrame:
        """Fetch synchronously; arguments and output match :meth:`fetch`."""
        return super().__call__(time, variable, fields)

    async def fetch(
        self,
        time: datetime | list[datetime] | TimeArray,
        variable: str | list[str] | VariableArray,
        fields: str | list[str] | pa.Schema | None = None,
    ) -> pd.DataFrame:
        """Fetch Arrow-backed GPS radio occultation observations.

        Parameters
        ----------
        time : datetime | list[datetime] | TimeArray
            Requested times. Naive datetimes are UTC.
        variable : str | list[str] | VariableArray
            Distinct variables from ``gps``, ``gps_refractivity``.
        fields : str | list[str] | pa.Schema | None, optional
            Validated output projection, default all fields for the layout.

        Returns
        -------
        pd.DataFrame
            GPS-RO observations, with ``attrs["source"]`` identifying the source.
        """
        return await super().fetch(time, variable, fields)

    async def _fetch(self, time: Any, variable: Any, fields: Any) -> pd.DataFrame:
        variables = list(np.atleast_1d(variable))
        for v in variables:
            if v not in self.LEXICON.VOCAB:
                raise KeyError(v)
        full = self.SCHEMA if self._layout == "long" else self._wide_schema(variables)
        output = resolve_output_schema(full, fields, class_name=type(self).__name__)
        frame = await super()._fetch(time, variable, None)
        frame = _first_copies(frame, "publication_time")
        frame = frame.sort_values(["time", "station"], kind="stable")
        result = frame[output.names].reset_index(drop=True)
        result.attrs = frame.attrs
        return result

    def _wide_schema(self, variables: list[str]) -> pa.Schema:
        """GPS-RO wide schema of ``variables`` with ``publication_time``."""
        return _conv_stream_schema(variables, type(self).__name__).append(
            _PUBLICATION_FIELD
        )

    async def _records(
        self, client: aiohttp.ClientSession, lower: pd.Timestamp, upper: pd.Timestamp
    ) -> list[dict[str, Any]]:
        """Page the publication interval of every topic prefix."""
        records: list[dict[str, Any]] = []
        for topic in self.topics:
            scoped = copy.copy(self)
            scoped.topic = topic
            records += await _WIS2Base._records(scoped, client, lower, upper)
        return records

    @classmethod
    def _accept_notice(cls, notice: dict[str, Any]) -> bool:
        """Select radio occultation notifications."""
        props = notice["properties"]
        segments = props.get("topic", "").lower().split("/")
        heading = props.get("gts", {}).get("ttaaii", "")
        return (
            any(s in segments for s in _RO_SEGMENTS)
            or "/i/u/t/" in props.get("topic", "").lower()
            or heading.startswith("IUT")
        )

    @classmethod
    def _decode(cls, path: str) -> list[dict[str, Any]]:
        """Decode radio occultation messages only."""
        return decode_gpsro_bufr(path)


# ──────────────────────────────────────────────────────────────────────────
# NOAA GTS gateway (extends NOAAGTSObsConv)
# ──────────────────────────────────────────────────────────────────────────

_RECEIPT_FIELD = pa.field(
    "receipt_time",
    pa.timestamp("ns"),
    nullable=True,
    metadata={
        "description": (
            "NOAA WIS2 node receipt time (UTC) of the bulletin the occultation was "
            "decoded from"
        )
    },
)
# GTS originators of radio occultation bulletins on NOAA's gateway that the WIS2
# global cache does not relay: ROM SAF/DMI (EKMI: Spire and others), UCAR
# commercial RO (KWSP: PlanetiQ, Spire) and DWD/GFZ (EDZW: GRACE-FO, TerraSAR-X)
NOAA_GTS_GPSRO_ORIGINATORS = ("EKMI", "KWSP", "EDZW")
_GTS_AREAS = "ABCDEFGHIJKL"


class NOAAGTSObsGPSRO(NOAAGTSObsConv):
    """GPS radio occultation (bending angle, refractivity) from NOAA's GTS gateway.

    Reads the GTS radio occultation bulletins (``IUT``, BUFR template 3-10-026) of
    NOAA's international incoming GTS index. By default only the originators the
    WIS2 global cache does not relay (:data:`NOAA_GTS_GPSRO_ORIGINATORS`): Spire and
    other missions processed by the ROM SAF (EKMI), commercial occultations
    processed by UCAR (KWSP: PlanetiQ, Spire) and GRACE-FO/TerraSAR-X processed by
    DWD/GFZ (EDZW), so the frame complements :class:`WIS2ObsGPSRO` without
    duplicates. Rows follow :class:`WIS2ObsGPSRO` and :class:`NomadsGDASObsConv`;
    ``receipt_time`` is the bulletin's receipt time at NOAA. A bulletin received
    more than once (``RRx`` retransmissions) is returned once, from its earliest
    receipt.

    Parameters
    ----------
    time_tolerance : TimeTolerance, optional
        Occultation-time window, default +/-10 minutes. Retains whole profiles.
    receipt_tolerance : TimeTolerance, optional
        Receipt search extension, default (-3 hours, +24 hours).
    as_of : datetime, optional
        Receipt cutoff in UTC. Defaults to the start of each fetch.
    originators : Sequence[str] | None, optional
        GTS originators (CCCC) to read, default
        :data:`NOAA_GTS_GPSRO_ORIGINATORS`; None reads every IUT bulletin
        (COSMIC-2, FY-3, PAZ too, duplicating :class:`WIS2ObsGPSRO`).
    layout : {"long", "wide"}, optional
        GDAS-compatible layout, default "wide".
    cache : bool, optional
        Retain downloaded bulletins in the Earth2Studio cache, default True.
    async_workers : int, optional
        Maximum concurrent downloads, default 16.
    decode_workers : int, optional
        Decoder workers, default 1 (a worker thread); larger values use processes.
    errors : {"warn", "raise"}, optional
        Invalid bulletin handling, default "warn". Index failures always raise.
    max_pages : int, optional
        Page limit per index query, default 10000. Exceeding it raises.
    verbose : bool, optional
        Log returned row counts, default True.
    async_timeout : float, optional
        Fetch cancellation deadline in seconds, default 600.
    retries : int, optional
        Retries for index and payload requests, default 3.
    index_timeout : float, optional
        Per-request index timeout in seconds, default 180.

    Note
    ----
    - https://wis2node.globaldata.nws.noaa.gov/collections/gtsdata
    - https://library.wmo.int/idurl/4/35625 (BUFR template 3-10-026)

    Warning
    -------
    A rolling incoming feed (about two weeks), not a quality-controlled archive.

    Badges
    ------
    region:global dataclass:observation product:temp product:atmos product:sat provider:noaa
    """

    SOURCE_ID = "earth2studio.data.NOAAGTSObsGPSRO"
    SCHEMA = NCEP_CONVENTIONAL_PUBLIC_SCHEMA.append(_RECEIPT_FIELD)
    LEXICON = WIS2ObsGPSROLexicon
    lexicon = WIS2ObsGPSROLexicon
    _SORT_COLUMNS = ["time", "station", "elev"]

    def __init__(
        self,
        time_tolerance: TimeTolerance = np.timedelta64(10, "m"),
        receipt_tolerance: TimeTolerance = (
            np.timedelta64(-3, "h"),
            np.timedelta64(24, "h"),
        ),
        as_of: datetime | None = None,
        originators: Sequence[str] | None = NOAA_GTS_GPSRO_ORIGINATORS,
        layout: Literal["long", "wide"] = "wide",
        cache: bool = True,
        errors: Literal["warn", "raise"] = "warn",
        max_pages: int = 10000,
        verbose: bool = True,
        async_workers: int | None = None,
        decode_workers: int = 1,
        async_timeout: float = 600,
        retries: int = 3,
        index_timeout: float = 180,
    ) -> None:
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
            decode_workers=decode_workers,
            async_timeout=async_timeout,
            retries=retries,
            index_timeout=index_timeout,
        )
        if originators is not None:
            originators = tuple(originators)
            if not originators or any(
                not isinstance(c, str) or len(c) != 4 or not c.isalpha()
                for c in originators
            ):
                raise ValueError("originators must be four-letter CCCC codes")
        self.originators = originators

    def __call__(
        self,
        time: datetime | list[datetime] | TimeArray,
        variable: str | list[str] | VariableArray,
        fields: str | list[str] | pa.Schema | None = None,
    ) -> pd.DataFrame:
        """Fetch observations synchronously.

        Parameters
        ----------
        time : datetime | list[datetime] | TimeArray
            UTC occultation times; naive datetimes are interpreted as UTC.
        variable : str | list[str] | VariableArray
            Variables from ``gps``, ``gps_refractivity``.
        fields : str | list[str] | pa.Schema | None, optional
            Output projection, default all schema fields.

        Returns
        -------
        pd.DataFrame
            Arrow-backed GPS-RO observations.
        """
        return super().__call__(time, variable, fields)

    async def fetch(
        self,
        time: datetime | list[datetime] | TimeArray,
        variable: str | list[str] | VariableArray,
        fields: str | list[str] | pa.Schema | None = None,
    ) -> pd.DataFrame:
        """Fetch observations asynchronously.

        Parameters
        ----------
        time : datetime | list[datetime] | TimeArray
            UTC occultation times; whole profiles are selected by occultation time.
        variable : str | list[str] | VariableArray
            Variables from ``gps``, ``gps_refractivity``.
        fields : str | list[str] | pa.Schema | None, optional
            Output projection, default all schema fields.

        Returns
        -------
        pd.DataFrame
            Arrow-backed GPS-RO observations.
        """
        return await super().fetch(time, variable, fields)

    def _wide_schema(self, variables: list[str]) -> pa.Schema:
        """GPS-RO wide schema of ``variables`` with ``receipt_time``."""
        return _conv_stream_schema(variables, type(self).__name__).append(
            _RECEIPT_FIELD
        )

    def _index_filters(self) -> list[dict[str, str]]:
        """IUT bulletins of every area, per originator when selected."""
        filters = [{"t1t2": "IU", "a1a2": f"T{area}"} for area in _GTS_AREAS]
        if self.originators is None:
            return filters
        return [{**f, "cccc": cccc} for f in filters for cccc in self.originators]

    def _assemble(
        self,
        pieces: list[Any],
        variables: list[str],
        schema: pa.Schema,
        output: pa.Schema,
    ) -> pd.DataFrame:
        full = self.SCHEMA if self._layout == "long" else schema
        frame = super()._assemble(pieces, variables, schema, full)
        frame = _first_copies(frame, "receipt_time")
        result = frame[output.names].reset_index(drop=True)
        result.attrs = frame.attrs
        return result

    def _decode(self, path: str | Path) -> list[dict[str, Any]]:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            rows = decode_gpsro_bufr(path)
        for warning in caught:
            self._failure(str(warning.message), ValueError(str(warning.message)))
        return rows
