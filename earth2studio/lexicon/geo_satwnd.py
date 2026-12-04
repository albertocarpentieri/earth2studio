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

from collections.abc import Callable

import pandas as pd

from .base import LexiconType


class GeoObsSatwndLexicon(metaclass=LexiconType):
    """Lexicon for near-real-time geostationary atmospheric motion vectors.

    ``u``/``v`` are decomposed from the producer's wind direction and speed
    (BUFR ``0-11-001``/``0-11-002`` or the GOES-R ``wind_direction``/``wind_speed``
    NetCDF variables), already in m s-1, so the modifier is the identity.

    Note
    ----
    Additional resources:

    - https://www.star.nesdis.noaa.gov/goesr/product_land_dmw.php
    - https://community.wmo.int/en/activity-areas/wis/wis2-implementation
    """

    VOCAB: dict[str, str] = {
        "u": "satwnd::u",
        "v": "satwnd::v",
    }

    @classmethod
    def get_item(cls, val: str) -> tuple[str, Callable[[pd.DataFrame], pd.DataFrame]]:
        """Get an item from the geostationary wind vocabulary.

        Parameters
        ----------
        val : str
            Variable id (``"u"`` or ``"v"``).

        Returns
        -------
        tuple[str, Callable]
            Source key and an identity modifier.
        """

        def modifier(frame: pd.DataFrame) -> pd.DataFrame:
            return frame

        return cls.VOCAB[val], modifier
