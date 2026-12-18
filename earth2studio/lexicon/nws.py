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


def _identity(x: pd.DataFrame) -> pd.DataFrame:
    return x


class NWSMetarLexicon(metaclass=LexiconType):
    """NOAA/NWS METAR lexicon for surface observations.

    Maps Earth2Studio variable names to the METAR groups each observation is
    derived from. The variables and units are the NNJA conventional labels of
    :class:`NNJAObsConvLexicon` so METAR rows can be used alongside PrepBUFR
    surface rows. The source returns Earth2Studio units (the modifiers are the
    identity):

    - ``t``: dry-bulb temperature from the group ``TT/TdTd``, refined by the
      ``Tsnnnsnnn`` remark when present → Kelvin
    - ``q``: specific humidity from the dew point at the station pressure (NCEP
      Tetens constants) → kg kg-1
    - ``pres``: station pressure from the altimeter setting (``Annnn`` or
      ``Qnnnn``) and the station elevation, or from the ``SLPnnn`` remark when
      there is no altimeter group → Pa
    - ``u``, ``v``: wind group ``dddff(Gff)KT|MPS|KMH`` → m s-1

    Note
    ----
    Additional resources:

    - https://www.weather.gov/media/wrh/mesowest/metar_decode_key.pdf
    - https://www.icams-portal.gov/resources/ofcm/fmh/FMH1/fmh1_2019.pdf
    """

    VOCAB: dict[str, str] = {
        "u": "wind::u",
        "v": "wind::v",
        "q": "dewpoint",
        "t": "temperature",
        "pres": "altimeter",
    }

    @classmethod
    def get_item(cls, val: str) -> tuple[str, Callable[..., pd.DataFrame]]:
        """Get an item from the NWS METAR vocabulary.

        Parameters
        ----------
        val : str
            Earth2Studio variable id.

        Returns
        -------
        tuple[str, Callable]
            - METAR group the variable is derived from.
            - The identity modifier; the source returns Earth2Studio units.
        """
        return cls.VOCAB[val], _identity
