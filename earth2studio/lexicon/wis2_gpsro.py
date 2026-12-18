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


class WIS2ObsGPSROLexicon(metaclass=LexiconType):
    """GPS radio occultation variables of WMO BUFR template 3-10-026.

    Keys are the BUFR Table B descriptor of the value, the same descriptors the NCEP
    GPS-RO dump carries (see :class:`~earth2studio.lexicon.NNJAObsConvLexicon`):

    - ``gps``: bending angle (0-15-037, rad) at the impact parameter of each level,
      the ionosphere-corrected value where the level has one
    - ``gps_refractivity``: atmospheric refractivity (0-15-036, N units) at the
      geometric height (0-07-007) of each level, when the producer sends the
      refractivity profile

    The values are in SI units as decoded, so the modifier is the identity.

    Note
    ----
    WMO BUFR template 3-10-026 (satellite radio occultation data):
    https://library.wmo.int/idurl/4/35625
    """

    VOCAB = {
        "gps": "gpsro::15037",
        "gps_refractivity": "gpsro::15036",
    }

    @classmethod
    def get_item(cls, val: str) -> tuple[str, Callable]:
        """Return the source key and identity modifier of a variable."""

        def modifier(frame: pd.DataFrame) -> pd.DataFrame:
            return frame

        return cls.VOCAB[val], modifier
