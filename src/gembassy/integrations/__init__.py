# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Local device integrations for Gembassy."""

from __future__ import annotations

from gembassy.integrations.hue import (
    DEFAULT_OFFICE_LIGHTS,
    PhilipsHueBridge,
    actuate_lights,
    get_hue_bridge,
    reset_hue_bridge,
    resolve_target_light_names,
)

__all__ = [
    "DEFAULT_OFFICE_LIGHTS",
    "PhilipsHueBridge",
    "actuate_lights",
    "get_hue_bridge",
    "reset_hue_bridge",
    "resolve_target_light_names",
]
