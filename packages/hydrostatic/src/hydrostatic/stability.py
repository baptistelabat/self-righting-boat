# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Does a boat right itself? Where it rests, and its righting arm all round.

The righting arm curve follows the boat as it heels. That is not enough: upside
down a boat can have several stable trims, and right itself from one but not from
another. A boat rests where its potential energy, the height of its center of
gravity above its center of buoyancy, is least among all attitudes nearby, heel
and trim together: it is self-righting if the only such place is upright.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Optional

import numpy as np
from numpy.typing import ArrayLike
from scipy.ndimage import minimum_filter
from scipy.optimize import minimize

from hydrostatic.flotation import (
    Array,
    Attitude,
    Body,
    Flotation,
    find_draft,
    float_at_heel,
    righting_arm_curve,
)

# From upright all round and back.
HEELS_DEG = np.arange(1, 360, 2)
# A boat that settles tilted by no more than this is upright: it can have a small
# list or trim, if loaded to one side or slightly unstable when level [°].
UPRIGHT_LIMIT_DEG = 30.0
# Step of the map of energies [°]: a resting place is missed only if the boat is
# drawn to it from less than about this.
MAP_STEP_DEG = 10.0
# Hollows are looked for this near upside down as well [°].
NEARLY_OVER_DEG = 1.0
# Resting places are found to this gradient of the energy's height, relative to
# the boat's length: far less than a righting arm that matters.
REST_TOLERANCE = 1e-6
# Precision of the spare height of the center of gravity, relative to the same.
SPARE_TOLERANCE = 1e-3


def signed_degrees(heel_deg: float) -> float:
    """A heel within ]-180°, 180°]."""
    return 180 - (180 - heel_deg) % 360


@dataclass(frozen=True)
class Rest:
    """An attitude where a boat stays when left alone.

    Attributes:
        up: upwards, seen from the boat
    """

    up: Array

    @property
    def heel_deg(self) -> float:
        """Heel, within ]-180°, 180°]."""
        return signed_degrees(float(np.rad2deg(np.arctan2(self.up[1], self.up[2]))))

    @property
    def trim_deg(self) -> float:
        """Trim, positive bow up."""
        return float(np.rad2deg(np.arcsin(np.clip(self.up[0], -1, 1))))

    @property
    def is_upright(self) -> bool:
        """Whether the boat is the right way up, or nearly."""
        return float(self.up[2]) >= np.cos(np.deg2rad(UPRIGHT_LIMIT_DEG))


@dataclass(frozen=True)
class EnergyMap:
    """Energy of a boat in all attitudes.

    Attributes:
        body: what floats
        displacement: mass over density of water [m³]
        center_of_gravity: in the boat's axes [m]
    """

    body: Body
    displacement: float
    center_of_gravity: Array

    def buoyancy(self, up: Array, guess: Optional[float] = None) -> tuple[Array, float]:
        """Center of buoyancy [m], and draft, at an attitude."""
        draft = find_draft(self.body, up, self.displacement, guess)
        immersion = self.body.immersion(up, draft)
        return immersion.moment / immersion.volume, draft

    @cached_property
    def _map(self) -> tuple[Array, Array]:
        """Attitudes (heel, trim, xyz) all round, and centers of buoyancy there.

        Neither depends on the center of gravity.
        """
        heels = np.deg2rad(np.arange(0, 360, MAP_STEP_DEG))
        trims = np.deg2rad(np.arange(-90 + MAP_STEP_DEG / 2, 90, MAP_STEP_DEG))
        ups = np.array(
            [[Attitude.from_angles(heel, trim).up for trim in trims] for heel in heels]
        )
        centers = np.empty_like(ups)
        for along, found in zip(ups, centers):
            draft = None
            for index, up in enumerate(along):
                found[index], draft = self.buoyancy(up, draft)
        return ups, centers

    def rests(self, raised: float = 0.0) -> list[Rest]:
        """Every attitude where the boat stays, upright first.

        Args:
            raised: how much higher the center of gravity is than it is [m]
        """
        gravity = self.center_of_gravity + [0, 0, raised]
        length = float(np.ptp(self.body.extent(np.array([1.0, 0.0, 0.0]))))

        def energy(vector: Array) -> tuple[float, Array]:
            norm = np.linalg.norm(vector)
            up = vector / norm
            offset = gravity - self.buoyancy(up)[0]
            height = offset @ up
            # Moving the water plane costs nothing at equilibrium: only the
            # part across "up" of the offset is left. Nothing depends on the
            # vector's norm: hold it near 1, or steps and gradients lose meaning.
            stretch = norm**2 - 1
            return (
                float(height / length + stretch**2 / 4),
                (offset - height * up) / norm / length + stretch * vector,
            )

        ups, centers = self._map
        heights = np.einsum("htk,htk->ht", gravity - centers, ups)
        lowest = minimum_filter(heights, size=3, mode=("wrap", "nearest"))
        starts = list(ups[heights == lowest])
        # Boats alike on both sides can rest exactly upside down, in a hollow
        # narrower than the map's step. Starting at 180° would stay there anyway.
        over = len(ups) // 2
        along = minimum_filter(heights[over], size=3, mode="nearest")
        starts += [
            Attitude.from_angles(np.deg2rad(180 - NEARLY_OVER_DEG), np.arcsin(up[0])).up
            for up in ups[over][heights[over] == along]
        ]
        rests: list[Rest] = []
        for start in starts:
            end = minimize(energy, start, jac=True, tol=REST_TOLERANCE).x
            up = end / np.linalg.norm(end)
            # Two descents to the same place stop close to one another.
            near = np.cos(np.deg2rad(MAP_STEP_DEG / 2))
            if not any(rest.up @ up > near for rest in rests):
                rests.append(Rest(up))
        return sorted(rests, key=lambda rest: -rest.up[2])

    def spare_height(self) -> float:
        """How much higher the center of gravity could be for the boat to right
        itself still; negative, how much too high it is [m]."""
        size = max(np.ptp(self.body.extent(axis)) for axis in np.eye(3))
        # No boat can do with a center of gravity its own size higher, and all
        # right themselves if it is as much lower.
        low, high = -size, size
        while high - low > SPARE_TOLERANCE * size:
            middle = (low + high) / 2
            if all(rest.is_upright for rest in self.rests(middle)):
                low = middle
            else:
                high = middle
        return float(low)


@dataclass(frozen=True)
class Stability:
    """How a boat floats at every heel, and where it rests.

    Attributes:
        upright: at zero heel
        curve: at each of ``HEELS_DEG``
        rests: every attitude where the boat stays
        spare_height: how much higher its center of gravity could be for it to
            right itself still; negative, how much too high it is [m]
        volume: of the whole boat, to the top [m³]
    """

    upright: Flotation
    curve: Sequence[Flotation]
    rests: Sequence[Rest]
    spare_height: float
    volume: float

    @classmethod
    def of(
        cls, body: Body, displacement: float, center_of_gravity: ArrayLike
    ) -> "Stability":
        """Turn a boat all round, floating freely.

        Args:
            body: what floats
            displacement: mass over density of water [m³]
            center_of_gravity: in the boat's axes [m]

        Raises:
            ValueError: if the boat sinks
        """
        center = np.asarray(center_of_gravity, dtype=float)
        upright = float_at_heel(body, displacement, center, 0.0)
        curve = righting_arm_curve(body, displacement, center, np.deg2rad(HEELS_DEG))
        energies = EnergyMap(body, displacement, center)
        up = upright.attitude.up
        volume = body.immersion(up, body.extent(up)[1]).volume
        return cls(upright, curve, energies.rests(), energies.spare_height(), volume)

    @cached_property
    def arms(self) -> Array:
        """Righting arm at each heel [m]."""
        return np.array([flotation.righting_arm for flotation in self.curve])

    @property
    def capsized(self) -> list[Rest]:
        """Attitudes, other than about upright, where the boat stays."""
        return [rest for rest in self.rests if not rest.is_upright]

    @property
    def is_self_righting(self) -> bool:
        """Whether the boat comes back upright from any attitude."""
        return not self.capsized

    @property
    def vanishing_heel_deg(self) -> Optional[float]:
        """Least heel, to either side, from which the boat does not come straight
        back [°]; None if it always does."""
        heels = np.array([signed_degrees(float(heel)) for heel in HEELS_DEG])
        lost = (self.arms * np.sign(heels) <= 0) & (np.abs(heels) > UPRIGHT_LIMIT_DEG)
        return float(np.abs(heels[lost]).min()) if lost.any() else None

    def flooding_heel_deg(self, point: ArrayLike) -> Optional[float]:
        """Least heel, to either side, at which a point of the boat is under water.

        None if it never is; 0 if it is already when the boat is upright [°].
        """
        under = [
            abs(signed_degrees(np.rad2deg(flotation.heel)))
            for flotation in [self.upright, *self.curve]
            if np.asarray(point) @ flotation.attitude.up < flotation.draft
        ]
        return float(min(under)) if under else None
