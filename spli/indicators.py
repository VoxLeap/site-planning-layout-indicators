"""Indicator formulas applied to prepared areas, functions and access evidence."""

from dataclasses import dataclass
from math import fsum, isfinite
from typing import Iterable


def nonnegative(value: float, field: str) -> float:
    value = float(value)
    if not isfinite(value) or value < 0:
        raise ValueError(f"{field} must be finite and nonnegative.")
    return value


def functional_diversity(
    footprint_by_function_m2: dict[str, float],
) -> tuple[dict[str, float], float | None]:
    """Return footprint-area function shares and the Simpson diversity index."""
    areas = {
        label: nonnegative(area, "Footprint area")
        for label, area in footprint_by_function_m2.items()
    }
    total = fsum(areas.values())
    if total == 0:
        return {}, None
    shares = {label: area / total for label, area in areas.items()}
    return shares, 1 - fsum(share**2 for share in shares.values())


@dataclass(frozen=True)
class Intensity:
    far: float | None
    bcr: float
    missing_floors: bool
    bcr_outside_unit_interval: bool


def development_intensity(
    parcel_m2: float, buildings: Iterable[tuple[float, float | None]]
) -> Intensity:
    """Calculate intensity from (footprint area, above-ground floors) records.

    Supply explicit estimates for floor counts if an imputation policy is in
    use. Without a policy, missing counts leave FAR missing.
    """
    parcel = nonnegative(parcel_m2, "Parcel area")
    if parcel == 0:
        raise ValueError("Parcel area must be positive.")
    footprint_areas, floor_areas = [], []
    missing_floors = False
    for footprint_m2, floors in buildings:
        area = nonnegative(footprint_m2, "Footprint area")
        footprint_areas.append(area)
        if floors is None:
            missing_floors = True
        else:
            floor_areas.append(area * nonnegative(floors, "Floor count"))
    bcr = fsum(footprint_areas) / parcel
    far = None if missing_floors else fsum(floor_areas) / parcel
    return Intensity(far, bcr, missing_floors, bcr > 1)


def service_proximity(
    facilities: Iterable[tuple[str, float]], weights: dict[str, float], radius: float
) -> float:
    """Compute ESPI from (category, distance) records in the configured unit."""
    radius = nonnegative(radius, "Radius")
    weights = {category: nonnegative(weight, "Service weight") for category, weight in weights.items()}
    terms = []
    for category, distance in facilities:
        distance = nonnegative(distance, "Facility distance")
        if distance <= radius and category in weights:
            terms.append(weights[category] / (1 + distance))
    return fsum(terms)


def transit_reachability(reachable: int, candidates: int) -> float | None:
    """Compute TNRR from facility counts after applying the network criterion."""
    if not 0 <= reachable <= candidates:
        raise ValueError("Reachable count must be between zero and the candidate count.")
    return reachable / candidates if candidates else None
