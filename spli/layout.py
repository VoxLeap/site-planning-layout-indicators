"""Frozen spatial-organization rules used for the paper's layout results."""

from __future__ import annotations

import math

import geopandas as gpd
import numpy as np
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon

METRIC_CRS = "EPSG:3414"
LABELS = [
    "Absolute Symmetry",
    "Approximate Symmetry",
    "Centripetal Layout",
    "Axis-Guided Layout",
    "Uniform Form",
    "Mixed Layout",
    "Composite/Irregular Layout",
    "Insufficient Evidence / Unclear",
]
DESCRIPTORS = [
    "descriptor_multi_axial",
    "descriptor_polycentric_clustered",
    "descriptor_partial_enclosure",
    "descriptor_dispersed",
]


def weighted_cv(values: np.ndarray, weights: np.ndarray | None = None) -> float:
    if len(values) <= 1:
        return 1.0
    if weights is None:
        weights = np.ones_like(values, dtype=float)
    mean = float(np.average(values, weights=weights))
    if abs(mean) < 1e-12:
        return 1.0
    variance = float(np.average((values - mean) ** 2, weights=weights))
    return math.sqrt(max(0.0, variance)) / abs(mean)


def kmeans2_improvement(points: np.ndarray, weights: np.ndarray) -> float:
    """Weighted two-cluster reduction in dispersion with a balance penalty."""
    if len(points) < 4:
        return 0.0
    center = np.average(points, axis=0, weights=weights)
    total = float(np.sum(weights * np.sum((points - center) ** 2, axis=1)))
    if total <= 1e-12:
        return 0.0
    distances = np.sum(
        (points[:, None, :] - points[None, :, :]) ** 2, axis=2
    )
    i, j = np.unravel_index(np.argmax(distances), distances.shape)
    centers = np.array([points[i], points[j]], dtype=float)
    labels = np.zeros(len(points), dtype=int)
    for iteration in range(30):
        distance_to_center = np.sum(
            (points[:, None, :] - centers[None, :, :]) ** 2, axis=2
        )
        new_labels = np.argmin(distance_to_center, axis=1)
        if iteration > 0 and np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for cluster in (0, 1):
            selection = labels == cluster
            if np.any(selection):
                centers[cluster] = np.average(
                    points[selection], axis=0, weights=weights[selection]
                )
    group_weights = [float(weights[labels == cluster].sum()) for cluster in (0, 1)]
    if min(group_weights) <= 0:
        return 0.0
    within = 0.0
    for cluster in (0, 1):
        selection = labels == cluster
        within += float(
            np.sum(
                weights[selection]
                * np.sum(
                    (points[selection] - centers[cluster]) ** 2, axis=1
                )
            )
        )
    balance = min(group_weights) / (sum(group_weights) / 2)
    return float(np.clip((1 - within / total) * balance, 0, 1))


def reflection_score(
    points: np.ndarray, weights: np.ndarray, center: np.ndarray, angle: float
) -> float:
    """Weighted best-match score after reflecting centroids across an axis."""
    if len(points) < 2:
        return 0.0
    unit = np.array([math.cos(angle), math.sin(angle)])
    relative = points - center
    projection = relative @ unit
    reflected = center + 2 * projection[:, None] * unit - relative
    scale = float(np.linalg.norm(np.ptp(points, axis=0))) + 1e-12
    scores = []
    for point, area in zip(reflected, weights):
        distance = np.linalg.norm(points - point, axis=1) / scale
        area_similarity = np.exp(-np.abs(np.log((weights + 1) / (area + 1))))
        scores.append(float(np.max(np.exp(-distance / 0.12) * area_similarity)))
    return float(np.average(scores, weights=weights))


def footprint_orientation(geom) -> tuple[float, float]:
    """Orientation and elongation of the minimum rotated rectangle."""
    rectangle = geom.minimum_rotated_rectangle
    coordinates = list(rectangle.exterior.coords)
    edges = []
    for start, end in zip(coordinates[:-1], coordinates[1:]):
        dx, dy = end[0] - start[0], end[1] - start[1]
        length = math.hypot(dx, dy)
        if length > 1e-9:
            edges.append((length, math.atan2(dy, dx)))
    if not edges:
        return 0.0, 0.0
    edges.sort(reverse=True)
    major = edges[0][0]
    minor = max(min(length for length, _ in edges), 1e-9)
    elongation = float(np.clip((major - minor) / (major + minor), 0, 1))
    return edges[0][1] % math.pi, elongation


def morphology_features(group: gpd.GeoDataFrame) -> dict[str, float]:
    """Published morphology features from visible building masses."""
    frame = group[group.geometry.notna() & ~group.geometry.is_empty].copy()
    if frame.empty:
        return empty_features()
    areas = frame.geometry.area.to_numpy(float)
    valid = areas > 1e-6
    frame = frame.loc[valid].copy()
    areas = areas[valid]
    if frame.empty:
        return empty_features()

    centroids = frame.geometry.centroid
    points = np.column_stack([centroids.x.to_numpy(), centroids.y.to_numpy()])
    center = np.average(points, axis=0, weights=areas)
    relative = points - center
    covariance = (relative * areas[:, None]).T @ relative / (areas.sum() + 1e-12)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
    major_vector = eigenvectors[:, 0]
    axis_angle = math.atan2(major_vector[1], major_vector[0])
    axis_strength = float(
        np.clip(
            (eigenvalues[0] - eigenvalues[1])
            / (eigenvalues[0] + eigenvalues[1] + 1e-12),
            0,
            1,
        )
    )

    orientation_rows = [footprint_orientation(geom) for geom in frame.geometry]
    orientations = np.array([row[0] for row in orientation_rows])
    elongations = np.array([row[1] for row in orientation_rows])
    orientation_weights = areas * np.clip(elongations, 0.10, 1.0)
    orientation_vector = np.sum(
        orientation_weights * np.exp(2j * orientations)
    ) / (orientation_weights.sum() + 1e-12)
    orientation_consistency = float(abs(orientation_vector))

    area_cv = weighted_cv(areas)
    if len(points) > 1:
        distances = np.linalg.norm(
            points[:, None, :] - points[None, :, :], axis=2
        )
        distances[distances == 0] = np.inf
        nearest = np.min(distances, axis=1)
        spacing_cv = weighted_cv(nearest, areas)
    else:
        spacing_cv = 1.0

    radial = np.linalg.norm(relative, axis=1)
    radial_cv = weighted_cv(radial, areas)
    if len(points) >= 3 and np.max(radial) > 0:
        angles = np.sort(
            (np.arctan2(relative[:, 1], relative[:, 0]) + 2 * np.pi)
            % (2 * np.pi)
        )
        gaps = np.diff(np.r_[angles, angles[0] + 2 * np.pi])
        angular_coverage = float(1 - np.max(gaps) / (2 * np.pi))
        central_void = float(
            np.clip(np.min(radial) / (np.max(radial) + 1e-12), 0, 1)
        )
    else:
        angular_coverage = 0.0
        central_void = 0.0

    symmetry = max(
        reflection_score(points, areas, center, axis_angle),
        reflection_score(points, areas, center, axis_angle + math.pi / 2),
    )
    uniformity = float(
        np.clip(
            math.exp(-1.25 * area_cv)
            * (0.30 + 0.70 * orientation_consistency)
            * math.exp(-0.85 * spacing_cv),
            0,
            1,
        )
    )
    enclosure = float(
        np.clip(
            angular_coverage
            * (0.30 + 0.70 * central_void)
            * math.exp(-0.65 * radial_cv),
            0,
            1,
        )
    )
    cluster_strength = kmeans2_improvement(points, areas)
    spread = float(np.linalg.norm(np.ptp(points, axis=0)))
    equivalent_radius = math.sqrt(areas.sum() / math.pi)
    dispersion = float(
        np.clip(spread / (spread + 5 * equivalent_radius + 1e-12), 0, 1)
    )
    return {
        "n_components": int(len(frame)),
        "total_area": float(areas.sum()),
        "symmetry": float(symmetry),
        "axis_strength": axis_strength,
        "orientation_consistency": orientation_consistency,
        "uniformity": uniformity,
        "enclosure": enclosure,
        "cluster_strength": cluster_strength,
        "dispersion": dispersion,
        "area_cv": float(area_cv),
        "spacing_cv": float(spacing_cv),
        "angular_coverage": angular_coverage,
        "central_void": central_void,
    }


def empty_features() -> dict[str, float]:
    return {
        "n_components": 0,
        "total_area": 0.0,
        "symmetry": 0.0,
        "axis_strength": 0.0,
        "orientation_consistency": 0.0,
        "uniformity": 0.0,
        "enclosure": 0.0,
        "cluster_strength": 0.0,
        "dispersion": 1.0,
        "area_cv": 1.0,
        "spacing_cv": 1.0,
        "angular_coverage": 0.0,
        "central_void": 0.0,
    }


def morphology_features_visual_masses(group: gpd.GeoDataFrame):
    frame = group[group.geometry.notna() & ~group.geometry.is_empty].copy()
    if frame.empty:
        return empty_features()
    dissolved = frame.geometry.union_all()
    if isinstance(dissolved, Polygon):
        masses = [dissolved]
    elif isinstance(dissolved, MultiPolygon):
        masses = list(dissolved.geoms)
    elif isinstance(dissolved, GeometryCollection):
        masses = []
        for geometry in dissolved.geoms:
            if isinstance(geometry, Polygon):
                masses.append(geometry)
            elif isinstance(geometry, MultiPolygon):
                masses.extend(list(geometry.geoms))
    else:
        masses = []
    mass_frame = gpd.GeoDataFrame(
        {"geometry": masses}, geometry="geometry", crs=group.crs
    )
    return morphology_features(mass_frame)


def class_scores(features: dict[str, float]) -> dict[str, float]:
    """Compute the published heuristic morphology scores."""
    balance = math.exp(-0.90 * features["area_cv"])
    spacing_regular = math.exp(-0.90 * features["spacing_cv"])
    return {
        "Approximate Symmetry": 0.60 * features["symmetry"] + 0.25 * balance + 0.15 * spacing_regular,
        "Centripetal Layout": 0.49 * features["enclosure"] + 0.31 * features["angular_coverage"] + 0.20 * features["central_void"],
        "Axis-Guided Layout": 0.54 * features["axis_strength"] + 0.35 * features["orientation_consistency"] + 0.11 * spacing_regular,
        "Uniform Form": 0.50 * features["uniformity"] + 0.29 * features["orientation_consistency"] + 0.21 * balance,
        "Mixed Layout": 0.59 * features["cluster_strength"] + 0.22 * (1 - features["orientation_consistency"]) + 0.19 * (1 - features["symmetry"]),
    }


def descriptor_values(features: dict[str, float]) -> dict[str, int]:
    return {
        "descriptor_multi_axial": int(
            features["n_components"] >= 4
            and features["orientation_consistency"] < 0.52
        ),
        "descriptor_polycentric_clustered": int(
            features["n_components"] >= 5
            and features["cluster_strength"] >= 0.40
        ),
        "descriptor_partial_enclosure": int(
            features["n_components"] >= 4
            and features["enclosure"] >= 0.22
            and features["angular_coverage"] >= 0.40
        ),
        "descriptor_dispersed": int(
            features["n_components"] >= 4
            and features["dispersion"] >= 0.42
            and features["axis_strength"] < 0.58
            and features["cluster_strength"] < 0.48
        ),
    }


def classify(
    features: dict[str, float],
) -> dict[str, object]:
    """Hierarchical, margin-aware v2 classification."""
    n = int(features["n_components"])
    total_area = float(features.get("total_area", features.get("total_area_px", 0)))
    scores = class_scores(features)
    descriptors = descriptor_values(features)

    # Evidence is about whether parcel-wide relations can be read, not merely count.
    evidence_sufficient = n >= 2 and total_area > 0
    if not evidence_sufficient:
        return outcome(
            "Insufficient Evidence / Unclear", "No", 4, scores, descriptors,
            "No stable parcel-wide relationship can be evaluated."
        )

    # Two-building configurations support a bilateral judgement only when the
    # reflected positions and footprint magnitudes both correspond.
    if n == 2:
        if features["symmetry"] >= 0.86 and features["area_cv"] <= 0.55:
            return outcome(
                "Approximate Symmetry", "Yes", 3, scores, descriptors,
                "A two-building mirror pair is legible; no broader axis or composite order is inferred."
            )
        return outcome(
            "Insufficient Evidence / Unclear", "No", 3, scores, descriptors,
            "Two buildings do not establish a reliable parcel-wide axis, centre, mixture, or composite order."
        )

    # Absolute symmetry is intentionally conservative and cannot be inferred
    # from general elongation or orientation agreement.
    if (
        n >= 4
        and features["symmetry"] >= 0.94
        and features["area_cv"] <= 0.30
        and features["spacing_cv"] <= 0.28
    ):
        return outcome(
            "Absolute Symmetry", "Yes", 5, scores, descriptors,
            "High reflection correspondence, footprint balance, and spacing regularity coincide."
        )

    gates = {
        "Approximate Symmetry": (
            features["symmetry"] >= 0.72
            and features["area_cv"] <= 1.05
            and scores["Approximate Symmetry"] >= 0.66
        ),
        "Centripetal Layout": (
            n >= 4
            and features["enclosure"] >= 0.23
            and features["angular_coverage"] >= 0.48
            and scores["Centripetal Layout"] >= 0.30
        ),
        "Axis-Guided Layout": (
            features["axis_strength"] >= 0.60
            and features["orientation_consistency"] >= 0.48
            and scores["Axis-Guided Layout"] >= 0.61
        ),
        "Uniform Form": (
            n >= 4
            and features["uniformity"] >= 0.39
            and features["area_cv"] <= 0.80
            and scores["Uniform Form"] >= 0.53
        ),
        "Mixed Layout": (
            n >= 5
            and features["cluster_strength"] >= 0.45
            and scores["Mixed Layout"] >= 0.43
        ),
    }

    eligible = {label: score for label, score in scores.items() if gates[label]}
    if eligible:
        ordered = sorted(eligible.items(), key=lambda item: item[1], reverse=True)
        best_label, best_score = ordered[0]
        second_score = ordered[1][1] if len(ordered) > 1 else 0.0

        # Symmetry takes precedence over axis only when bilateral matching adds
        # information beyond common direction.
        axis_precedence = (
            "Approximate Symmetry" in eligible
            and "Axis-Guided Layout" in eligible
            and eligible["Approximate Symmetry"]
            < eligible["Axis-Guided Layout"] + 0.035
        )
        if axis_precedence:
            best_label = "Axis-Guided Layout"
            best_score = eligible[best_label]
            other = [score for label, score in ordered if label != best_label]
            second_score = max(other) if other else 0.0

        margin = best_score - second_score
        confidence = int(np.clip(round(3 + 5 * max(0.0, margin)), 3, 5))
        reason = (
            "Selected by the axis precedence rule"
            if axis_precedence and ordered[0][0] != best_label
            else "Selected by the highest eligible morphology score"
        )
        note = f"{reason} ({best_score:.3f}); decision margin={margin:.3f}."
        return outcome(
            best_label, "Yes", confidence, scores, descriptors, note
        )

    positive_descriptors = [key for key, value in descriptors.items() if value]
    if n >= 4 and positive_descriptors:
        return outcome(
            "Composite/Irregular Layout", "Yes", 3, scores, descriptors,
            "No canonical score cleared its gate, but positive local/composite structure is present: "
            + ", ".join(positive_descriptors)
            + ".",
        )
    return outcome(
        "Insufficient Evidence / Unclear", "No", 2, scores, descriptors,
        "No canonical score or positively defined composite feature is sufficiently supported."
    )


def outcome(
    label: str,
    evidence: str,
    confidence: int,
    scores: dict[str, float],
    descriptors: dict[str, int],
    reason: str,
) -> dict[str, object]:
    values = descriptors if label == "Composite/Irregular Layout" else {
        key: "" for key in DESCRIPTORS
    }
    sorted_scores = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return {
        "evidence_sufficient": evidence,
        "primary_label": label,
        **values,
        "confidence_1_to_5": confidence,
        "decision_reason": reason,
        **{f"score_{label.lower().replace(' ', '_').replace('/', '_')}": score for label, score in sorted_scores},
    }


def shifted_classification(features: dict[str, float], strictness: float) -> str:
    n = int(features["n_components"])
    total_area = float(features.get("total_area", 0))
    scores = class_scores(features)
    descriptors = descriptor_values(features)
    if n < 2 or total_area <= 0:
        return "Insufficient Evidence / Unclear"

    lower = 1 + strictness
    upper = max(0.01, 1 - strictness)
    if n == 2:
        if (
            features["symmetry"] >= 0.86 * lower
            and features["area_cv"] <= 0.55 * upper
        ):
            return "Approximate Symmetry"
        return "Insufficient Evidence / Unclear"

    if (
        n >= 4
        and features["symmetry"] >= 0.94 * lower
        and features["area_cv"] <= 0.30 * upper
        and features["spacing_cv"] <= 0.28 * upper
    ):
        return "Absolute Symmetry"

    gates = {
        "Approximate Symmetry": (
            features["symmetry"] >= 0.72 * lower
            and features["area_cv"] <= 1.05 * upper
            and scores["Approximate Symmetry"] >= 0.66 * lower
        ),
        "Centripetal Layout": (
            n >= 4
            and features["enclosure"] >= 0.23 * lower
            and features["angular_coverage"] >= 0.48 * lower
            and scores["Centripetal Layout"] >= 0.30 * lower
        ),
        "Axis-Guided Layout": (
            features["axis_strength"] >= 0.60 * lower
            and features["orientation_consistency"] >= 0.48 * lower
            and scores["Axis-Guided Layout"] >= 0.61 * lower
        ),
        "Uniform Form": (
            n >= 4
            and features["uniformity"] >= 0.39 * lower
            and features["area_cv"] <= 0.80 * upper
            and scores["Uniform Form"] >= 0.53 * lower
        ),
        "Mixed Layout": (
            n >= 5
            and features["cluster_strength"] >= 0.45 * lower
            and scores["Mixed Layout"] >= 0.43 * lower
        ),
    }
    eligible = {label: score for label, score in scores.items() if gates[label]}
    if eligible:
        ordered = sorted(eligible.items(), key=lambda item: item[1], reverse=True)
        best_label = ordered[0][0]
        if (
            "Approximate Symmetry" in eligible
            and "Axis-Guided Layout" in eligible
            and eligible["Approximate Symmetry"]
            < eligible["Axis-Guided Layout"] + 0.035
        ):
            best_label = "Axis-Guided Layout"
        return best_label
    if n >= 4 and any(descriptors.values()):
        return "Composite/Irregular Layout"
    return "Insufficient Evidence / Unclear"
