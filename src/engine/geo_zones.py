"""Pure-Python deterministic coordinate-to-delivery-zone resolution."""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel

# Amman downtown reference center for max-coverage guard.
AMMAN_CENTER_LAT = 31.9539
AMMAN_CENTER_LNG = 35.9106
_EARTH_RADIUS_KM = 6371.0088


class ZoneMatch(BaseModel):
    """Deterministic delivery zone lookup result (never carries raw GPS coordinates)."""

    zone_code: str
    zone_name_ar: str
    delivery_fee_jod: float
    distance_km: float
    available: bool = True


def _haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * _EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a)))


def _point_in_polygon(lat: float, lng: float, polygon: list[list[float]]) -> bool:
    """Ray-casting point-in-polygon check where each vertex is [lat, lng]."""
    n = len(polygon)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        yi, xi = float(polygon[i][0]), float(polygon[i][1])
        yj, xj = float(polygon[j][0]), float(polygon[j][1])
        intersects = ((yi > lat) != (yj > lat)) and (
            lng < (xj - xi) * (lat - yi) / ((yj - yi) or 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def resolve_zone_from_coords(
    lat: float,
    lng: float,
    zones: list[dict[str, Any]],
    *,
    max_distance_km: float = 15.0,
) -> ZoneMatch | None:
    """Resolve WGS-84 coordinates deterministically to a delivery zone.

    Skips ``PICKUP`` so delivery pins map to actual delivery neighborhoods.
    Supports optional ``polygon`` ([[lat, lng], ...]) first, then nearest ``center``
    ([lat, lng]) within ``radius_km`` (respecting ``max_distance_km`` for zones that
    do not declare an explicit ``radius_km``).
    """
    if not (math.isfinite(lat) and math.isfinite(lng)):
        return None
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lng <= 180.0):
        return None

    # 1. Explicit polygon match takes priority.
    for z in zones:
        zone_id = str(z.get("zone_id") or "")
        if not zone_id or zone_id == "PICKUP":
            continue
        poly = z.get("polygon")
        if isinstance(poly, list) and len(poly) >= 3 and _point_in_polygon(lat, lng, poly):
            center = z.get("center")
            dist = (
                _haversine_km(lat, lng, float(center[0]), float(center[1]))
                if isinstance(center, list) and len(center) == 2
                else 0.0
            )
            return ZoneMatch(
                zone_code=zone_id,
                zone_name_ar=str(z.get("name_ar") or zone_id),
                delivery_fee_jod=float(z.get("fee_jod") or 0.0),
                distance_km=round(dist, 2),
                available=bool(z.get("available", True)),
            )

    # 2. Nearest center within radius_km (fallback max_distance_km cap).
    best: tuple[float, dict[str, Any]] | None = None
    for z in zones:
        zone_id = str(z.get("zone_id") or "")
        if not zone_id or zone_id == "PICKUP":
            continue
        center = z.get("center")
        if not (isinstance(center, list) and len(center) == 2):
            continue
        try:
            c_lat, c_lng = float(center[0]), float(center[1])
            if not (math.isfinite(c_lat) and math.isfinite(c_lng)):
                continue
        except (TypeError, ValueError):
            continue
        dist = _haversine_km(lat, lng, c_lat, c_lng)
        raw_radius = z.get("radius_km")
        radius = float(raw_radius) if isinstance(raw_radius, int | float) else max_distance_km
        if dist <= radius and (best is None or dist < best[0]):
            best = (dist, z)

    if best is None:
        return None
    dist_km, matched = best
    return ZoneMatch(
        zone_code=str(matched.get("zone_id") or ""),
        zone_name_ar=str(matched.get("name_ar") or matched.get("zone_id") or ""),
        delivery_fee_jod=float(matched.get("fee_jod") or 0.0),
        distance_km=round(dist_km, 2),
        available=bool(matched.get("available", True)),
    )
