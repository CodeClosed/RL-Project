"""City model: Delhi NCR road network, zone clustering, travel-time matrix, and synthetic grid builder."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import yaml

if TYPE_CHECKING:
    import networkx as nx

KM_PER_DEG_LAT = 111.32


def _km_per_deg_lon(lat_deg: float) -> float:
    return KM_PER_DEG_LAT * math.cos(math.radians(lat_deg))


def _haversine_km(lat1: float, lon1: float, lat2: np.ndarray | float, lon2: np.ndarray | float) -> np.ndarray | float:
    """Compute great-circle distance in km between (lat1, lon1) and vectorized (lat2, lon2)."""
    r = 6371.0
    phi1 = math.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = phi2 - phi1
    dlambda = np.radians(lon2) - math.radians(lon1)
    a = np.sin(dphi / 2.0) ** 2 + math.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


@dataclass
class CityModel:
    """Zone-level city representation with precomputed travel times, polylines, hospitals, and stations."""

    zones: pd.DataFrame
    travel_time_matrix: np.ndarray
    route_polylines: dict[str, list[list[float]]]
    hospitals: list[dict[str, Any]]
    stations: list[dict[str, Any]]
    meta: dict[str, Any]

    def __post_init__(self) -> None:
        self.zones = self.zones.sort_values("zone_id").reset_index(drop=True)
        self.travel_time_matrix = np.asarray(self.travel_time_matrix, dtype=np.float64)
        z = len(self.zones)
        if self.travel_time_matrix.shape != (z, z):
            raise ValueError(
                f"travel_time_matrix shape {self.travel_time_matrix.shape} does not match zone count {z}"
            )
        if not self.hospitals:
            raise ValueError("CityModel requires at least one hospital")

    @property
    def num_zones(self) -> int:
        """Number of zones in the city."""
        return len(self.zones)

    def travel_time(self, src_zone: int, dst_zone: int) -> float:
        """Return precomputed travel time in minutes between two zones."""
        return float(self.travel_time_matrix[int(src_zone), int(dst_zone)])

    def route_polyline(self, src_zone: int, dst_zone: int) -> list[list[float]]:
        """Return [[lon, lat], ...] polyline between two zones."""
        key = f"{int(src_zone)}_{int(dst_zone)}"
        if key in self.route_polylines:
            return self.route_polylines[key]
        src_row = self.zones.iloc[int(src_zone)]
        dst_row = self.zones.iloc[int(dst_zone)]
        return [
            [float(src_row["lon"]), float(src_row["lat"])],
            [float(dst_row["lon"]), float(dst_row["lat"])],
        ]

    def nearest_zone(self, lat: float, lon: float) -> int:
        """Return the zone_id whose centre is closest to (lat, lon)."""
        dists = _haversine_km(
            lat,
            lon,
            self.zones["lat"].to_numpy(dtype=np.float64),
            self.zones["lon"].to_numpy(dtype=np.float64),
        )
        idx = int(np.argmin(dists))
        return int(self.zones.iloc[idx]["zone_id"])

    def nearest_hospital(self, zone_id: int) -> dict[str, Any]:
        """Return the hospital record with minimum matrix travel time from zone_id."""
        z = int(zone_id)
        return min(self.hospitals, key=lambda h: self.travel_time(z, int(h["zone_id"])))

    def summary(self) -> dict[str, Any]:
        """Compute summary statistics useful for calibrating fleet size and target response time."""
        z = self.num_zones
        off_diag = self.travel_time_matrix[~np.eye(z, dtype=bool)]
        diag = np.diag(self.travel_time_matrix)
        nearest_hosp_times = [self.travel_time(i, int(self.nearest_hospital(i)["zone_id"])) for i in range(z)]
        return {
            "name": self.meta.get("name", "unknown"),
            "num_zones": z,
            "num_hospitals": len(self.hospitals),
            "num_stations": len(self.stations),
            "intra_zone_median_min": float(np.median(diag)),
            "inter_zone_median_min": float(np.median(off_diag)) if len(off_diag) else 0.0,
            "inter_zone_p90_min": float(np.percentile(off_diag, 90)) if len(off_diag) else 0.0,
            "nearest_hospital_median_min": float(np.median(nearest_hosp_times)),
        }

    def save(self, cache_dir: str | Path) -> Path:
        """Persist the CityModel to cache_dir using JSON and NumPy files."""
        out_dir = Path(cache_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        np.save(out_dir / "travel_time_matrix.npy", self.travel_time_matrix)
        with (out_dir / "zones.json").open("w", encoding="utf-8") as f:
            json.dump(self.zones.to_dict(orient="records"), f, indent=2)
        with (out_dir / "polylines.json").open("w", encoding="utf-8") as f:
            json.dump(self.route_polylines, f)
        with (out_dir / "facilities.json").open("w", encoding="utf-8") as f:
            json.dump({"hospitals": self.hospitals, "stations": self.stations}, f, indent=2)
        with (out_dir / "meta.json").open("w", encoding="utf-8") as f:
            json.dump(self.meta, f, indent=2)
        return out_dir

    @classmethod
    def load(cls, cache_dir: str | Path) -> "CityModel":
        """Load a previously saved CityModel from cache_dir."""
        in_dir = Path(cache_dir)
        matrix = np.load(in_dir / "travel_time_matrix.npy")
        with (in_dir / "zones.json").open("r", encoding="utf-8") as f:
            zones = pd.DataFrame(json.load(f))
        with (in_dir / "polylines.json").open("r", encoding="utf-8") as f:
            polylines = json.load(f)
        with (in_dir / "facilities.json").open("r", encoding="utf-8") as f:
            facilities = json.load(f)
        with (in_dir / "meta.json").open("r", encoding="utf-8") as f:
            meta = json.load(f)
        return cls(
            zones=zones,
            travel_time_matrix=matrix,
            route_polylines=polylines,
            hospitals=facilities["hospitals"],
            stations=facilities["stations"],
            meta=meta,
        )


def build_synthetic_city(
    num_zones: int = 9,
    grid_spacing_km: float = 3.0,
    speed_kph: float = 30.0,
    min_intra_zone_minutes: float = 2.0,
    seed: int = 42,
) -> CityModel:
    """Build a deterministic 2D grid city with exact Manhattan travel times for testing and verification."""
    if num_zones < 2:
        raise ValueError("num_zones must be at least 2")

    rng = np.random.default_rng(seed)
    ncols = math.ceil(math.sqrt(num_zones))
    nrows = math.ceil(num_zones / ncols)

    origin_lat = 28.6139
    origin_lon = 77.2090
    dlat = grid_spacing_km / KM_PER_DEG_LAT
    dlon = grid_spacing_km / _km_per_deg_lon(origin_lat)

    coords_rc: list[tuple[int, int]] = []
    zone_rows: list[dict[str, Any]] = []
    half_dlat = 0.5 * dlat
    half_dlon = 0.5 * dlon

    # Give central zones higher baseline weight plus mild random variation
    center_r = (nrows - 1) / 2.0
    center_c = (ncols - 1) / 2.0
    raw_weights: list[float] = []

    for z_id in range(num_zones):
        r, c = divmod(z_id, ncols)
        coords_rc.append((r, c))
        lat = origin_lat + (r - center_r) * dlat
        lon = origin_lon + (c - center_c) * dlon
        polygon = [
            [lon - half_dlon, lat - half_dlat],
            [lon + half_dlon, lat - half_dlat],
            [lon + half_dlon, lat + half_dlat],
            [lon - half_dlon, lat + half_dlat],
            [lon - half_dlon, lat - half_dlat],
        ]
        dist_from_center = abs(r - center_r) + abs(c - center_c)
        raw_weights.append((1.0 / (1.0 + 0.5 * dist_from_center)) * float(rng.uniform(0.85, 1.15)))
        zone_rows.append(
            {
                "zone_id": z_id,
                "center_node": 1000 + z_id,
                "lat": float(lat),
                "lon": float(lon),
                "area_km2": float(grid_spacing_km**2),
                "demand_weight": 0.0,
                "polygon_coords": polygon,
            }
        )

    weight_arr = np.asarray(raw_weights, dtype=np.float64)
    weight_arr /= weight_arr.sum()
    for z_id, w in enumerate(weight_arr):
        zone_rows[z_id]["demand_weight"] = float(w)

    zones_df = pd.DataFrame(zone_rows)

    intra_minutes = max(min_intra_zone_minutes, (0.5 * grid_spacing_km / speed_kph) * 60.0)
    matrix = np.zeros((num_zones, num_zones), dtype=np.float64)
    polylines: dict[str, list[list[float]]] = {}

    for i in range(num_zones):
        ri, ci = coords_rc[i]
        loni, lati = float(zones_df.iloc[i]["lon"]), float(zones_df.iloc[i]["lat"])
        for j in range(num_zones):
            rj, cj = coords_rc[j]
            lonj, latj = float(zones_df.iloc[j]["lon"]), float(zones_df.iloc[j]["lat"])
            if i == j:
                matrix[i, j] = intra_minutes
                polylines[f"{i}_{j}"] = [[loni, lati], [loni, lati]]
            else:
                dist_km = (abs(ri - rj) + abs(ci - cj)) * grid_spacing_km
                matrix[i, j] = (dist_km / speed_kph) * 60.0
                if ri == rj or ci == cj:
                    polylines[f"{i}_{j}"] = [[loni, lati], [lonj, latj]]
                else:
                    polylines[f"{i}_{j}"] = [[loni, lati], [lonj, lati], [lonj, latj]]

    # Place deterministic hospitals and stations across the grid
    hospital_step = max(2, num_zones // 3)
    hospital_zones = sorted({0, min(num_zones - 1, num_zones // 2), num_zones - 1} if num_zones >= 4 else {0})
    if len(hospital_zones) < max(1, num_zones // hospital_step):
        hospital_zones = list(range(0, num_zones, hospital_step))

    hospitals = [
        {
            "id": f"hosp_{idx}",
            "name": f"Synthetic Hospital {idx + 1}",
            "node_id": int(zones_df.iloc[z]["center_node"]),
            "lat": float(zones_df.iloc[z]["lat"]),
            "lon": float(zones_df.iloc[z]["lon"]),
            "zone_id": int(z),
        }
        for idx, z in enumerate(hospital_zones)
    ]

    station_zones = sorted(
        {int(np.argmax(weight_arr))} | {z for z in range(1, num_zones, max(2, num_zones // 3))}
    )
    stations = [
        {
            "id": f"stn_{idx}",
            "name": f"Synthetic Station {idx + 1}",
            "node_id": int(zones_df.iloc[z]["center_node"]),
            "lat": float(zones_df.iloc[z]["lat"]),
            "lon": float(zones_df.iloc[z]["lon"]),
            "zone_id": int(z),
        }
        for idx, z in enumerate(station_zones)
    ]

    return CityModel(
        zones=zones_df,
        travel_time_matrix=matrix,
        route_polylines=polylines,
        hospitals=hospitals,
        stations=stations,
        meta={
            "name": f"Synthetic Grid ({nrows}x{ncols})",
            "synthetic": True,
            "num_zones": num_zones,
            "grid_spacing_km": grid_spacing_km,
            "speed_kph": speed_kph,
            "seed": seed,
        },
    )


def _extract_route_coords(
    graph: nx.MultiDiGraph, node_path: list[int], simplify_tol: float = 0.0005
) -> list[list[float]]:
    """Convert a node path on an OSMnx MultiDiGraph into simplified [[lon, lat], ...] coordinates."""
    from shapely.geometry import LineString

    if len(node_path) <= 1:
        n = node_path[0]
        return [[float(graph.nodes[n]["x"]), float(graph.nodes[n]["y"])]] * 2

    coords: list[tuple[float, float]] = []
    for u, v in zip(node_path[:-1], node_path[1:]):
        edge_dict = graph.get_edge_data(u, v)
        best_edge = min(edge_dict.values(), key=lambda d: d.get("travel_time", float("inf")))
        geom = best_edge.get("geometry")
        if geom is not None:
            pts = list(geom.coords)
            # Ensure orientation matches u -> v
            ux, uy = float(graph.nodes[u]["x"]), float(graph.nodes[u]["y"])
            if (pts[0][0] - ux) ** 2 + (pts[0][1] - uy) ** 2 > (pts[-1][0] - ux) ** 2 + (pts[-1][1] - uy) ** 2:
                pts.reverse()
        else:
            pts = [
                (float(graph.nodes[u]["x"]), float(graph.nodes[u]["y"])),
                (float(graph.nodes[v]["x"]), float(graph.nodes[v]["y"])),
            ]
        if coords:
            pts = pts[1:]
        coords.extend((float(x), float(y)) for x, y in pts)

    if len(coords) > 2 and simplify_tol > 0:
        simplified = LineString(coords).simplify(simplify_tol, preserve_topology=False)
        coords = [(float(x), float(y)) for x, y in simplified.coords]
    return [[round(x, 6), round(y, 6)] for x, y in coords]


def _snap_elements_to_nodes(
    elements: list[tuple[float, float, str | None]],
    graph: nx.MultiDiGraph,
    node_to_zone: dict[int, int],
    prefix: str,
) -> list[dict[str, Any]]:
    """Snap (lat, lon, name) points to nearest road nodes and map to zones."""
    import osmnx as ox

    if not elements:
        return []

    ys = np.array([e[0] for e in elements], dtype=np.float64)
    xs = np.array([e[1] for e in elements], dtype=np.float64)
    nearest_ids = ox.distance.nearest_nodes(graph, xs, ys)

    records: list[dict[str, Any]] = []
    seen_nodes: set[int] = set()
    for nid, (_, _, raw_name) in zip(nearest_ids, elements):
        node_id = int(nid)
        if node_id in seen_nodes or node_id not in node_to_zone:
            continue
        seen_nodes.add(node_id)
        clean_name = (
            str(raw_name).strip()
            if isinstance(raw_name, str) and raw_name.strip()
            else f"{prefix.title()} {len(records) + 1}"
        )
        records.append(
            {
                "id": f"{prefix}_{len(records)}",
                "name": clean_name,
                "node_id": node_id,
                "lat": float(graph.nodes[node_id]["y"]),
                "lon": float(graph.nodes[node_id]["x"]),
                "zone_id": int(node_to_zone[node_id]),
            }
        )
    return records


def _parse_overpass_elements(
    elements: list[dict[str, Any]],
) -> tuple[list[tuple[float, float, str | None]], list[tuple[float, float, str | None]]]:
    """Extract hospital and ambulance-station (lat, lon, name) points from Overpass JSON elements."""
    node_coords: dict[int, tuple[float, float]] = {}
    for elem in elements:
        if elem.get("type") == "node" and "lat" in elem and "lon" in elem:
            node_coords[int(elem["id"])] = (float(elem["lat"]), float(elem["lon"]))

    hosp_pts: list[tuple[float, float, str | None]] = []
    stn_pts: list[tuple[float, float, str | None]] = []
    for elem in elements:
        tags = elem.get("tags") or {}
        is_hosp = tags.get("amenity") == "hospital"
        is_stn = tags.get("emergency") == "ambulance_station"
        if not (is_hosp or is_stn):
            continue

        lat = elem.get("lat")
        lon = elem.get("lon")
        if (lat is None or lon is None) and isinstance(elem.get("center"), dict):
            lat = elem["center"].get("lat")
            lon = elem["center"].get("lon")
        if (lat is None or lon is None) and elem.get("type") == "way":
            pts = [node_coords[int(nid)] for nid in elem.get("nodes", []) if int(nid) in node_coords]
            if pts:
                lat = sum(p[0] for p in pts) / len(pts)
                lon = sum(p[1] for p in pts) / len(pts)
        if lat is None or lon is None:
            continue

        name = tags.get("name")
        if is_hosp:
            hosp_pts.append((float(lat), float(lon), name))
        if is_stn:
            stn_pts.append((float(lat), float(lon), name))
    return hosp_pts, stn_pts


def _load_facilities_from_local_cache(
    cache_glob_dir: Path = Path("cache"),
) -> tuple[list[tuple[float, float, str | None]], list[tuple[float, float, str | None]]]:
    """Scan local OSMnx HTTP cache/*.json files for hospital and station Overpass responses."""
    if not cache_glob_dir.exists():
        return [], []

    hosp_pts: list[tuple[float, float, str | None]] = []
    stn_pts: list[tuple[float, float, str | None]] = []
    for json_file in sorted(cache_glob_dir.glob("*.json")):
        try:
            with json_file.open("r", encoding="utf-8") as f:
                payload = json.load(f)
        except Exception:
            continue
        if not isinstance(payload, dict):
            continue
        elements = payload.get("elements")
        if not isinstance(elements, list):
            continue
        h, s = _parse_overpass_elements(elements)
        hosp_pts.extend(h)
        stn_pts.extend(s)
    return hosp_pts, stn_pts


def _query_osm_facilities_bbox(
    bbox: tuple[float, float, float, float],
    graph: nx.MultiDiGraph,
    node_to_zone: dict[int, int],
    timeout_sec: int = 20,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Query hospital and ambulance station centers via Overpass with local OSMnx cache fallback."""
    import requests

    west, south, east, north = bbox
    query = (
        f"[out:json][timeout:20];\n"
        f"(\n"
        f'  nwr["amenity"="hospital"]({south},{west},{north},{east});\n'
        f'  nwr["emergency"="ambulance_station"]({south},{west},{north},{east});\n'
        f");\n"
        f"out center;"
    )
    endpoints = (
        "https://overpass-api.de/api/interpreter",
        "https://overpass.private.coffee/api/interpreter",
    )

    hosp_pts: list[tuple[float, float, str | None]] = []
    stn_pts: list[tuple[float, float, str | None]] = []
    for url in endpoints:
        try:
            resp = requests.post(
                url,
                data={"data": query},
                headers={"User-Agent": "RL_Project/1.0"},
                timeout=timeout_sec,
            )
            resp.raise_for_status()
            data = resp.json()
            elements = data.get("elements") or []
            if elements:
                hosp_pts, stn_pts = _parse_overpass_elements(elements)
                if hosp_pts:
                    break
        except Exception as exc:
            print(f"Warning: Overpass endpoint {url} failed ({exc}).", flush=True)

    if not hosp_pts:
        print("Falling back to local OSMnx HTTP cache for facilities...", flush=True)
        hosp_pts, stn_pts = _load_facilities_from_local_cache(Path("cache"))

    hospitals = _snap_elements_to_nodes(hosp_pts, graph, node_to_zone, "hosp")
    stations = _snap_elements_to_nodes(stn_pts, graph, node_to_zone, "stn")
    return hospitals, stations


def build_delhi_ncr_city(config: dict[str, Any], force: bool = False) -> CityModel:
    """Download/load Delhi NCR road network via OSMnx, cluster into zones, and compute travel-time matrix."""
    import networkx as nx
    import osmnx as ox
    from shapely.geometry import MultiPoint
    from sklearn.cluster import KMeans

    city_cfg = config["city"]
    cache_dir = Path(city_cfg["cache_dir"])
    if not force and (cache_dir / "travel_time_matrix.npy").exists():
        return CityModel.load(cache_dir)

    places: list[str] = list(city_cfg["places"])
    road_filter: str = city_cfg["road_filter"]
    num_zones: int = int(city_cfg["num_zones"])
    seed: int = int(city_cfg.get("seed", 42))

    graph_path = cache_dir / "delhi_ncr.graphml"
    cache_dir.mkdir(parents=True, exist_ok=True)

    if not force and graph_path.exists():
        print(f"Loading cached graph from {graph_path}...", flush=True)
        graph = ox.load_graphml(graph_path)
    else:
        subgraphs = []
        for idx, place in enumerate(places, start=1):
            print(f"[{idx}/{len(places)}] Downloading road graph for: {place}", flush=True)
            subgraphs.append(
                ox.graph.graph_from_place(place, network_type="drive", custom_filter=road_filter)
            )
        merged = nx.compose_all(subgraphs)
        graph = ox.truncate.largest_component(merged, strongly=True)
        print(
            f"Merged largest strongly connected component: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges",
            flush=True,
        )
        graph = ox.routing.add_edge_speeds(
            graph,
            hwy_speeds=city_cfg.get("default_speeds_kph"),
            fallback=float(city_cfg.get("fallback_speed_kph", 25.0)),
        )
        graph = ox.routing.add_edge_travel_times(graph)
        ox.save_graphml(graph, graph_path)
        print(f"Saved graph cache to {graph_path}", flush=True)

    node_ids = np.array(list(graph.nodes), dtype=np.int64)
    lats = np.array([graph.nodes[int(n)]["y"] for n in node_ids], dtype=np.float64)
    lons = np.array([graph.nodes[int(n)]["x"] for n in node_ids], dtype=np.float64)
    mean_lat = float(lats.mean())
    km_lon = _km_per_deg_lon(mean_lat)

    # Project nodes to local km coordinates for balanced spatial KMeans clustering
    coords_km = np.column_stack(((lats - mean_lat) * KM_PER_DEG_LAT, (lons - float(lons.mean())) * km_lon))
    kmeans = KMeans(n_clusters=num_zones, random_state=seed, n_init="auto")
    labels = kmeans.fit_predict(coords_km)

    node_to_zone: dict[int, int] = {int(n): int(lbl) for n, lbl in zip(node_ids, labels)}

    zone_rows: list[dict[str, Any]] = []
    center_nodes: list[int] = []
    node_counts = np.zeros(num_zones, dtype=np.float64)
    intra_speed = float(city_cfg.get("intra_zone_speed_kph", 25.0))
    min_intra = float(city_cfg.get("min_intra_zone_minutes", 2.0))
    intra_times = np.zeros(num_zones, dtype=np.float64)

    for z in range(num_zones):
        mask = labels == z
        z_nodes = node_ids[mask]
        z_coords_km = coords_km[mask]
        node_counts[z] = float(len(z_nodes))

        centroid_km = kmeans.cluster_centers_[z]
        dists_to_centroid = np.sum((z_coords_km - centroid_km) ** 2, axis=1)
        c_node = int(z_nodes[int(np.argmin(dists_to_centroid))])
        center_nodes.append(c_node)

        z_lons = lons[mask]
        z_lats = lats[mask]
        lon_lat_pts = list(zip(z_lons.tolist(), z_lats.tolist()))
        hull = MultiPoint(lon_lat_pts).convex_hull
        if hull.geom_type == "Polygon":
            poly_coords = [[round(float(x), 6), round(float(y), 6)] for x, y in hull.exterior.coords]
        else:
            cx, cy = float(graph.nodes[c_node]["x"]), float(graph.nodes[c_node]["y"])
            poly_coords = [[cx, cy], [cx + 0.005, cy], [cx, cy + 0.005], [cx, cy]]

        area_km2 = float(MultiPoint(z_coords_km.tolist()).convex_hull.area)
        area_km2 = max(area_km2, 1.0)
        radius_km = math.sqrt(area_km2 / math.pi)
        intra_times[z] = max(min_intra, (0.5 * radius_km / intra_speed) * 60.0)

        zone_rows.append(
            {
                "zone_id": z,
                "center_node": c_node,
                "lat": float(graph.nodes[c_node]["y"]),
                "lon": float(graph.nodes[c_node]["x"]),
                "area_km2": area_km2,
                "demand_weight": 0.0,
                "polygon_coords": poly_coords,
            }
        )

    # Shortest paths from every zone centre
    print(f"Computing shortest paths across {num_zones} zones...", flush=True)
    matrix = np.zeros((num_zones, num_zones), dtype=np.float64)
    polylines: dict[str, list[list[float]]] = {}
    for i, src_node in enumerate(center_nodes):
        lengths_sec, paths = nx.single_source_dijkstra(graph, src_node, weight="travel_time")
        for j, dst_node in enumerate(center_nodes):
            if i == j:
                matrix[i, j] = intra_times[i]
                polylines[f"{i}_{j}"] = [[zone_rows[i]["lon"], zone_rows[i]["lat"]]] * 2
            else:
                matrix[i, j] = float(lengths_sec[dst_node]) / 60.0
                polylines[f"{i}_{j}"] = _extract_route_coords(graph, paths[dst_node])

    print("Querying hospitals and ambulance stations from OSM (single bbox)...", flush=True)
    bbox = (float(lons.min()), float(lats.min()), float(lons.max()), float(lats.max()))
    hospitals, stations = _query_osm_facilities_bbox(bbox, graph, node_to_zone, timeout_sec=45)
    if not hospitals:
        # Fallback if OSM query returns nothing
        hospitals = [
            {
                "id": "hosp_0",
                "name": "Central Hospital",
                "node_id": center_nodes[0],
                "lat": zone_rows[0]["lat"],
                "lon": zone_rows[0]["lon"],
                "zone_id": 0,
            }
        ]

    # Demand proxy weights: road node density + hospital presence
    hosp_counts = np.zeros(num_zones, dtype=np.float64)
    for h in hospitals:
        hosp_counts[int(h["zone_id"])] += 1.0
    raw_weights = node_counts + 25.0 * hosp_counts
    norm_weights = raw_weights / raw_weights.sum()
    for z in range(num_zones):
        zone_rows[z]["demand_weight"] = float(norm_weights[z])

    if len(stations) < 3:
        existing_zones = {int(s["zone_id"]) for s in stations}
        for z in np.argsort(-norm_weights):
            z_int = int(z)
            if z_int not in existing_zones:
                stations.append(
                    {
                        "id": f"stn_{len(stations)}",
                        "name": f"Standby Station Zone {z_int}",
                        "node_id": center_nodes[z_int],
                        "lat": zone_rows[z_int]["lat"],
                        "lon": zone_rows[z_int]["lon"],
                        "zone_id": z_int,
                    }
                )
                existing_zones.add(z_int)
            if len(stations) >= min(10, num_zones):
                break

    city = CityModel(
        zones=pd.DataFrame(zone_rows),
        travel_time_matrix=matrix,
        route_polylines=polylines,
        hospitals=hospitals,
        stations=stations,
        meta={
            "name": city_cfg.get("name", "Delhi NCR"),
            "synthetic": False,
            "num_zones": num_zones,
            "places": places,
            "seed": seed,
            "num_graph_nodes": int(graph.number_of_nodes()),
            "num_graph_edges": int(graph.number_of_edges()),
        },
    )
    city.save(cache_dir)
    return city


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load YAML configuration file."""
    with Path(config_path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or load the CityModel (synthetic or Delhi NCR).")
    parser.add_argument("--config", default="config/default.yaml", help="Path to YAML config file.")
    parser.add_argument("--synthetic", action="store_true", help="Build a synthetic grid city instead of downloading OSM.")
    parser.add_argument("--force", action="store_true", help="Force rebuild even if cached files exist.")
    parser.add_argument("--out", default=None, help="Optional output directory override.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.synthetic:
        city = build_synthetic_city(seed=int(cfg["city"].get("seed", 42)))
        out_dir = Path(args.out or Path(cfg["city"]["cache_dir"]) / "synthetic")
        city.save(out_dir)
    else:
        if args.out:
            cfg["city"]["cache_dir"] = args.out
        city = build_delhi_ncr_city(cfg, force=args.force)

    print(json.dumps(city.summary(), indent=2))


if __name__ == "__main__":
    main()
