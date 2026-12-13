"""Event-driven ambulance dispatch and repositioning simulator with smooth polyline motion records."""

from __future__ import annotations

import argparse
import heapq
import json
import math
from collections import deque
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.city import CityModel, build_synthetic_city, load_config
from src.demand import Call, DemandGenerator


class AmbulanceStatus(str, Enum):
    """Lifecycle states of an ambulance unit."""

    IDLE = "idle"
    EN_ROUTE_CALL = "en_route_call"
    ON_SCENE = "on_scene"
    TO_HOSPITAL = "to_hospital"
    REPOSITIONING = "repositioning"


@dataclass
class ActiveTrip:
    """Timed trip along a road polyline for interpolation and map rendering."""

    start_time: float
    end_time: float
    polyline: list[list[float]]
    src_zone: int
    dst_zone: int
    mode: str


@dataclass
class Ambulance:
    """Mutable state of a single ambulance unit."""

    unit_id: int
    home_station_zone: int
    zone_id: int
    status: AmbulanceStatus = AmbulanceStatus.IDLE
    busy_until: float = 0.0
    assigned_call_id: int | None = None
    trip_seq: int = 0
    active_trip: ActiveTrip | None = None
    reposition_moves_used: int = 0
    pos: list[float] | None = None


@dataclass(frozen=True)
class Decision:
    """Decision requested by the simulator from a dispatch/repositioning policy."""

    kind: str  # "dispatch", "reposition", or "queue_dispatch"
    time_min: float
    call_id: int | None
    call_zone: int | None
    unit_id: int | None
    unit_zone: int | None
    available_units: list[int]
    queued_call_ids: list[int] | None = None


@dataclass(frozen=True)
class DispatchOutcome:
    """Immediate outcome computed when a call is assigned to an ambulance."""

    call_id: int
    unit_id: int
    queue_wait_min: float
    travel_min: float
    response_time_min: float
    met_target: bool
    redirected: bool
    priority: int = 1


@dataclass(frozen=True)
class RepositionOutcome:
    """Outcome recorded when a unit is assigned a standby zone."""

    unit_id: int
    src_zone: int
    dst_zone: int
    travel_min: float


@dataclass
class StepResult:
    """Result returned by Simulator.step(action)."""

    decision: Decision | None
    done: bool
    dispatch_outcomes: list[DispatchOutcome] = field(default_factory=list)
    reposition_outcome: RepositionOutcome | None = None


@dataclass
class SimMetrics:
    """Summary metrics for a completed simulation episode."""

    num_calls: int
    num_served: int
    mean_response_min: float
    p90_response_min: float
    share_within_target: float
    mean_queue_wait_min: float
    total_reposition_min: float
    num_repositions: int
    num_redirects: int
    response_times: list[float]
    critical_mean_response_min: float = 0.0
    critical_share_within_target: float = 0.0
    standard_mean_response_min: float = 0.0
    standard_share_within_target: float = 0.0
    num_critical: int = 0
    num_standard: int = 0


def distribute_initial_zones(city: CityModel, fleet_size: int) -> list[int]:
    """Spread initial ambulance placements evenly across distinct city zones via farthest-point sampling."""
    if fleet_size <= 0 or city.num_zones <= 0:
        return []

    weights = city.zones["demand_weight"].to_numpy(dtype=np.float64)
    first_zone = int(np.argmax(weights))
    chosen: list[int] = [first_zone]
    chosen_set = {first_zone}

    target_unique = min(int(fleet_size), city.num_zones)
    matrix = city.travel_time_matrix
    while len(chosen) < target_unique:
        best_zone = -1
        best_key: tuple[float, float, int] | None = None
        for cand in range(city.num_zones):
            if cand in chosen_set:
                continue
            min_dist = min(float(matrix[cand, c]) for c in chosen)
            key = (-min_dist, -float(weights[cand]), cand)
            if best_key is None or key < best_key:
                best_key = key
                best_zone = cand
        chosen.append(best_zone)
        chosen_set.add(best_zone)

    return [chosen[i % len(chosen)] for i in range(int(fleet_size))]


def _points_close(p1: list[float], p2: list[float], tol: float = 1e-6) -> bool:
    """Return True when two [lon, lat] coordinates coincide within tol degrees."""
    return abs(p1[0] - p2[0]) <= tol and abs(p1[1] - p2[1]) <= tol


def _approx_dist_sq(p1: list[float], p2: list[float]) -> float:
    """Return cos(lat)-scaled squared degree distance between two [lon, lat] coordinates."""
    cos_lat = math.cos(math.radians(0.5 * (p1[1] + p2[1])))
    dx = (p1[0] - p2[0]) * cos_lat
    dy = p1[1] - p2[1]
    return dx * dx + dy * dy


def _attach_start_pos(cur_pos: list[float], base_poly: list[list[float]]) -> list[list[float]]:
    """Anchor base_poly continuously at cur_pos, joining the closest onward vertex without backtracking."""
    start = [float(cur_pos[0]), float(cur_pos[1])]
    pts = [[float(p[0]), float(p[1])] for p in base_poly]
    if not pts:
        return [start, list(start)]
    if _points_close(start, pts[0]):
        return pts
    if all(_points_close(p, pts[0]) for p in pts):
        return [start, pts[-1]]
    best_idx = min(range(len(pts)), key=lambda i: _approx_dist_sq(start, pts[i]))
    trimmed = pts[best_idx:]
    if _points_close(start, trimmed[0]) and len(trimmed) >= 2:
        return trimmed
    return [start] + trimmed


def _attach_end_pos(base_poly: list[list[float]], end_pos: list[float]) -> list[list[float]]:
    """Anchor base_poly end smoothly at end_pos, exiting from the closest vertex without overshooting."""
    end = [float(end_pos[0]), float(end_pos[1])]
    pts = [[float(p[0]), float(p[1])] for p in base_poly]
    if not pts:
        return [list(end), end]
    if _points_close(pts[-1], end):
        return pts
    if all(_points_close(p, pts[0]) for p in pts):
        return [pts[0], end]
    best_idx = min(range(len(pts)), key=lambda i: _approx_dist_sq(pts[i], end))
    prefix = pts[: best_idx + 1]
    if _points_close(prefix[-1], end) and best_idx >= 1:
        return prefix
    return prefix + [end]


def interpolate_polyline(polyline: list[list[float]], fraction: float) -> list[float]:
    """Compute arc-length-parameterized [lon, lat] along a polyline for fraction in [0, 1]."""
    if not polyline:
        return [0.0, 0.0]
    if len(polyline) == 1 or fraction <= 0.0:
        return [float(polyline[0][0]), float(polyline[0][1])]
    if fraction >= 1.0:
        return [float(polyline[-1][0]), float(polyline[-1][1])]

    mean_lat = sum(pt[1] for pt in polyline) / len(polyline)
    cos_lat = math.cos(math.radians(mean_lat))

    seg_lengths: list[float] = []
    total_len = 0.0
    for (x0, y0), (x1, y1) in zip(polyline[:-1], polyline[1:]):
        dx = (x1 - x0) * cos_lat
        dy = y1 - y0
        seg_len = math.hypot(dx, dy)
        seg_lengths.append(seg_len)
        total_len += seg_len

    if total_len <= 1e-12:
        return [float(polyline[0][0]), float(polyline[0][1])]

    target_dist = fraction * total_len
    accum = 0.0
    for (x0, y0), (x1, y1), seg_len in zip(polyline[:-1], polyline[1:], seg_lengths):
        if accum + seg_len >= target_dist and seg_len > 1e-12:
            local_frac = (target_dist - accum) / seg_len
            return [
                float(x0 + local_frac * (x1 - x0)),
                float(y0 + local_frac * (y1 - y0)),
            ]
        accum += seg_len
    return [float(polyline[-1][0]), float(polyline[-1][1])]


class Simulator:
    """Event-driven ambulance simulator using Python heapq and zone-matrix travel times."""

    def __init__(
        self,
        city: CityModel,
        calls: list[Call],
        fleet_size: int = 20,
        target_response_minutes: float = 8.0,
        allow_repositioning: bool = False,
        allow_queue_dispatch: bool = False,
        max_reposition_moves_per_job: int = 1,
        drain_queue_at_end: bool = True,
        window_end_min: float | None = None,
        record_events: bool = False,
        initial_zones: list[int] | None = None,
        standard_target_response_minutes: float = 15.0,
        start_hour: float = 17.0,
        traffic_curve: list[float] | np.ndarray | None = None,
        traffic_scale: float = 1.0,
    ) -> None:
        if fleet_size < 1:
            raise ValueError("fleet_size must be at least 1")
        if initial_zones is not None and len(initial_zones) != fleet_size:
            raise ValueError("initial_zones length must match fleet_size")

        self.city = city
        self.calls = sorted(calls, key=lambda c: c.time_min)
        self.calls_by_id: dict[int, Call] = {c.call_id: c for c in self.calls}
        self.fleet_size = int(fleet_size)
        self.target_response_minutes = float(target_response_minutes)
        self.standard_target_response_minutes = float(standard_target_response_minutes)
        self.start_hour = float(start_hour)
        if traffic_curve is not None:
            arr = np.asarray(traffic_curve, dtype=np.float64)
            if arr.shape != (24,):
                raise ValueError(f"traffic_curve must have 24 entries, got {arr.shape}")
            self.traffic_curve: np.ndarray | None = arr
        else:
            self.traffic_curve = None
        self.traffic_scale = float(traffic_scale)
        self.allow_repositioning = bool(allow_repositioning)
        self.allow_queue_dispatch = bool(allow_queue_dispatch)
        self.max_reposition_moves_per_job = int(max_reposition_moves_per_job)
        self.drain_queue_at_end = bool(drain_queue_at_end)
        self.window_end_min = float(window_end_min) if window_end_min is not None else None
        self.record_events = bool(record_events)
        self.initial_zones = list(initial_zones) if initial_zones is not None else None

        self.now: float = 0.0
        self._seq: int = 0
        self._heap: list[tuple[float, int, str, Any]] = []
        self.ambulances: list[Ambulance] = []
        self.pending_queue: deque[Call] = deque()
        self.events: list[dict[str, Any]] = []

        self._arrived_call_ids: set[int] = set()
        self._served_outcomes: list[DispatchOutcome] = []
        self._all_dispatch_outcomes: list[DispatchOutcome] = []
        self._step_dispatch_outcomes: list[DispatchOutcome] = []
        self._total_reposition_min: float = 0.0
        self._num_repositions: int = 0
        self._num_redirects: int = 0
        self._pending_decision: Decision | None = None
        self._pending_call: Call | None = None
        self._done: bool = False

    def _push_event(self, time_min: float, event_type: str, payload: Any) -> None:
        if time_min < self.now - 1e-9:
            raise AssertionError(f"Attempted to schedule event backwards in time: {time_min} < {self.now}")
        self._seq += 1
        heapq.heappush(self._heap, (float(time_min), self._seq, event_type, payload))

    def _emit_event(self, event_type: str, **payload: Any) -> None:
        if self.record_events:
            self.events.append({"type": event_type, "time_min": float(self.now), **payload})

    def _all_calls_arrived(self) -> bool:
        return len(self._arrived_call_ids) >= len(self.calls)

    def reset(self) -> Decision | None:
        """Reset simulation state to t=0, schedule call arrivals, and advance to the first decision."""
        self.now = 0.0
        self._seq = 0
        self._heap = []
        self.pending_queue.clear()
        self.events = []
        self._arrived_call_ids = set()
        self._served_outcomes = []
        self._all_dispatch_outcomes = []
        self._step_dispatch_outcomes = []
        self._total_reposition_min = 0.0
        self._num_repositions = 0
        self._num_redirects = 0
        self._pending_decision = None
        self._pending_call = None
        self._done = False

        if self.initial_zones is not None:
            start_zones = self.initial_zones
        else:
            start_zones = distribute_initial_zones(self.city, self.fleet_size)

        self.ambulances = [
            Ambulance(
                unit_id=i,
                home_station_zone=z,
                zone_id=z,
                pos=[float(self.city.zones.iloc[z]["lon"]), float(self.city.zones.iloc[z]["lat"])],
            )
            for i, z in enumerate(start_zones)
        ]

        for call in self.calls:
            self._push_event(call.time_min, "CALL_ARRIVAL", call.call_id)

        return self._advance_until_decision()

    def available_unit_ids(self) -> list[int]:
        """Return IDs of units currently available for dispatch (IDLE or REPOSITIONING)."""
        return [
            a.unit_id
            for a in self.ambulances
            if a.status in (AmbulanceStatus.IDLE, AmbulanceStatus.REPOSITIONING)
        ]

    def unit_position_and_zone(self, unit_id: int, time_min: float | None = None) -> tuple[list[float], int]:
        """Return current [lon, lat] and snapped zone_id for a unit at time_min."""
        t = self.now if time_min is None else float(time_min)
        unit = self.ambulances[int(unit_id)]
        if unit.status == AmbulanceStatus.REPOSITIONING and unit.active_trip is not None:
            trip = unit.active_trip
            dur = trip.end_time - trip.start_time
            frac = 1.0 if dur <= 1e-12 else max(0.0, min(1.0, (t - trip.start_time) / dur))
            pos = interpolate_polyline(trip.polyline, frac)
            snapped_zone = self.city.nearest_zone(pos[1], pos[0])
            return pos, snapped_zone
        if unit.pos is not None:
            return [float(unit.pos[0]), float(unit.pos[1])], unit.zone_id
        row = self.city.zones.iloc[unit.zone_id]
        return [float(row["lon"]), float(row["lat"])], unit.zone_id

    def traffic_multiplier(self, time_min: float | None = None) -> float:
        """Return road travel-time multiplier at time_min based on time-of-day curve and scenario scale."""
        t = self.now if time_min is None else float(time_min)
        base_mult = 1.0
        if self.traffic_curve is not None:
            hour_idx = int((self.start_hour + t / 60.0) % 24.0)
            base_mult = float(self.traffic_curve[hour_idx])
        return max(0.25, base_mult * self.traffic_scale)

    def effective_travel_time(self, src_zone: int, dst_zone: int, time_min: float | None = None) -> float:
        """Compute traffic-adjusted travel time in minutes between two zones."""
        return self.city.travel_time(src_zone, dst_zone) * self.traffic_multiplier(time_min)

    def travel_time_to_zone(self, unit_id: int, target_zone: int) -> float:
        """Compute simulator travel time in minutes from unit's current (possibly interpolated) zone to target_zone."""
        _, cur_zone = self.unit_position_and_zone(unit_id, self.now)
        return self.effective_travel_time(cur_zone, target_zone, self.now)

    def _assign_call(self, unit_id: int, call: Call) -> DispatchOutcome:
        """Assign a call to an available unit, handling mid-trip redirection cleanly."""
        unit = self.ambulances[int(unit_id)]
        if unit.status not in (AmbulanceStatus.IDLE, AmbulanceStatus.REPOSITIONING):
            raise ValueError(f"Unit {unit_id} is not available (status={unit.status.value})")

        redirected = unit.status == AmbulanceStatus.REPOSITIONING
        cur_pos, cur_zone = self.unit_position_and_zone(unit.unit_id, self.now)

        unit.trip_seq += 1
        if redirected:
            self._num_redirects += 1
        base_poly = self.city.route_polyline(cur_zone, call.zone_id)
        polyline = _attach_start_pos(cur_pos, base_poly)

        travel_min = self.effective_travel_time(cur_zone, call.zone_id, self.now)
        queue_wait_min = max(0.0, self.now - call.time_min)
        response_time_min = queue_wait_min + travel_min
        call_target = (
            self.target_response_minutes if call.priority == 1 else self.standard_target_response_minutes
        )
        met_target = response_time_min <= call_target

        hosp = self.city.nearest_hospital(call.zone_id)
        hosp_travel = self.effective_travel_time(call.zone_id, int(hosp["zone_id"]), self.now + travel_min + call.on_scene_min)
        total_busy_dur = travel_min + call.on_scene_min + hosp_travel + call.dropoff_min

        unit.zone_id = cur_zone
        unit.status = AmbulanceStatus.EN_ROUTE_CALL
        unit.assigned_call_id = call.call_id
        unit.reposition_moves_used = 0
        unit.busy_until = self.now + total_busy_dur
        unit.active_trip = ActiveTrip(
            start_time=self.now,
            end_time=self.now + travel_min,
            polyline=polyline,
            src_zone=cur_zone,
            dst_zone=call.zone_id,
            mode="to_call",
        )

        self._push_event(self.now + travel_min, "ARRIVE_SCENE", (unit.unit_id, call.call_id))
        outcome = DispatchOutcome(
            call_id=call.call_id,
            unit_id=unit.unit_id,
            queue_wait_min=queue_wait_min,
            travel_min=travel_min,
            response_time_min=response_time_min,
            met_target=met_target,
            redirected=redirected,
            priority=call.priority,
        )
        self._all_dispatch_outcomes.append(outcome)
        self._emit_event(
            "trip_started",
            unit_id=unit.unit_id,
            call_id=call.call_id,
            priority=call.priority,
            mode="to_call",
            src_zone=cur_zone,
            dst_zone=call.zone_id,
            start_time=self.now,
            end_time=self.now + travel_min,
            traffic_mult=round(self.traffic_multiplier(self.now), 3),
            polyline=polyline,
            redirected=redirected,
        )
        return outcome

    def _start_reposition(self, unit_id: int, dst_zone: int) -> RepositionOutcome:
        """Start repositioning a free unit to dst_zone (or keep idle if dst_zone == current zone)."""
        unit = self.ambulances[int(unit_id)]
        if unit.status != AmbulanceStatus.IDLE:
            raise ValueError(f"Cannot reposition unit {unit_id} with status {unit.status.value}")

        src_zone = unit.zone_id
        dst_z = int(dst_zone)
        if not (0 <= dst_z < self.city.num_zones):
            raise ValueError(f"Invalid standby zone {dst_z}")

        if dst_z == src_zone or unit.reposition_moves_used >= self.max_reposition_moves_per_job:
            return RepositionOutcome(unit_id=unit.unit_id, src_zone=src_zone, dst_zone=src_zone, travel_min=0.0)

        travel_min = self.effective_travel_time(src_zone, dst_z, self.now)
        cur_pos, _ = self.unit_position_and_zone(unit.unit_id, self.now)
        polyline = _attach_start_pos(cur_pos, self.city.route_polyline(src_zone, dst_z))
        unit.trip_seq += 1
        unit.status = AmbulanceStatus.REPOSITIONING
        unit.reposition_moves_used += 1
        unit.busy_until = self.now + travel_min
        unit.active_trip = ActiveTrip(
            start_time=self.now,
            end_time=self.now + travel_min,
            polyline=polyline,
            src_zone=src_zone,
            dst_zone=dst_z,
            mode="reposition",
        )
        self._total_reposition_min += travel_min
        self._num_repositions += 1
        self._push_event(self.now + travel_min, "ARRIVE_STANDBY", (unit.unit_id, unit.trip_seq, dst_z))
        self._emit_event(
            "trip_started",
            unit_id=unit.unit_id,
            call_id=None,
            mode="reposition",
            src_zone=src_zone,
            dst_zone=dst_z,
            start_time=self.now,
            end_time=self.now + travel_min,
            polyline=polyline,
            redirected=False,
        )
        return RepositionOutcome(unit_id=unit.unit_id, src_zone=src_zone, dst_zone=dst_z, travel_min=travel_min)

    def _pop_next_queued_call(self) -> Call:
        """Pop the highest-urgency queued call (Critical priority=1 before Standard priority=2, FIFO within tier)."""
        best_idx = 0
        best_priority = self.pending_queue[0].priority
        for idx, queued_call in enumerate(self.pending_queue):
            if queued_call.priority < best_priority:
                best_priority = queued_call.priority
                best_idx = idx
                if best_priority <= 1:
                    break
        if best_idx == 0:
            return self.pending_queue.popleft()
        chosen = self.pending_queue[best_idx]
        del self.pending_queue[best_idx]
        return chosen

    def _advance_until_decision(self) -> Decision | None:
        """Process heapq events until a policy decision is needed or the simulation finishes."""
        while self._heap:
            next_time = self._heap[0][0]
            if not self.drain_queue_at_end and self.window_end_min is not None and next_time > self.window_end_min:
                break

            event_time, _, event_type, payload = heapq.heappop(self._heap)
            if event_time < self.now - 1e-9:
                raise AssertionError(f"Time moved backwards: {event_time} < {self.now}")
            self.now = max(self.now, event_time)

            if event_type == "CALL_ARRIVAL":
                call = self.calls_by_id[int(payload)]
                self._arrived_call_ids.add(call.call_id)
                self._emit_event(
                    "call_created",
                    call_id=call.call_id,
                    zone_id=call.zone_id,
                    priority=call.priority,
                )

                avail = self.available_unit_ids()
                if avail:
                    self._pending_call = call
                    self._pending_decision = Decision(
                        kind="dispatch",
                        time_min=self.now,
                        call_id=call.call_id,
                        call_zone=call.zone_id,
                        unit_id=None,
                        unit_zone=None,
                        available_units=avail,
                    )
                    return self._pending_decision
                self.pending_queue.append(call)

            elif event_type == "ARRIVE_SCENE":
                unit_id, call_id = payload
                unit = self.ambulances[int(unit_id)]
                call = self.calls_by_id[int(call_id)]
                if unit.active_trip and unit.active_trip.polyline:
                    end_pos = [float(unit.active_trip.polyline[-1][0]), float(unit.active_trip.polyline[-1][1])]
                else:
                    z_row = self.city.zones.iloc[call.zone_id]
                    end_pos = [float(z_row["lon"]), float(z_row["lat"])]
                unit.zone_id = call.zone_id
                unit.pos = end_pos
                unit.status = AmbulanceStatus.ON_SCENE
                unit.active_trip = None
                outcome = next(
                    (o for o in reversed(self._all_dispatch_outcomes) if o.call_id == call.call_id),
                    None,
                )
                if outcome is not None:
                    self._served_outcomes.append(outcome)
                self._emit_event(
                    "call_served",
                    call_id=call.call_id,
                    unit_id=unit.unit_id,
                    zone_id=call.zone_id,
                    priority=call.priority,
                    response_time_min=outcome.response_time_min if outcome else None,
                )
                self._push_event(self.now + call.on_scene_min, "FINISH_SCENE", (unit.unit_id, call.call_id))

            elif event_type == "FINISH_SCENE":
                unit_id, call_id = payload
                unit = self.ambulances[int(unit_id)]
                call = self.calls_by_id[int(call_id)]
                hosp = self.city.nearest_hospital(call.zone_id)
                hosp_zone = int(hosp["zone_id"])
                hosp_pos = [float(hosp["lon"]), float(hosp["lat"])]
                hosp_travel = self.effective_travel_time(call.zone_id, hosp_zone, self.now)
                cur_pos, _ = self.unit_position_and_zone(unit.unit_id, self.now)
                base_poly = self.city.route_polyline(call.zone_id, hosp_zone)
                polyline = _attach_end_pos(_attach_start_pos(cur_pos, base_poly), hosp_pos)

                unit.status = AmbulanceStatus.TO_HOSPITAL
                unit.active_trip = ActiveTrip(
                    start_time=self.now,
                    end_time=self.now + hosp_travel,
                    polyline=polyline,
                    src_zone=call.zone_id,
                    dst_zone=hosp_zone,
                    mode="to_hospital",
                )
                self._emit_event(
                    "trip_started",
                    unit_id=unit.unit_id,
                    call_id=call.call_id,
                    mode="to_hospital",
                    src_zone=call.zone_id,
                    dst_zone=hosp_zone,
                    start_time=self.now,
                    end_time=self.now + hosp_travel,
                    polyline=polyline,
                    redirected=False,
                )
                self._push_event(
                    self.now + hosp_travel,
                    "ARRIVE_HOSPITAL",
                    (unit.unit_id, call.call_id, hosp_zone, hosp_pos),
                )

            elif event_type == "ARRIVE_HOSPITAL":
                unit_id, call_id, hosp_zone, hosp_pos = payload
                unit = self.ambulances[int(unit_id)]
                call = self.calls_by_id[int(call_id)]
                unit.zone_id = int(hosp_zone)
                unit.pos = [float(hosp_pos[0]), float(hosp_pos[1])]
                unit.active_trip = None
                self._push_event(self.now + call.dropoff_min, "FINISH_DROPOFF", (unit.unit_id, call.call_id))

            elif event_type == "FINISH_DROPOFF":
                unit_id, _ = payload
                unit = self.ambulances[int(unit_id)]
                unit.assigned_call_id = None
                unit.busy_until = self.now
                unit.status = AmbulanceStatus.IDLE
                unit.active_trip = None

                if self.pending_queue:
                    if self.allow_queue_dispatch and len(self.pending_queue) >= 2:
                        crit_calls = [c for c in self.pending_queue if c.priority == 1]
                        eligible = crit_calls if crit_calls else list(self.pending_queue)
                        if len(eligible) >= 2:
                            self._pending_decision = Decision(
                                kind="queue_dispatch",
                                time_min=self.now,
                                call_id=None,
                                call_zone=None,
                                unit_id=unit.unit_id,
                                unit_zone=unit.zone_id,
                                available_units=self.available_unit_ids(),
                                queued_call_ids=[c.call_id for c in eligible],
                            )
                            return self._pending_decision
                    next_call = self._pop_next_queued_call()
                    outcome = self._assign_call(unit.unit_id, next_call)
                    self._step_dispatch_outcomes.append(outcome)
                else:
                    idle_pos, _ = self.unit_position_and_zone(unit.unit_id, self.now)
                    self._emit_event(
                        "unit_idle",
                        unit_id=unit.unit_id,
                        zone_id=unit.zone_id,
                        lon=float(idle_pos[0]),
                        lat=float(idle_pos[1]),
                    )
                    if (
                        self.allow_repositioning
                        and unit.reposition_moves_used < self.max_reposition_moves_per_job
                        and not self._all_calls_arrived()
                    ):
                        self._pending_decision = Decision(
                            kind="reposition",
                            time_min=self.now,
                            call_id=None,
                            call_zone=None,
                            unit_id=unit.unit_id,
                            unit_zone=unit.zone_id,
                            available_units=self.available_unit_ids(),
                        )
                        return self._pending_decision

            elif event_type == "ARRIVE_STANDBY":
                unit_id, expected_seq, dst_zone = payload
                unit = self.ambulances[int(unit_id)]
                if unit.trip_seq == expected_seq and unit.status == AmbulanceStatus.REPOSITIONING:
                    if unit.active_trip and unit.active_trip.polyline:
                        end_pos = [float(unit.active_trip.polyline[-1][0]), float(unit.active_trip.polyline[-1][1])]
                    else:
                        z_row = self.city.zones.iloc[int(dst_zone)]
                        end_pos = [float(z_row["lon"]), float(z_row["lat"])]
                    unit.zone_id = int(dst_zone)
                    unit.pos = end_pos
                    unit.status = AmbulanceStatus.IDLE
                    unit.active_trip = None
                    unit.busy_until = self.now
                    self._emit_event(
                        "unit_idle",
                        unit_id=unit.unit_id,
                        zone_id=unit.zone_id,
                        lon=float(end_pos[0]),
                        lat=float(end_pos[1]),
                    )

        self._pending_decision = None
        self._pending_call = None
        self._done = True
        return None

    def step(self, action: int) -> StepResult:
        """Apply policy action to the active Decision and advance to the next Decision or completion."""
        if self._done or self._pending_decision is None:
            raise RuntimeError("Simulation has no active decision; call reset() to start a new episode.")

        decision = self._pending_decision
        self._pending_decision = None
        self._step_dispatch_outcomes = []
        reposition_outcome: RepositionOutcome | None = None

        if decision.kind == "dispatch":
            if self._pending_call is None:
                raise RuntimeError("Internal error: dispatch decision missing pending call.")
            call = self._pending_call
            self._pending_call = None
            outcome = self._assign_call(int(action), call)
            self._step_dispatch_outcomes.append(outcome)
        elif decision.kind == "reposition":
            if decision.unit_id is None:
                raise RuntimeError("Internal error: reposition decision missing unit_id.")
            reposition_outcome = self._start_reposition(decision.unit_id, int(action))
        elif decision.kind == "queue_dispatch":
            if decision.unit_id is None:
                raise RuntimeError("Internal error: queue_dispatch decision missing unit_id.")
            chosen_cid = int(action)
            chosen_idx = next(
                (i for i, c in enumerate(self.pending_queue) if c.call_id == chosen_cid),
                None,
            )
            if chosen_idx is None:
                raise ValueError(f"Queued call_id {chosen_cid} not found in pending_queue")
            chosen_call = self.pending_queue[chosen_idx]
            del self.pending_queue[chosen_idx]
            outcome = self._assign_call(decision.unit_id, chosen_call)
            self._step_dispatch_outcomes.append(outcome)
        else:
            raise ValueError(f"Unknown decision kind: {decision.kind}")

        next_decision = self._advance_until_decision()
        return StepResult(
            decision=next_decision,
            done=self._done,
            dispatch_outcomes=list(self._step_dispatch_outcomes),
            reposition_outcome=reposition_outcome,
        )

    def run_policy(
        self,
        dispatch_fn: Callable[["Simulator", Decision], int],
        reposition_fn: Callable[["Simulator", Decision], int] | None = None,
    ) -> SimMetrics:
        """Run a full episode using callable dispatch and optional repositioning policies."""
        decision = self.reset()
        while decision is not None:
            if decision.kind == "dispatch":
                action = dispatch_fn(self, decision)
            elif decision.kind == "reposition":
                if reposition_fn is None:
                    action = int(decision.unit_zone or 0)
                else:
                    action = reposition_fn(self, decision)
            elif decision.kind == "queue_dispatch":
                assert decision.queued_call_ids
                action = int(decision.queued_call_ids[0])
            else:
                raise ValueError(f"Unknown decision kind: {decision.kind}")
            res = self.step(action)
            decision = res.decision
        return self.metrics()

    def metrics(self) -> SimMetrics:
        """Compute aggregate response-time, queue-wait, and repositioning metrics."""
        response_times = [o.response_time_min for o in self._served_outcomes]
        queue_waits = [o.queue_wait_min for o in self._served_outcomes]
        met_flags = [o.met_target for o in self._served_outcomes]

        if response_times:
            mean_resp = float(np.mean(response_times))
            p90_resp = float(np.percentile(response_times, 90))
            share_target = float(np.mean(met_flags))
            mean_wait = float(np.mean(queue_waits))
        else:
            mean_resp = 0.0
            p90_resp = 0.0
            share_target = 1.0
            mean_wait = 0.0

        crit_outcomes = [o for o in self._served_outcomes if o.priority == 1]
        std_outcomes = [o for o in self._served_outcomes if o.priority != 1]
        crit_mean = float(np.mean([o.response_time_min for o in crit_outcomes])) if crit_outcomes else 0.0
        crit_share = float(np.mean([o.met_target for o in crit_outcomes])) if crit_outcomes else 1.0
        std_mean = float(np.mean([o.response_time_min for o in std_outcomes])) if std_outcomes else 0.0
        std_share = float(np.mean([o.met_target for o in std_outcomes])) if std_outcomes else 1.0

        return SimMetrics(
            num_calls=len(self.calls),
            num_served=len(self._served_outcomes),
            mean_response_min=mean_resp,
            p90_response_min=p90_resp,
            share_within_target=share_target,
            mean_queue_wait_min=mean_wait,
            total_reposition_min=float(self._total_reposition_min),
            num_repositions=int(self._num_repositions),
            num_redirects=int(self._num_redirects),
            response_times=response_times,
            critical_mean_response_min=crit_mean,
            critical_share_within_target=crit_share,
            standard_mean_response_min=std_mean,
            standard_share_within_target=std_share,
            num_critical=sum(1 for c in self.calls if c.priority == 1),
            num_standard=sum(1 for c in self.calls if c.priority != 1),
        )


def nearest_free_dispatch(sim: Simulator, decision: Decision) -> int:
    """Standard dispatch rule: choose available unit with minimum travel time to the call zone."""
    assert decision.call_zone is not None
    call_zone = decision.call_zone
    return min(
        decision.available_units,
        key=lambda uid: (sim.travel_time_to_zone(uid, call_zone), uid),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a quick nearest-free simulation.")
    parser.add_argument("--config", default="config/default.yaml", help="Path to YAML config file.")
    parser.add_argument("--city-dir", default=None, help="Path to cached CityModel.")
    parser.add_argument("--scenario", default="normal", help="Demand scenario.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    city_dir = Path(args.city_dir) if args.city_dir else Path(cfg["city"]["cache_dir"])
    if (city_dir / "travel_time_matrix.npy").exists():
        city = CityModel.load(city_dir)
    else:
        city = build_synthetic_city(seed=int(cfg["city"].get("seed", 42)))

    gen = DemandGenerator(cfg)
    calls = gen.generate_calls(city, seed=args.seed, scenario=args.scenario)
    sim_cfg = cfg["sim"]
    sim = Simulator(
        city=city,
        calls=calls,
        fleet_size=int(sim_cfg["fleet_size"]),
        target_response_minutes=float(sim_cfg["target_response_minutes"]),
        allow_repositioning=False,
        drain_queue_at_end=bool(sim_cfg.get("drain_queue_at_end", True)),
    )
    m = sim.run_policy(nearest_free_dispatch)
    payload = asdict(m)
    payload.pop("response_times", None)
    payload["city"] = city.meta.get("name")
    payload["fleet_size"] = sim.fleet_size
    payload["target_response_minutes"] = sim.target_response_minutes
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
