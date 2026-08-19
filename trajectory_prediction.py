"""
trajectory_predictor.py — Data-driven second-order Markov + beam-search
future-path prediction for the camera topology graph.

Nothing here is hard-coded: transition probabilities, travel times, and
multi-hop path probabilities are all learned online from real cross-camera
re-identification events (record_sighting -> collapsed camera-level visits
-> transition observations). The NetworkX topology graph is only used to
enumerate which transitions are structurally *possible* (which cameras a
person could physically move between) - camera_graph_tracker's default
topology weight/prob values are used only as a one-time warm-start PRIOR
so the first few predictions aren't uniform-random; real observations take
over almost immediately (see seed_from_graph).

Components (matches the required architecture):
    TrajectoryHistory          -> per-person camera-level visit sequence
    SecondOrderMarkovModel     -> P(next | previous, current), online-learned
    TravelTimeStats            -> mean/median/std/sample_count per edge
    BeamSearchPathPredictor    -> top-K most likely complete future paths
    TrajectoryPredictionEngine -> ties all of the above together
"""

from __future__ import annotations

import os
import json
import math
import time
import logging
import statistics
import threading
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any

logger = logging.getLogger(__name__)


# ─────────────────────── per-person camera-level history ───────────────────────

@dataclass
class CameraVisit:
    camera_id: str
    first_seen: float
    last_seen: float


class TrajectoryHistory:
    """
    Collapses raw per-frame sightings into camera-level visits per person:
    C1,C1,C1,C2,C2,C3  ->  [C1@t0, C2@t9, C3@t16]
    """

    def __init__(self):
        self._visits: Dict[str, List[CameraVisit]] = {}

    def add_sighting(self, person_id: str, camera_id: str, timestamp: float) -> Optional[Tuple[CameraVisit, CameraVisit]]:
        """
        Records one raw sighting. Returns (previous_visit, new_visit) the
        moment a person actually moves to a different camera - that's the
        only moment there's a real transition to learn from. Returns None
        for repeat sightings within an ongoing visit (nothing new happened).
        """
        visits = self._visits.setdefault(person_id, [])
        if visits and visits[-1].camera_id == camera_id:
            visits[-1].last_seen = timestamp
            return None

        new_visit = CameraVisit(camera_id=camera_id, first_seen=timestamp, last_seen=timestamp)
        prev_visit = visits[-1] if visits else None
        visits.append(new_visit)
        if len(visits) > 200:  # cap memory per person
            del visits[: len(visits) - 200]
        return (prev_visit, new_visit) if prev_visit is not None else None

    def last_two_cameras(self, person_id: str) -> Tuple[Optional[str], Optional[str]]:
        """(previous_camera, current_camera) - the context the 2nd-order model needs."""
        visits = self._visits.get(person_id, [])
        if not visits:
            return None, None
        curr = visits[-1].camera_id
        prev = visits[-2].camera_id if len(visits) >= 2 else None
        return prev, curr

    def visits(self, person_id: str) -> List[CameraVisit]:
        return list(self._visits.get(person_id, []))


def _daypart(ts: float) -> str:
    hour = datetime.fromtimestamp(ts).hour
    if 5 <= hour < 11:
        return "morning"
    if 11 <= hour < 17:
        return "afternoon"
    if 17 <= hour < 22:
        return "evening"
    return "night"


# ─────────────────────────── second-order Markov model ───────────────────────────

class SecondOrderMarkovModel:
    """
    Learns P(next_camera | previous_camera, current_camera) online from
    real transitions, with additive (Laplace) smoothing so an unseen
    transition never gets probability zero. Falls back to a first-order
    context (previous_camera=None) for the very first hop of someone's
    trajectory, when there isn't a "previous" camera yet.

    An optional time-of-day layer keyed by (prev, curr, daypart) is
    blended in once it has enough of its own samples (section 9 of the
    spec: temporal context, added incrementally on top of the base model).
    """

    def __init__(self, smoothing_alpha: float = 0.5, temporal_blend_min_samples: float = 5.0):
        self.alpha = smoothing_alpha
        self.temporal_blend_min_samples = temporal_blend_min_samples
        self.counts: Dict[Tuple[Optional[str], str], Dict[str, float]] = {}
        self.temporal_counts: Dict[Tuple[Optional[str], str, str], Dict[str, float]] = {}

    def observe(self, prev: Optional[str], curr: str, nxt: str, timestamp: Optional[float] = None, weight: float = 1.0):
        if curr == nxt:
            return
        weight = max(0.0, float(weight))
        if weight <= 0:
            return

        row = self.counts.setdefault((prev, curr), {})
        row[nxt] = row.get(nxt, 0.0) + weight

        ts = timestamp if timestamp is not None else time.time()
        trow = self.temporal_counts.setdefault((prev, curr, _daypart(ts)), {})
        trow[nxt] = trow.get(nxt, 0.0) + weight

    def _smoothed(self, row: Dict[str, float], candidates: List[str]) -> Dict[str, float]:
        n = max(1, len(candidates))
        total = sum(row.get(c, 0.0) for c in candidates) + self.alpha * n
        if total <= 0:
            return {c: 1.0 / n for c in candidates}
        return {c: (row.get(c, 0.0) + self.alpha) / total for c in candidates}

    def distribution(self, prev: Optional[str], curr: str, candidates: List[str], timestamp: Optional[float] = None) -> Dict[str, float]:
        """Smoothed P(next | prev, curr) over candidates, blended with a
        time-of-day-specific distribution once that context has enough
        samples of its own to be trusted."""
        if not candidates:
            return {}

        base_dist = self._smoothed(self.counts.get((prev, curr), {}), candidates)

        ts = timestamp if timestamp is not None else time.time()
        trow = self.temporal_counts.get((prev, curr, _daypart(ts)), {})
        t_samples = sum(trow.get(c, 0.0) for c in candidates)
        if t_samples <= 0:
            return base_dist

        temporal_dist = self._smoothed(trow, candidates)
        lam = t_samples / (t_samples + self.temporal_blend_min_samples)  # 0..1, grows as daypart data accumulates
        blended = {c: lam * temporal_dist[c] + (1 - lam) * base_dist[c] for c in candidates}
        z = sum(blended.values()) or 1.0
        return {c: v / z for c, v in blended.items()}

    def sample_count(self, prev: Optional[str], curr: str, nxt: str) -> float:
        return self.counts.get((prev, curr), {}).get(nxt, 0.0)

    def seed_prior(self, prev: Optional[str], curr: str, nxt: str, prior_weight: float):
        """Warm-start with a small number of pseudo-observations derived
        from the topology graph's initial edge probability, so the very
        first predictions aren't just uniform-random. A handful of real
        observations will quickly outweigh this."""
        self.observe(prev, curr, nxt, weight=prior_weight)

    def to_json(self) -> dict:
        return {
            "alpha": self.alpha,
            "counts": {f"{p or ''}\x1f{c}": row for (p, c), row in self.counts.items()},
            "temporal_counts": {f"{p or ''}\x1f{c}\x1f{d}": row for (p, c, d), row in self.temporal_counts.items()},
        }

    @classmethod
    def from_json(cls, d: dict) -> "SecondOrderMarkovModel":
        obj = cls(smoothing_alpha=d.get("alpha", 0.5))
        for k, row in d.get("counts", {}).items():
            p, c = k.split("\x1f", 1)
            obj.counts[(p or None, c)] = row
        for k, row in d.get("temporal_counts", {}).items():
            p, c, dpart = k.split("\x1f", 2)
            obj.temporal_counts[(p or None, c, dpart)] = row
        return obj


# ─────────────────────────────── travel-time stats ───────────────────────────────

class TravelTimeStats:
    """
    Per-edge OBSERVED transit-time samples -> mean/median/std/sample_count.
    Exactly the stats structure the spec calls for on each graph edge -
    no hard-coded ETA constants anywhere.
    """

    def __init__(self, max_samples_per_edge: int = 500):
        self._samples: Dict[Tuple[str, str], deque] = {}
        self._max = max_samples_per_edge

    def observe(self, from_id: str, to_id: str, seconds: float):
        seconds = max(0.05, float(seconds))
        dq = self._samples.setdefault((from_id, to_id), deque(maxlen=self._max))
        dq.append(seconds)

    def seed_prior(self, from_id: str, to_id: str, seconds: float, n: int = 1):
        for _ in range(n):
            self.observe(from_id, to_id, seconds)

    def stats(self, from_id: str, to_id: str) -> Optional[dict]:
        dq = self._samples.get((from_id, to_id))
        if not dq:
            return None
        values = list(dq)
        return {
            "mean_time": round(statistics.fmean(values), 2),
            "median_time": round(statistics.median(values), 2),
            "std_time": round(statistics.pstdev(values), 2) if len(values) > 1 else 0.0,
            "sample_count": len(values),
        }

    def to_json(self) -> dict:
        return {f"{a}\x1f{b}": list(dq) for (a, b), dq in self._samples.items()}

    @classmethod
    def from_json(cls, d: dict, max_samples_per_edge: int = 500) -> "TravelTimeStats":
        obj = cls(max_samples_per_edge=max_samples_per_edge)
        for k, values in d.items():
            a, b = k.split("\x1f", 1)
            obj._samples[(a, b)] = deque(values, maxlen=max_samples_per_edge)
        return obj


# ────────────────────────────── prediction output ──────────────────────────────

@dataclass
class TrajectoryPrediction:
    person_id: str
    current_camera: Optional[str]
    current_camera_name: Optional[str] = None
    next_camera: Optional[str] = None
    next_camera_name: Optional[str] = None
    next_camera_probability: float = 0.0   # 0-100
    eta_seconds: Optional[float] = None
    eta_std_seconds: Optional[float] = None
    confident: bool = False
    paths: List[dict] = field(default_factory=list)  # [{"path":[...], "path_names":[...], "probability": 0.61}, ...]


# ──────────────────────────── beam-search path predictor ────────────────────────────

class BeamSearchPathPredictor:
    """
    Generates the top-K most likely COMPLETE future paths from the current
    camera, instead of blindly following the single highest-probability
    edge at every step (which misses paths like C1->C2->C1 that only look
    good two hops out).
    """

    def __init__(self, markov: SecondOrderMarkovModel, beam_width: int = 3, max_hops: int = 4, top_k: int = 3):
        self.markov = markov
        self.beam_width = beam_width
        self.max_hops = max_hops
        self.top_k = top_k

    def search(self, graph, prev_camera: Optional[str], current_camera: str, timestamp: Optional[float] = None) -> List[dict]:
        if not graph.has_node(current_camera):
            return []

        @dataclass
        class _Beam:
            log_prob: float
            path: List[str]
            prev: Optional[str]
            curr: str

        beams = [_Beam(log_prob=0.0, path=[current_camera], prev=prev_camera, curr=current_camera)]
        finished: List[_Beam] = []

        for _ in range(self.max_hops):
            next_round: List[_Beam] = []
            for b in beams:
                successors = list(graph.successors(b.curr))
                if not successors:
                    finished.append(b)
                    continue
                dist = self.markov.distribution(b.prev, b.curr, successors, timestamp=timestamp)
                for nxt, p in dist.items():
                    p = max(p, 1e-9)
                    next_round.append(_Beam(log_prob=b.log_prob + math.log(p), path=b.path + [nxt], prev=b.curr, curr=nxt))
            if not next_round:
                break
            next_round.sort(key=lambda x: -x.log_prob)
            beams = next_round[: self.beam_width]

        finished.extend(beams)
        finished.sort(key=lambda x: -x.log_prob)

        names = {n: graph.nodes[n].get("name", n) for n in graph.nodes}
        results, seen = [], set()
        for b in finished:
            key = tuple(b.path)
            if key in seen:
                continue
            seen.add(key)
            results.append({
                "path": b.path,
                "path_names": [names.get(n, n) for n in b.path],
                "probability": round(math.exp(b.log_prob), 4),
            })
            if len(results) >= self.top_k:
                break
        return results


# ─────────────────────────── combined prediction engine ───────────────────────────

class TrajectoryPredictionEngine:
    """
    Ties together per-person camera-level history, the learned
    second-order Markov model, learned travel-time statistics, and
    beam-search path prediction. This is what camera_graph_tracker.py
    calls instead of reading hard-coded weight/prob edge attributes.
    """

    def __init__(
        self,
        persist_path: Optional[str] = None,
        beam_width: int = 3,
        max_hops: int = 4,
        top_k_paths: int = 3,
        min_observations_for_confidence: int = 3,
    ):
        self.history = TrajectoryHistory()
        self.markov = SecondOrderMarkovModel()
        self.travel_time = TravelTimeStats()
        self.beam_search = BeamSearchPathPredictor(self.markov, beam_width=beam_width, max_hops=max_hops, top_k=top_k_paths)
        self._min_obs = min_observations_for_confidence
        self._persist_path = persist_path
        self._lock = threading.Lock()
        self._load()

    def seed_from_graph(self, graph, prior_weight: float = 2.0):
        """
        One-time warm start from the topology graph's initial weight/prob
        edge attributes, so early predictions aren't uniform-random before
        real data exists. Only injects a couple of pseudo-observations per
        edge - real observations dominate within a handful of sightings.
        """
        with self._lock:
            for u, v, data in graph.edges(data=True):
                prob = float(data.get("prob", 0.5))
                weight_sec = float(data.get("weight", 5.0))
                pseudo_count = max(0.5, prior_weight * prob)
                self.markov.seed_prior(None, u, v, prior_weight=pseudo_count)
                if not self.travel_time.stats(u, v):
                    self.travel_time.seed_prior(u, v, weight_sec, n=1)
            self._save()

    def record_sighting(self, person_id: str, camera_id: str, confidence: float = 1.0, timestamp: Optional[float] = None) -> None:
        ts = timestamp if timestamp is not None else time.time()
        with self._lock:
            result = self.history.add_sighting(person_id, camera_id, ts)
            if result is None:
                return  # still inside the same camera-level visit - nothing new to learn

            prev_visit, new_visit = result
            visits = self.history.visits(person_id)
            # 2nd-order context is the camera BEFORE prev_visit
            context_prev = visits[-3].camera_id if len(visits) >= 3 else None
            transit_seconds = new_visit.first_seen - prev_visit.first_seen

            self.markov.observe(context_prev, prev_visit.camera_id, new_visit.camera_id, timestamp=ts, weight=max(0.05, confidence))
            self.travel_time.observe(prev_visit.camera_id, new_visit.camera_id, transit_seconds)
            self._save()

    def predict(self, person_id: str, graph, camera_names: Optional[Dict[str, str]] = None) -> Optional[TrajectoryPrediction]:
        with self._lock:
            prev_cam, curr_cam = self.history.last_two_cameras(person_id)
        if curr_cam is None or not graph.has_node(curr_cam):
            return None

        names = camera_names or {n: graph.nodes[n].get("name", n) for n in graph.nodes}
        candidates = list(graph.successors(curr_cam))

        prediction = TrajectoryPrediction(
            person_id=person_id,
            current_camera=curr_cam,
            current_camera_name=names.get(curr_cam, curr_cam),
        )

        if candidates:
            with self._lock:
                dist = self.markov.distribution(prev_cam, curr_cam, candidates)
            best = max(dist, key=lambda k: dist[k])
            n_obs = self.markov.sample_count(prev_cam, curr_cam, best)
            stats = self.travel_time.stats(curr_cam, best)

            prediction.next_camera = best
            prediction.next_camera_name = names.get(best, best)
            prediction.next_camera_probability = round(dist[best] * 100, 1)
            prediction.confident = n_obs >= self._min_obs
            if stats:
                prediction.eta_seconds = stats["mean_time"]
                prediction.eta_std_seconds = stats["std_time"]

            with self._lock:
                prediction.paths = self.beam_search.search(graph, prev_cam, curr_cam)

        return prediction

    def edge_statistics(self, graph) -> Dict[str, dict]:
        """Learned {probability, mean_time, median_time, std_time,
        sample_count} per edge - for dashboards/debugging. Replaces
        reading graph.edges[...]['prob']/['weight'] directly."""
        out = {}
        with self._lock:
            for u, v in graph.edges():
                candidates = list(graph.successors(u))
                dist = self.markov.distribution(None, u, candidates) if candidates else {}
                stats = self.travel_time.stats(u, v) or {"mean_time": None, "median_time": None, "std_time": None, "sample_count": 0}
                out[f"{u}->{v}"] = {"probability": round(dist.get(v, 0.0) * 100, 1), **stats}
        return out

    # ---------- persistence (same atomic-write pattern as topology.json) ----------

    def _save(self):
        if not self._persist_path:
            return
        try:
            data = {"markov": self.markov.to_json(), "travel_time": self.travel_time.to_json()}
            tmp = self._persist_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            os.replace(tmp, self._persist_path)
        except Exception as e:
            logger.warning(f"Could not persist trajectory prediction model: {e}")

    def _load(self):
        if not self._persist_path or not os.path.isfile(self._persist_path):
            return
        try:
            with open(self._persist_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.markov = SecondOrderMarkovModel.from_json(data.get("markov", {}))
            self.travel_time = TravelTimeStats.from_json(data.get("travel_time", {}))
            self.beam_search.markov = self.markov
            logger.info(f"Loaded learned trajectory prediction model from {self._persist_path}")
        except Exception as e:
            logger.warning(f"Could not load trajectory prediction model from {self._persist_path}: {e}")