"""
IMCITS — NetworkX Spatial-Temporal Camera Graph & Data-Driven Trajectory
Prediction
===============================================================================

1. Spatial-Temporal Camera Network Graph:
   - Models camera coverage zones and transition paths as a directed graph.
   - Flow Topology: cam-iriun-01 (Shahzeb Mobile) -> cam-laptop-01 (Laptop Webcam) -> cam-iriun-02 (Aimal Mobile)

2. Per-Person Trajectory Tracking:
   - Tracks camera-level visit history for every assigned Person ID.
   - Learns REAL transition probabilities/travel times as people move
     between cameras, via trajectory_predictor.TrajectoryPredictionEngine
     (second-order Markov model + learned travel-time statistics). Nothing
     here is hand-typed - the graph's initial weight/prob edge attributes
     only seed the very first predictions before real data accumulates.

3. Multi-Hop Beam-Search Trajectory Forecasting:
   - Predicts the next expected camera, a learned ETA, and the top-K most
     likely complete future paths through the topology.
"""

from __future__ import annotations

import time
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any

import networkx as nx

from trajectory_prediction import TrajectoryPredictionEngine, TrajectoryPrediction

logger = logging.getLogger(__name__)


@dataclass
class SightingRecord:
    person_id: str
    camera_id: str
    camera_name: str
    confidence: float
    timestamp: float = field(default_factory=time.time)


@dataclass
class PersonTrajectoryTrack:
    person_id: str
    sightings: List[SightingRecord] = field(default_factory=list)
    current_camera_id: Optional[str] = None
    current_camera_name: Optional[str] = None
    predicted_next_id: Optional[str] = None
    predicted_next_name: Optional[str] = None
    predicted_transit_time: float = 0.0
    predicted_probability: float = 0.0
    predicted_path_chain: List[str] = field(default_factory=list)
    # NEW: top-K beam-search paths, e.g.
    # [{"path": [...], "path_names": [...], "probability": 0.61}, ...]
    predicted_top_paths: List[dict] = field(default_factory=list)
    last_seen_time: float = 0.0


class CameraGraphTracker:
    """
    Spatial-Temporal Camera Topology & Data-Driven Trajectory Forecasting.
    """

    def __init__(self, model_persist_path: str = "trajectory_prediction_model.json") -> None:
        self.graph = nx.DiGraph()
        self.tracks: Dict[str, PersonTrajectoryTrack] = {}
        self.predictor = TrajectoryPredictionEngine(persist_path=model_persist_path)
        self._seeded = False

    def setup_default_topology(self) -> None:
        """
        Builds 3-camera spatial topology (iriun-01 -> laptop-01 -> iriun-02).
        The weight/prob values below are ONLY a warm-start prior for the
        learned model (see predictor.seed_from_graph) - they stop mattering
        within a handful of real observed transitions.
        """
        self.graph.clear()

        self.graph.add_node("cam-iriun-01", name="Shahzeb Mobile", zone="Zone A - Entry / Mobile 1")
        self.graph.add_node("cam-laptop-01", name="Laptop Webcam", zone="Zone B - Main Terminal")
        self.graph.add_node("cam-iriun-02", name="Aimal Mobile", zone="Zone C - Exit Corridor / Mobile 2")
        self.graph.add_node("cam-exit-01", name="Exit Security Gate", zone="Zone D - Outer Gate")

        self.graph.add_edge("cam-iriun-01", "cam-laptop-01", weight=4.0, prob=0.85)
        self.graph.add_edge("cam-iriun-01", "cam-iriun-02", weight=9.0, prob=0.15)
        self.graph.add_edge("cam-laptop-01", "cam-iriun-02", weight=5.0, prob=0.85)
        self.graph.add_edge("cam-laptop-01", "cam-iriun-01", weight=4.0, prob=0.15)
        self.graph.add_edge("cam-iriun-02", "cam-exit-01", weight=6.0, prob=0.90)
        self.graph.add_edge("cam-iriun-02", "cam-laptop-01", weight=5.0, prob=0.10)

        logger.info("Initialized 3-Camera Spatial-Temporal Topology (NetworkX):")
        for u, v, data in self.graph.edges(data=True):
            logger.info(
                f"  Edge: {self.graph.nodes[u]['name']} -> {self.graph.nodes[v]['name']} "
                f"(seed ETA: {data['weight']}s | seed Prob: {int(data['prob']*100)}%)"
            )

        # Warm-start the learned model from these seed values so the very
        # first predictions aren't uniform-random. Real observations from
        # record_sighting() quickly take over.
        if not self._seeded:
            self.predictor.seed_from_graph(self.graph)
            self._seeded = True

    def record_sighting(
        self,
        person_id: str,
        camera_id: str,
        camera_name: str,
        confidence: float,
    ) -> PersonTrajectoryTrack:
        """
        Logs a person sighting, updates their trajectory history, feeds the
        learned prediction model, and forecasts their next location.
        """
        now = time.time()
        record = SightingRecord(
            person_id=person_id, camera_id=camera_id, camera_name=camera_name,
            confidence=confidence, timestamp=now,
        )

        if person_id not in self.tracks:
            self.tracks[person_id] = PersonTrajectoryTrack(person_id=person_id)

        track = self.tracks[person_id]
        track.sightings.append(record)
        track.current_camera_id = camera_id
        track.current_camera_name = camera_name
        track.last_seen_time = now

        # Feed the learned model. This is a no-op while the person is still
        # inside the same camera-level visit (see TrajectoryHistory) - it
        # only fires, and only learns, the moment a real transition happens.
        self.predictor.record_sighting(person_id, camera_id, confidence=confidence, timestamp=now)

        prediction = self.predictor.predict(person_id, self.graph)
        self._apply_prediction(track, prediction)
        return track

    def _apply_prediction(self, track: PersonTrajectoryTrack, prediction: Optional[TrajectoryPrediction]) -> None:
        if prediction is None or prediction.next_camera is None:
            track.predicted_next_id = None
            track.predicted_next_name = None
            track.predicted_transit_time = 0.0
            track.predicted_probability = 0.0
            track.predicted_path_chain = []
            track.predicted_top_paths = []
            return

        track.predicted_next_id = prediction.next_camera
        track.predicted_next_name = prediction.next_camera_name
        track.predicted_transit_time = prediction.eta_seconds or 0.0
        track.predicted_probability = prediction.next_camera_probability / 100.0
        track.predicted_path_chain = (
            prediction.paths[0]["path_names"] if prediction.paths
            else [track.current_camera_name, prediction.next_camera_name]
        )
        track.predicted_top_paths = prediction.paths

    def forecast_trajectory(
        self, current_camera_id: str, previous_camera_id: Optional[str] = None
    ) -> Tuple[Optional[str], Optional[str], float, float, List[str]]:
        """
        Kept for backward compatibility with any caller that queries a
        forecast directly instead of via record_sighting(). Delegates to
        the learned model instead of reading hard-coded edge attributes.
        previous_camera_id is optional - pass it when known for a proper
        second-order lookup; omitting it falls back to a first-order guess.
        """
        if not self.graph.has_node(current_camera_id):
            return None, None, 0.0, 0.0, []

        candidates = list(self.graph.successors(current_camera_id))
        if not candidates:
            return None, None, 0.0, 0.0, [current_camera_id]

        dist = self.predictor.markov.distribution(previous_camera_id, current_camera_id, candidates)
        best = max(dist, key=lambda k: dist[k])
        prob = dist[best]
        stats = self.predictor.travel_time.stats(current_camera_id, best)
        eta = stats["mean_time"] if stats else 4.0

        next_name = self.graph.nodes[best].get("name", best)
        paths = self.predictor.beam_search.search(self.graph, previous_camera_id, current_camera_id)
        readable_chain = (
            paths[0]["path_names"] if paths
            else [self.graph.nodes[current_camera_id].get("name", current_camera_id), next_name]
        )
        return best, next_name, eta, prob, readable_chain