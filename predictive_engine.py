"""
IMCITS — EKF + Markov/HMM Trajectory Prediction Engine
========================================================
Replaces manually-typed edge probabilities/ETAs in the topology dashboard
with learned, data-driven predictions. Nothing here is set by hand from
the UI — every number this module produces comes from data the camera
network actually observed.

Two layers:

1. MarkovHMMLayer — learns P(next_node | current_node) online from real
   observed transitions (a target leaving camera A, later re-identified on
   camera B). Each observation is weighted by the WEAKER of the two
   endpoint face-embedding match confidences: the true physical location
   is the hidden state, each camera match is a noisy observation of it, and
   a shaky low-confidence match barely moves the learned statistics while a
   confident one locks it in. Counts decay with a half-life so the model
   adapts if real foot-traffic patterns change over time instead of being
   stuck with stale data forever.

2. TransitTimeEKF — one small 2-state Extended Kalman Filter per graph
   edge, tracking [level, trend] with a nonlinear (softplus) observation
   model that keeps the estimated transit time strictly positive
   regardless of what the underlying linear state does. Fed with ACTUAL
   elapsed seconds between a confirmed sighting on the source node and the
   next confirmed sighting on the destination node — never typed in.

TrajectoryPredictionEngine combines both and persists learned state to a
JSON file so it survives restarts, exactly like topology.json does for
the graph structure.
"""
from __future__ import annotations

import os
import json
import math
import time
import threading
import logging
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ─────────────────────────────── math helpers ───────────────────────────────
def _softplus(x: float) -> float:
    if x > 20:
        return x
    return math.log1p(math.exp(x))


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _inv_softplus(y: float) -> float:
    y = max(y, 1e-6)
    return math.log(math.expm1(y)) if y < 20 else y


# ─────────────────────────── Extended Kalman Filter ──────────────────────────
class TransitTimeEKF:
    """
    2-state EKF per graph edge:
        state x = [latent_level, trend]
        observed transit time = softplus(latent_level)   <- nonlinear, hence EKF

    softplus keeps the predicted transit time positive no matter what the
    raw latent state does; letting 'trend' drift lets the filter slowly
    track a changing average transit time instead of freezing on the first
    few samples.
    """

    def __init__(self, seed_seconds: float = 5.0,
                 process_var: float = 0.02,
                 trend_process_var: float = 0.001,
                 measurement_var: float = 4.0):
        self.x = [_inv_softplus(seed_seconds), 0.0]
        self.P = [[1.0, 0.0], [0.0, 0.25]]
        self.q = [process_var, trend_process_var]
        self.r = measurement_var
        self.n_updates = 0

    def _predict(self):
        x0 = self.x[0] + self.x[1]
        x1 = self.x[1]
        p00, p01, p10, p11 = self.P[0][0], self.P[0][1], self.P[1][0], self.P[1][1]
        f00 = p00 + p01 + p10 + p11 + self.q[0]
        f01 = p01 + p11
        f10 = p10 + p11
        f11 = p11 + self.q[1]
        self.x = [x0, x1]
        self.P = [[f00, f01], [f10, f11]]

    def update(self, observed_seconds: float):
        """Feed one REAL observed transit time (seconds) between two cameras."""
        observed_seconds = max(0.1, float(observed_seconds))
        self._predict()

        level = self.x[0]
        h = _softplus(level)          # predicted observation
        H = _sigmoid(level)           # Jacobian dh/dlevel — the EKF linearization

        y = observed_seconds - h      # innovation
        p00, p01 = self.P[0][0], self.P[0][1]
        p10, p11 = self.P[1][0], self.P[1][1]
        S = H * H * p00 + self.r
        if S <= 1e-9:
            S = 1e-9
        K0 = (H * p00) / S
        K1 = (H * p10) / S

        self.x[0] += K0 * y
        self.x[1] += K1 * y

        new_p00 = (1 - K0 * H) * p00
        new_p01 = (1 - K0 * H) * p01
        new_p10 = p10 - K1 * H * p00
        new_p11 = p11 - K1 * H * p01
        self.P = [[new_p00, new_p01], [new_p10, new_p11]]

        self.n_updates += 1

    @property
    def mean_seconds(self) -> float:
        return _softplus(self.x[0])

    @property
    def std_seconds(self) -> float:
        H = _sigmoid(self.x[0])
        var = max(1e-6, H * H * self.P[0][0])
        return math.sqrt(var)

    def to_json(self) -> dict:
        return {"x": self.x, "P": self.P, "n": self.n_updates}

    @classmethod
    def from_json(cls, d: dict) -> "TransitTimeEKF":
        obj = cls()
        obj.x = d.get("x", obj.x)
        obj.P = d.get("P", obj.P)
        obj.n_updates = d.get("n", 0)
        return obj


# ───────────────────────────── Markov / HMM layer ─────────────────────────────
class MarkovHMMLayer:
    """
    Online-learned first-order transition model over topology nodes.

    Each observation is a REAL transition: a person confidently matched on
    node A, then confidently matched on node B afterward. Its weight is the
    weaker of the two endpoint match confidences (0..1) — a shaky match
    barely moves the statistics, a strong one locks it in. This is the
    hidden-Markov-style layer: the true location is the hidden state, each
    camera detection is a noisy observation of it, and only transitions
    backed by confident observations at both ends are trusted.

    Counts decay with a half-life so the model can adapt if real
    foot-traffic patterns change instead of being stuck with old data
    forever.
    """

    def __init__(self, half_life_seconds: float = 7 * 24 * 3600, smoothing_alpha: float = 0.5):
        self.half_life = half_life_seconds
        self.alpha = smoothing_alpha
        self.counts: Dict[str, Dict[str, float]] = {}
        self.last_decay_time: Dict[str, float] = {}

    def _decay(self, from_id: str, now: float):
        if self.half_life <= 0:
            return
        last = self.last_decay_time.get(from_id, now)
        dt = max(0.0, now - last)
        if dt <= 0:
            return
        factor = 0.5 ** (dt / self.half_life)
        row = self.counts.get(from_id)
        if row:
            for k in list(row.keys()):
                row[k] *= factor
        self.last_decay_time[from_id] = now

    def observe(self, from_id: str, to_id: str, weight: float = 1.0, timestamp: Optional[float] = None):
        now = timestamp if timestamp is not None else time.time()
        weight = max(0.0, min(1.0, float(weight)))
        if weight <= 0:
            return
        self._decay(from_id, now)
        row = self.counts.setdefault(from_id, {})
        row[to_id] = row.get(to_id, 0.0) + weight
        self.last_decay_time[from_id] = now

    def distribution(self, from_id: str, candidate_ids: List[str]) -> Dict[str, float]:
        """Smoothed probability distribution over candidate_ids given from_id."""
        row = self.counts.get(from_id, {})
        n_candidates = max(1, len(candidate_ids))
        total = sum(row.get(c, 0.0) for c in candidate_ids) + self.alpha * n_candidates
        if total <= 0:
            return {c: 1.0 / n_candidates for c in candidate_ids}
        return {c: (row.get(c, 0.0) + self.alpha) / total for c in candidate_ids}

    def sample_count(self, from_id: str, to_id: str) -> float:
        return self.counts.get(from_id, {}).get(to_id, 0.0)

    def to_json(self) -> dict:
        return {"counts": self.counts, "half_life": self.half_life, "alpha": self.alpha}

    @classmethod
    def from_json(cls, d: dict) -> "MarkovHMMLayer":
        obj = cls(half_life_seconds=d.get("half_life", 7 * 24 * 3600), smoothing_alpha=d.get("alpha", 0.5))
        obj.counts = d.get("counts", {})
        return obj


# ─────────────────────────── combined prediction engine ───────────────────────
class TrajectoryPredictionEngine:
    """
    Combines MarkovHMMLayer (which node comes next, how confident) with a
    per-edge TransitTimeEKF (how long that transition actually takes).
    Nothing here should be, or needs to be, typed in by a user — WHICH
    cameras can physically reach each other is still your topology graph
    structure; HOW LIKELY and HOW LONG each transition is comes from here.
    """

    def __init__(self, persist_path: Optional[str] = None,
                 min_observations_for_confidence: int = 3):
        self.hmm = MarkovHMMLayer()
        self.ekfs: Dict[Tuple[str, str], TransitTimeEKF] = {}
        self._lock = threading.Lock()
        self._persist_path = persist_path
        self._min_obs = min_observations_for_confidence
        self._load()

    def observe_transition(self, from_id: str, to_id: str, transit_seconds: float,
                            confidence: float, timestamp: Optional[float] = None):
        """Call every time a target is confidently re-identified moving from
        from_id to to_id, transit_seconds after the last sighting at
        from_id. confidence should be the weaker of the two endpoint match
        scores (0..1)."""
        if from_id == to_id:
            return
        with self._lock:
            self.hmm.observe(from_id, to_id, weight=confidence, timestamp=timestamp)
            key = (from_id, to_id)
            if key not in self.ekfs:
                self.ekfs[key] = TransitTimeEKF(seed_seconds=max(1.0, transit_seconds))
            ekf = self.ekfs[key]
            # A low-confidence match still nudges the timing estimate a
            # little; a confident one moves it more (temporarily tighten
            # the filter's effective measurement noise).
            original_r = ekf.r
            ekf.r = original_r / max(0.15, confidence)
            ekf.update(transit_seconds)
            ekf.r = original_r
            self._save()

    def predict_next(self, current_id: str, candidate_ids: List[str]) -> Optional[dict]:
        """candidate_ids = nodes current_id is structurally connected to in
        the topology graph. Returns the single best-guess next node, or
        None if there's nothing to predict over."""
        if not candidate_ids:
            return None
        with self._lock:
            dist = self.hmm.distribution(current_id, candidate_ids)
            best_id = max(dist, key=lambda k: dist[k])
            prob = dist[best_id]
            n_obs = self.hmm.sample_count(current_id, best_id)

            ekf = self.ekfs.get((current_id, best_id))
            eta = ekf.mean_seconds if ekf and ekf.n_updates > 0 else None
            eta_std = ekf.std_seconds if ekf and ekf.n_updates > 0 else None

            return {
                "to": best_id,
                "probability": round(prob * 100, 1),
                "eta": round(eta, 1) if eta is not None else None,
                "eta_std": round(eta_std, 1) if eta_std is not None else None,
                "observations": round(n_obs, 1),
                "confident": n_obs >= self._min_obs,
            }

    def full_distribution(self, current_id: str, candidate_ids: List[str]) -> List[dict]:
        """All outgoing edges with learned probability/eta, sorted highest
        first — for rendering the whole fan of arrows, not just the best
        guess."""
        if not candidate_ids:
            return []
        with self._lock:
            dist = self.hmm.distribution(current_id, candidate_ids)
            out = []
            for cid in candidate_ids:
                ekf = self.ekfs.get((current_id, cid))
                out.append({
                    "to": cid,
                    "probability": round(dist[cid] * 100, 1),
                    "eta": round(ekf.mean_seconds, 1) if ekf and ekf.n_updates > 0 else None,
                    "observations": round(self.hmm.sample_count(current_id, cid), 1),
                })
            out.sort(key=lambda e: -e["probability"])
            return out

    # ─── persistence (same pattern as topology.json) ───
    def _save(self):
        if not self._persist_path:
            return
        try:
            data = {
                "hmm": self.hmm.to_json(),
                "ekfs": {f"{a}|{b}": v.to_json() for (a, b), v in self.ekfs.items()},
            }
            tmp = self._persist_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            os.replace(tmp, self._persist_path)
        except Exception as e:
            logger.warning(f"Could not persist prediction model: {e}")

    def _load(self):
        if not self._persist_path or not os.path.isfile(self._persist_path):
            return
        try:
            with open(self._persist_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.hmm = MarkovHMMLayer.from_json(data.get("hmm", {}))
            self.ekfs = {}
            for k, v in data.get("ekfs", {}).items():
                a, b = k.split("|", 1)
                self.ekfs[(a, b)] = TransitTimeEKF.from_json(v)
            logger.info(f"Loaded learned prediction model from {self._persist_path}")
        except Exception as e:
            logger.warning(f"Could not load prediction model from {self._persist_path}: {e}")