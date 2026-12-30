"""Standalone Ultra-Lightweight Render Free Web Service for Football Simulator v6.0.

Requires ONLY Python stdlib + numpy (~40 MB RAM, <0.3s cold start).
"""

from __future__ import annotations

import gzip
import itertools
import json
import math
import os
import re
import threading
import time
import unicodedata
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
COLUMN_PRICE_TL = 10
TRT_TZ = timezone(timedelta(hours=3))
LIVE_LEAGUES = ("eng.1", "eng.2", "por.1", "bel.1")
LEAGUE_LABELS = {
    "eng.1": "Premier League",
    "eng.2": "Championship",
    "por.1": "Liga Portugal",
    "bel.1": "Pro League",
}

# 18 five-minute time-intensity weights (aligned with ICTUS v6.5 Markov engine)
MARKOV_TW = np.array([0.047] * 8 + [0.068] + [0.052] * 8 + [0.090], dtype=float)
MARKOV_TW /= MARKOV_TW.sum()
BIN_BOUNDS = [
    (1, 0, 5), (1, 5, 10), (1, 10, 15), (1, 15, 20), (1, 20, 25),
    (1, 25, 30), (1, 30, 35), (1, 35, 40), (1, 40, 46),
    (2, 45, 50), (2, 50, 55), (2, 55, 60), (2, 60, 65), (2, 65, 70),
    (2, 70, 75), (2, 75, 80), (2, 80, 85), (2, 85, 96),
]


def _norm_team_key(name: str) -> str:
    s = str(name or "").replace("ø", "o").replace("Ø", "o").replace("ı", "i").replace("İ", "i")
    s = "".join(c for c in unicodedata.normalize("NFKD", s.lower()) if not unicodedata.combining(c))
    s = re.sub(r"\b(afc|fc|cf|sc|cp|club|united|city|town|hotspur|albion|hove|wanderers|rovers|athletic)\b", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def _team_match_score(a: str, b: str) -> int:
    na, nb = str(a or "").lower().strip(), str(b or "").lower().strip()
    if na == nb:
        return 100
    ka, kb = _norm_team_key(a), _norm_team_key(b)
    if ka and ka == kb:
        return 90
    ta, tb = set(ka.split()), set(kb.split())
    if ta and tb and (ta <= tb or tb <= ta):
        # Guard Manchester United vs Manchester City
        if ("manchester" in na and "manchester" in nb) and (("united" in na) != ("united" in nb)):
            return 0
        return 80
    return 0


def compute_live_markov_forecast(
    lam_h: float,
    lam_a: float,
    minute: float,
    period: int,
    state: str,
    score_h: int,
    score_a: int,
    red_h: int = 0,
    red_a: int = 0,
    pre_hyb: list[float] | None = None,
    sot_h: float | None = None,
    sot_a: float | None = None,
) -> dict:
    """Deterministic In-Play 18-Step Game-State Markov Engine (<2ms).
    Starts at exact current score P[score_h, score_a]=1 and propagates remaining 5-min bins."""
    pre = pre_hyb or [33.3, 33.4, 33.3]
    sh0, sa0 = max(0, int(score_h)), max(0, int(score_a))
    rh, ra = max(0, int(red_h)), max(0, int(red_a))

    if state == "post":
        p1 = 100.0 if sh0 > sa0 else 0.0
        px = 100.0 if sh0 == sa0 else 0.0
        p2 = 100.0 if sh0 < sa0 else 0.0
        sc_str = f"{sh0}-{sa0}"
        tot_g = sh0 + sa0
        btts_y = 100.0 if (sh0 >= 1 and sa0 >= 1) else 0.0
        o15 = 100.0 if tot_g >= 2 else 0.0
        o25 = 100.0 if tot_g >= 3 else 0.0
        o35 = 100.0 if tot_g >= 4 else 0.0
        o45 = 100.0 if tot_g >= 5 else 0.0
        return {
            "p1": p1, "px": px, "p2": p2,
            "d1": round(p1 - pre[0], 1), "dx": round(px - pre[1], 1), "d2": round(p2 - pre[2], 1),
            "dc_1x": round(p1 + px, 1), "dc_12": round(p1 + p2, 1), "dc_x2": round(px + p2, 1),
            "o15": o15, "u15": round(100.0 - o15, 1),
            "o25": o25, "u25": round(100.0 - o25, 1),
            "o35": o35, "u35": round(100.0 - o35, 1),
            "o45": o45, "u45": round(100.0 - o45, 1),
            "btts": btts_y, "btts_no": round(100.0 - btts_y, 1),
            "rem_xg_h": 0.0, "rem_xg_a": 0.0,
            "h_more_goal": 0.0, "a_more_goal": 0.0,
            "next_goal": {"home": 0.0, "away": 0.0, "none": 100.0},
            "live_score": sc_str, "live_score_prob": 100.0,
            "top_scores": [{"score": sc_str, "prob": 100.0}],
            "rem_bins": [{"lbl": f"{lo}-{hi}'", "h": 0.0, "a": 0.0, "past": True} for (_, lo, hi) in BIN_BOUNDS],
        }

    # Red-card intensity multipliers
    rc_h = (0.72 ** rh) * (1.28 ** ra)
    rc_a = (0.72 ** ra) * (1.28 ** rh)

    # Gentle bounded live shot-on-target pressure nudge (only when live telemetry exists & minute >= 12)
    tel_h, tel_a = 1.0, 1.0
    if state == "in" and minute >= 12 and sot_h is not None and sot_a is not None:
        sot_diff = float(sot_h) - float(sot_a)
        nudge = float(np.clip(sot_diff * 0.025, -0.12, 0.12))
        tel_h = 1.0 + nudge
        tel_a = 1.0 - nudge

    bh = float(np.clip(lam_h * rc_h * tel_h, 0.12, 5.2))
    ba = float(np.clip(lam_a * rc_a * tel_a, 0.12, 4.8))

    kmax = max(9, max(sh0, sa0) + 6)
    P = np.zeros((kmax, kmax), dtype=float)
    P[min(sh0, kmax - 1), min(sa0, kmax - 1)] = 1.0

    gh_g, ga_g = np.meshgrid(np.arange(kmax), np.arange(kmax), indexing="ij")
    diff_g = gh_g - ga_g
    rem_xg_h = 0.0
    rem_xg_a = 0.0
    rem_bins = []

    for step, (per, lo, hi) in enumerate(BIN_BOUNDS):
        if state == "pre":
            frac = 1.0
        elif period > per:
            frac = 0.0
        elif period < per:
            frac = 1.0
        else:
            if minute <= lo:
                frac = 1.0
            elif minute >= hi:
                frac = 0.0
            else:
                frac = (hi - minute) / max(hi - lo, 1e-6)
        lbl = "40-45+'" if step == 8 else ("85-90+'" if step == 17 else f"{lo}-{hi}'")
        if frac <= 0.0:
            rem_bins.append({"lbl": lbl, "h": 0.0, "a": 0.0, "past": True})
            continue

        w = float(MARKOV_TW[step] * frac)
        lf = 1.35 if step >= 11 else (1.0 if step >= 6 else 0.65)
        mh = np.ones((kmax, kmax), dtype=float)
        ma = np.ones((kmax, kmax), dtype=float)
        mh[diff_g == 1] = 1.0 + 0.09 * lf
        ma[diff_g == 1] = 1.0 + 0.14 * lf
        ma[diff_g == -1] = 1.0 + 0.09 * lf
        mh[diff_g == -1] = 1.0 + 0.14 * lf
        mh[diff_g >= 2] = 1.0 + 0.06 * lf
        ma[diff_g >= 2] = 1.0 + 0.06 * lf
        ma[diff_g <= -2] = 1.0 + 0.06 * lf
        mh[diff_g <= -2] = 1.0 + 0.06 * lf

        rh_m = bh * w * mh
        ra_m = ba * w * ma
        exp_step_h = float(np.sum(P * rh_m))
        exp_step_a = float(np.sum(P * ra_m))
        rem_xg_h += exp_step_h
        rem_xg_a += exp_step_a
        dur_sc = 1.65 if step == 8 else (2.25 if step == 17 else 1.0)
        rem_bins.append({
            "lbl": lbl,
            "h": round((1.0 - math.exp(-exp_step_h / dur_sc)) * 100.0, 1),
            "a": round((1.0 - math.exp(-exp_step_a / dur_sc)) * 100.0, 1),
            "past": False,
        })

        ph0 = np.exp(-rh_m); ph1 = ph0 * rh_m; ph2 = np.maximum(0.0, 1.0 - ph0 - ph1)
        pa0 = np.exp(-ra_m); pa1 = pa0 * ra_m; pa2 = np.maximum(0.0, 1.0 - pa0 - pa1)

        P1 = np.zeros_like(P)
        P1 += P * ph0
        P1[1:, :] += (P * ph1)[:-1, :]
        P1[-1, :] += (P * ph1)[-1, :]
        P1[2:, :] += (P * ph2)[:-2, :]
        P1[-1, :] += (P * ph2)[-2:, :].sum(axis=0)

        P2 = np.zeros_like(P)
        P2 += P1 * pa0
        P2[:, 1:] += (P1 * pa1)[:, :-1]
        P2[:, -1] += (P1 * pa1)[:, -1]
        P2[:, 2:] += (P1 * pa2)[:, :-2]
        P2[:, -1] += (P1 * pa2)[:, -2:].sum(axis=1)
        P = P2

    P /= max(float(P.sum()), 1e-12)
    p1 = round(float(np.tril(P, -1).sum()) * 100.0, 1)
    px = round(float(np.trace(P)) * 100.0, 1)
    p2 = round(max(0.0, 100.0 - p1 - px), 1)

    o15 = round(float(sum(P[r, c] for r in range(kmax) for c in range(kmax) if r + c >= 2)) * 100.0, 1)
    o25 = round(float(sum(P[r, c] for r in range(kmax) for c in range(kmax) if r + c >= 3)) * 100.0, 1)
    o35 = round(float(sum(P[r, c] for r in range(kmax) for c in range(kmax) if r + c >= 4)) * 100.0, 1)
    o45 = round(float(sum(P[r, c] for r in range(kmax) for c in range(kmax) if r + c >= 5)) * 100.0, 1)
    btts = round(float(P[1:, 1:].sum()) * 100.0, 1)
    h_more = round(float(P[min(sh0 + 1, kmax - 1):, :].sum()) * 100.0, 1) if sh0 + 1 < kmax else 0.0
    a_more = round(float(P[:, min(sa0 + 1, kmax - 1):].sum()) * 100.0, 1) if sa0 + 1 < kmax else 0.0

    # Next-goal competing Poisson hazard
    tot_rem = rem_xg_h + rem_xg_a
    p_no_more = math.exp(-tot_rem)
    if tot_rem > 1e-6:
        ng_h = round((1.0 - p_no_more) * (rem_xg_h / tot_rem) * 100.0, 1)
        ng_a = round((1.0 - p_no_more) * (rem_xg_a / tot_rem) * 100.0, 1)
        ng_0 = round(max(0.0, 100.0 - ng_h - ng_a), 1)
    else:
        ng_h, ng_a, ng_0 = 0.0, 0.0, 100.0

    # Top 6 most likely final scores >= current score
    flat = np.argsort(P.ravel())[::-1]
    top_scores = []
    for idx in flat:
        r, c = divmod(int(idx), kmax)
        if r < sh0 or c < sa0:
            continue
        pr = round(float(P[r, c]) * 100.0, 1)
        if pr < 0.4 and len(top_scores) >= 1:
            break
        top_scores.append({"score": f"{r}-{c}", "prob": pr})
        if len(top_scores) >= 6:
            break
    if not top_scores:
        top_scores = [{"score": f"{sh0}-{sa0}", "prob": 100.0}]

    return {
        "p1": p1, "px": px, "p2": p2,
        "d1": round(p1 - pre[0], 1), "dx": round(px - pre[1], 1), "d2": round(p2 - pre[2], 1),
        "dc_1x": round(min(100.0, p1 + px), 1), "dc_12": round(min(100.0, p1 + p2), 1), "dc_x2": round(min(100.0, px + p2), 1),
        "o15": o15, "u15": round(max(0.0, 100.0 - o15), 1),
        "o25": o25, "u25": round(max(0.0, 100.0 - o25), 1),
        "o35": o35, "u35": round(max(0.0, 100.0 - o35), 1),
        "o45": o45, "u45": round(max(0.0, 100.0 - o45), 1),
        "btts": btts, "btts_no": round(max(0.0, 100.0 - btts), 1),
        "rem_xg_h": round(rem_xg_h, 2), "rem_xg_a": round(rem_xg_a, 2),
        "h_more_goal": h_more, "a_more_goal": a_more,
        "next_goal": {"home": ng_h, "away": ng_a, "none": ng_0},
        "live_score": top_scores[0]["score"],
        "live_score_prob": top_scores[0]["prob"],
        "top_scores": top_scores,
        "rem_bins": rem_bins,
    }

PHASE_BOUNDS = [
    (1, 0.0, 5.0),
    (1, 5.0, 15.0),
    (1, 15.0, 30.0),
    (1, 30.0, 45.0),
    (1, 45.0, 48.0),
    (2, 45.0, 60.0),
    (2, 60.0, 75.0),
    (2, 75.0, 85.0),
    (2, 85.0, 90.0),
    (2, 90.0, 95.0),
]

TEN_MIN_STARTS = [0, 10, 20, 30, 40, 45, 55, 65, 75, 85]
TEN_MIN_ENDS = [10, 20, 30, 40, 46, 55, 65, 75, 85, 96]


def remaining_phase_fractions(minute_cut: float, period_cut: int) -> np.ndarray:
    fracs = np.zeros(10, dtype=float)
    for i, (per, lo, hi) in enumerate(PHASE_BOUNDS):
        if period_cut < per:
            fracs[i] = 1.0
        elif period_cut > per:
            fracs[i] = 0.0
        else:
            if minute_cut <= lo:
                fracs[i] = 1.0
            elif minute_cut >= hi:
                fracs[i] = 0.0
            else:
                fracs[i] = (hi - minute_cut) / max(hi - lo, 1e-6)
    return fracs


def poisson_binomial_tail_probs(p_hit: np.ndarray) -> dict[str, float]:
    n = len(p_hit)
    dp = np.zeros(n + 1, dtype=float)
    dp[0] = 1.0
    for p in p_hit:
        dp_new = np.zeros(n + 1, dtype=float)
        dp_new[0] = dp[0] * (1.0 - p)
        dp_new[1:] = dp[1:] * (1.0 - p) + dp[:-1] * p
        dp = dp_new
    return {
        "p_15": float(dp[15]) if n >= 15 else float(dp[-1]),
        "p_ge_14": float(dp[14:].sum()),
        "p_ge_13": float(dp[13:].sum()),
        "p_ge_12": float(dp[12:].sum()),
        "exp_hits": float(np.sum(p_hit)),
    }


def format_mark(probs_3: np.ndarray, k: int) -> str:
    labels = ["1", "0", "2"]
    order = np.argsort(probs_3)[::-1]
    chosen = sorted(order[:k].tolist())
    return "-".join(labels[idx] for idx in chosen)


def best_ticket_for_budget(p_b: np.ndarray, max_cols: int):
    n = len(p_b)
    sorted_p = np.sort(p_b, axis=1)[:, ::-1]
    p_top1 = sorted_p[:, 0]
    p_top2 = sorted_p[:, 0] + sorted_p[:, 1]
    gain_1to2 = np.log(np.clip(p_top2, 1e-6, 1.0)) - np.log(np.clip(p_top1, 1e-6, 1.0))
    gain_2to3 = -np.log(np.clip(p_top2, 1e-6, 1.0))

    best = (-1.0, 1, 0, 0, np.ones(n, dtype=int))
    for n3 in range(n + 1):
        c3 = 3 ** n3
        if c3 > max_cols:
            break
        for n2 in range(n - n3 + 1):
            cols = c3 * (2 ** n2)
            if cols > max_cols:
                break
            # Greedy allocation of triples then doubles by highest marginal log-gain
            ch = np.ones(n, dtype=int)
            # Pick n3 triples with highest log(1/p_top1)
            gain_1to3 = -np.log(np.clip(p_top1, 1e-6, 1.0))
            if n3 > 0:
                idx3 = np.argsort(gain_1to3)[::-1][:n3]
                ch[idx3] = 3
            rem_idx = np.where(ch == 1)[0]
            if n2 > 0 and len(rem_idx) >= n2:
                sub_order = rem_idx[np.argsort(gain_1to2[rem_idx])[::-1][:n2]]
                ch[sub_order] = 2
            p_hit = np.where(ch == 3, 1.0, np.where(ch == 2, p_top2, p_top1))
            score = poisson_binomial_tail_probs(p_hit)["p_ge_12"]
            if score > best[0] + 1e-12 or (abs(score - best[0]) <= 1e-12 and cols < best[1]):
                best = (score, cols, n2, n3, ch)
    return best[1], best[2], best[3], best[4]


def ticket_hit_probs_under(ch: np.ndarray, p_builder: np.ndarray, p_eval: np.ndarray) -> np.ndarray:
    hits = np.zeros(len(ch), dtype=float)
    for i, k in enumerate(ch):
        if k >= 3:
            hits[i] = 1.0
        else:
            order = np.argsort(p_builder[i])[::-1][:k]
            hits[i] = float(p_eval[i, order].sum())
    return hits


class RenderApp:
    def __init__(self):
        self.bundle = json.loads((BASE_DIR / "deploy_bundle.json").read_text(encoding="utf-8"))
        self.html_bytes = (BASE_DIR / "index.html").read_bytes()
        h = self.bundle["hazard"]
        self.phase_names = h["phase_names"]
        w_tot = 0.68 * np.array(h["w_open"]) + 0.24 * np.array(h["w_sp"]) + 0.08 * np.array(h["w_pen"])
        self.w_tot = w_tot / w_tot.sum()
        self._live_lock = threading.Lock()
        self._live_fetch_lock = threading.Lock()
        self._live_cache: dict | None = None
        self._live_cache_raw: bytes = b""
        self._live_cache_gz: bytes = b""
        self._live_cache_ts: float = 0.0
        self._live_det_lock = threading.Lock()
        self._live_det_cache: dict[str, tuple[float, bytes, bytes]] = {}
        self._yest_lock = threading.Lock()
        self._yest_cache: dict[str, tuple[float, list[dict]]] = {}
        self._results_cache_path = BASE_DIR / "live_results_cache.json"
        self._tracked_results: dict[str, dict] = self._load_results_cache()
        self._save_lock_path = BASE_DIR / "admin_save_lock.json"
        self._save_lock_lock = threading.Lock()
        self._save_lock_state: dict = self._load_save_lock_state()
        self._odds_lock = threading.Lock()
        self._auto_odds_last_ts: float = 0.0
        self._auto_odds_last_trt: str | None = None
        self._auto_odds_last_status: str = "no_api_key"
        self._static_assets: dict[str, tuple[str, bytes, bytes | None]] = {}
        self._load_static_assets()
        self._cache_lock = threading.Lock()
        self._rebuild_http_caches()
        self._start_auto_odds_thread()

    def _load_static_assets(self):
        specs = [
            ("/favicon.svg", "favicon.svg", "image/svg+xml", True),
            ("/favicon-32.png", "favicon-32.png", "image/png", False),
            ("/apple-touch-icon.png", "apple-touch-icon.png", "image/png", False),
            ("/favicon.ico", "favicon.ico", "image/x-icon", False),
        ]
        for route, fname, ctype, do_gz in specs:
            p = BASE_DIR / fname
            if p.exists():
                raw = p.read_bytes()
                gz = gzip.compress(raw, compresslevel=6) if do_gz else None
                self._static_assets[route] = (ctype, raw, gz)

    def _rebuild_http_caches(self):
        """Pre-encode & pre-gzip static HTML and JSON payloads once in RAM (cuts CPU ~10x and bandwidth ~80%)."""
        for m in self.bundle["matches"]:
            det_m = self.bundle["match_details"].get(m["id"], {})
            if det_m.get("predicted_score"):
                m["predicted_score"] = det_m["predicted_score"]
            if det_m.get("primary_pick"):
                m["primary_pick"] = det_m["primary_pick"]
            if det_m.get("secondary_pick"):
                m["secondary_pick"] = det_m["secondary_pick"]
            if det_m.get("score_stretch"):
                m["btts_pct"] = det_m["score_stretch"].get("btts_pct")
            if det_m.get("rec_chips") is not None:
                m["rec_chips"] = det_m["rec_chips"]
        html_gz = gzip.compress(self.html_bytes, compresslevel=6)
        m_raw = json.dumps({"matches": self.bundle["matches"]}, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        m_gz = gzip.compress(m_raw, compresslevel=6)
        ov_raw = json.dumps(self.bundle["overview"], ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ov_gz = gzip.compress(ov_raw, compresslevel=6)
        det_cache: dict[str, tuple[bytes, bytes]] = {}
        for mid, det in self.bundle["match_details"].items():
            dr = json.dumps(det, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            det_cache[mid] = (dr, gzip.compress(dr, compresslevel=6))
        with self._cache_lock:
            self._html_gz = html_gz
            self._matches_pair = (m_raw, m_gz)
            self._overview_pair = (ov_raw, ov_gz)
            self._detail_pairs = det_cache
            self._default_detail_pair = next(iter(det_cache.values()))

    def _has_upcoming_match_window(self) -> bool:
        """True if at least 1 tracked match kicks off within the next 30 hours (protects 500/mo free API quota)."""
        now_trt = datetime.now(TRT_TZ)
        for m in self.bundle["matches"]:
            if not m.get("is_sportoto"):
                continue
            dt = self._to_trt_dt(str(m.get("kickoff_utc", "")))
            if dt is None:
                continue
            hrs = (dt - now_trt).total_seconds() / 3600.0
            if -0.25 <= hrs <= 30.0:
                return True
        return False

    def _start_auto_odds_thread(self):
        """Zero-cost 30-min autonomous odds refresher (activates automatically when THE_ODDS_API_KEY env var is set on Render)."""
        api_key = os.environ.get("THE_ODDS_API_KEY", "").strip()
        if not api_key:
            self._auto_odds_last_status = "missing_env_THE_ODDS_API_KEY"
            return

        def _loop():
            time.sleep(5)  # Let HTTP server bind /healthz immediately first
            while True:
                try:
                    self.trigger_auto_odds_refresh(force=False)
                except Exception:
                    pass
                time.sleep(1800)  # 30 minutes

        t = threading.Thread(target=_loop, daemon=True)
        t.start()

    def trigger_auto_odds_refresh(self, force: bool = False) -> dict:
        """Rate-limited (25-min cooldown) autonomous odds & probability refresh callable by background thread or GitHub Actions cron."""
        api_key = os.environ.get("THE_ODDS_API_KEY", "").strip()
        if not api_key:
            return {"ok": False, "auto_odds_active": False, "reason": "THE_ODDS_API_KEY env var not set on Render"}
        now = time.time()
        elapsed = now - self._auto_odds_last_ts
        if not force and self._auto_odds_last_ts > 0 and elapsed < 1500.0:
            return {
                "ok": True, "auto_odds_active": True, "refreshed": False,
                "reason": "cooldown", "next_allowed_in_sec": int(1500.0 - elapsed),
                "updated_trt": self._auto_odds_last_trt,
            }
        if not force and not self._has_upcoming_match_window():
            self._auto_odds_last_status = "outside_matchday_window"
            return {
                "ok": True, "auto_odds_active": True, "refreshed": False,
                "reason": "outside_30h_match_window_quota_saved",
                "updated_trt": self._auto_odds_last_trt,
            }
        cnt = self._refresh_prematch_odds_once(api_key)
        return {
            "ok": True, "auto_odds_active": True, "refreshed": cnt > 0,
            "updated_matches": cnt, "updated_trt": self._auto_odds_last_trt,
        }

    def _refresh_prematch_odds_once(self, api_key: str) -> int:
        raw_evs = []
        for sport in ("soccer_epl", "soccer_efl_champ", "soccer_portugal_primeira_liga"):
            url = f"https://api.the-odds-api.com/v4/sports/{sport}/odds?apiKey={api_key}&regions=eu&markets=h2h&oddsFormat=decimal&bookmakers=pinnacle"
            req = urllib.request.Request(url, headers={"User-Agent": "ICTUS/6.5"})
            with urllib.request.urlopen(req, timeout=12) as r:
                raw_evs.extend(json.loads(r.read().decode("utf-8")))
        if not raw_evs:
            return 0
        updated_cnt = 0
        movers: list[tuple[float, dict]] = []
        now_trt_dt = datetime.now(TRT_TZ)
        with self._odds_lock:
            st_by_no = {int(x["no"]): x for x in self.bundle["overview"]["sportoto"].get("matches", [])}
            for m in self.bundle["matches"]:
                if not m.get("is_sportoto"):
                    continue
                ev = next(
                    (e for e in raw_evs if _team_match_score(m["home"], e.get("home_team", "")) >= 80 and _team_match_score(m["away"], e.get("away_team", "")) >= 80),
                    None,
                )
                if not ev or not ev.get("bookmakers"):
                    continue
                h2h = next((mk for mk in ev["bookmakers"][0].get("markets", []) if mk.get("key") == "h2h"), None)
                if not h2h:
                    continue
                oh = od = oa = None
                for oc in h2h.get("outcomes", []):
                    if oc.get("name") == ev["home_team"]:
                        oh = float(oc["price"])
                    elif oc.get("name") == ev["away_team"]:
                        oa = float(oc["price"])
                    else:
                        od = float(oc["price"])
                if not (oh and od and oa):
                    continue
                ih, id_, ia = 1.0 / oh, 1.0 / od, 1.0 / oa
                s = ih + id_ + ia
                pm = np.array([ih / s, id_ / s, ia / s], dtype=float)
                pv = np.clip(np.array([m["P1"], m["PX"], m["P2"]], dtype=float) / 100.0, 1e-4, 1.0)
                pv /= pv.sum()
                logits = 0.85 * np.log(np.clip(pm, 1e-4, 1.0)) + 0.15 * np.log(pv)
                flb = 0.063 * float((pm[0] - pm[2]) ** 3)
                logits[0] += flb
                logits[2] -= flb
                if now_trt_dt.month in (12, 1):
                    logits[1] += 0.056
                logits -= logits.max()
                lp = np.exp(logits)
                lp /= lp.sum()

                old_mkt = [float(m.get("Mkt1") or 33.3), float(m.get("MktX") or 33.3), float(m.get("Mkt2") or 33.4)]
                new_m1 = round(float(pm[0] * 100.0), 1)
                new_mx = round(float(pm[1] * 100.0), 1)
                new_m2 = round(100.0 - new_m1 - new_mx, 1)
                new_mkt = [new_m1, new_mx, new_m2]
                fav_i = int(np.argmax([float(lp[0]), float(lp[1]), float(lp[2])]))
                step_dp = round(new_mkt[fav_i] - old_mkt[fav_i], 1)

                m["Mkt1"], m["MktX"], m["Mkt2"] = new_m1, new_mx, new_m2
                m["Hyb1"] = round(float(lp[0] * 100.0), 1)
                m["HybX"] = round(float(lp[1] * 100.0), 1)
                m["Hyb2"] = round(100.0 - m["Hyb1"] - m["HybX"], 1)
                if m.get("pinnacle_t0") and len(m["pinnacle_t0"]) == 3:
                    p0 = [1.0 / float(x) for x in m["pinnacle_t0"]]
                    s0 = sum(p0)
                    open_p = [100.0 * x / s0 for x in p0]
                    m["dp_total"] = round(new_mkt[fav_i] - open_p[fav_i], 1)
                m["dp_fav"] = step_dp
                if m.get("toto_q") and len(m["toto_q"]) == 3:
                    hyb_now = [m["Hyb1"], m["HybX"], m["Hyb2"]]
                    m["pq_fav"] = round(hyb_now[fav_i] / max(float(m["toto_q"][fav_i]), 2.0), 2)

                sm = st_by_no.get(int(m["sportoto_no"]))
                if sm:
                    for k in ("Mkt1", "MktX", "Mkt2", "Hyb1", "HybX", "Hyb2", "dp_total", "dp_fav", "pq_fav"):
                        if k in m:
                            sm[k] = m[k]
                det_m = self.bundle["match_details"].get(m["id"], {}).get("match")
                if det_m:
                    for k in ("Mkt1", "MktX", "Mkt2", "Hyb1", "HybX", "Hyb2", "dp_total", "dp_fav", "pq_fav"):
                        if k in m:
                            det_m[k] = m[k]

                if abs(step_dp) >= 0.3:
                    fav_team = m["home"] if fav_i == 0 else (m["away"] if fav_i == 2 else "Beraberlik")
                    movers.append((abs(step_dp), {
                        "type": "steam" if step_dp > 0 else "drift",
                        "match_id": m["id"],
                        "title": f"#{int(m['sportoto_no']):02d} {m['home']} - {m['away']}",
                        "badge": f"Oto {'▲ +' if step_dp > 0 else '▼ '}{step_dp:.1f}p · %{new_mkt[fav_i]:.1f}",
                        "desc": f"{fav_team} piyasa olasılığı %{old_mkt[fav_i]:.1f} seviyesinden %{new_mkt[fav_i]:.1f} bandına güncellendi (açılıştan {m.get('dp_total', 0):+.1f}p).",
                    }))
                updated_cnt += 1

            if updated_cnt > 0:
                self._auto_odds_last_ts = time.time()
                hhmm = now_trt_dt.strftime("%H:%M")
                day_lbl = now_trt_dt.strftime("%d.%m")
                full_trt = f"{now_trt_dt.strftime('%d.%m.%Y')} · {hhmm}"
                self._auto_odds_last_trt = full_trt
                self._auto_odds_last_status = f"ok_{updated_cnt}"
                lc = self.bundle["overview"]["live_changes"]
                lc["updated_trt"] = full_trt
                movers.sort(key=lambda x: -x[0])
                items_auto = [x[1] for x in movers[:6]]
                if not items_auto:
                    items_auto = [{
                        "type": "steam",
                        "match_id": "st_01",
                        "title": f"15 Maç Piyasa Kontrolü ({hhmm})",
                        "badge": "Piyasa Sakin",
                        "desc": "Son 30 dakikada tüm 15 karşılaşmanın piyasa olasılıkları kontrol edildi; ±0,3p üzerinde belirgin kırılım oluşmadı.",
                    }]
                rev_auto = {
                    "id": f"auto_{now_trt_dt.strftime('%H%M')}",
                    "tab_label": f"{day_lbl} {hhmm} (Oto)",
                    "updated_trt": full_trt,
                    "headline": f"Otomatik 30 dk Piyasa Güncellemesi ({hhmm})",
                    "items": items_auto,
                }
                revs = lc.get("revisions", [])
                if revs and str(revs[0].get("id", "")).startswith("auto_") and revs[0].get("tab_label") == rev_auto["tab_label"]:
                    revs[0] = rev_auto
                else:
                    revs.insert(0, rev_auto)
                lc["revisions"] = revs[:10]
                lc["headline"] = rev_auto["headline"]
                lc["items"] = rev_auto["items"]
        if updated_cnt > 0:
            self._rebuild_http_caches()
        return updated_cnt

    def _load_results_cache(self) -> dict[str, dict]:
        try:
            if self._results_cache_path.exists():
                data = json.loads(self._results_cache_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
        except Exception:
            pass
        return {}

    def _save_results_cache(self):
        try:
            tmp = json.dumps(self._tracked_results, ensure_ascii=False, separators=(",", ":"))
            self._results_cache_path.write_text(tmp, encoding="utf-8")
        except Exception:
            pass

    def _fetch_espn_single_day(self, lg: str, ymd: str | None = None) -> list[dict]:
        url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{lg}/scoreboard" + (f"?dates={ymd}" if ymd else "")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (ICTUS Analytics)"})
        with urllib.request.urlopen(req, timeout=6) as r:
            data = json.loads(r.read().decode("utf-8"))
        out = []
        for ev in data.get("events", []):
            comps = ev.get("competitions") or []
            if not comps:
                continue
            comp = comps[0]
            st_obj = comp.get("status", {})
            st_type = st_obj.get("type", {})
            state = str(st_type.get("state", "pre"))
            clock = str(st_obj.get("displayClock", "0'"))
            period = int(st_obj.get("period", 0) or 0)
            short_detail = str(st_type.get("shortDetail", clock))
            # Parse numeric minute cleanly
            m_match = re.search(r"(\d+)", clock)
            minute = float(int(m_match.group(1))) if m_match else (45.0 if "HT" in short_detail.upper() else (90.0 if state == "post" else 0.0))
            if state == "in" and "HT" in short_detail.upper():
                period = 1
                minute = 45.0
                clock = "İY"
            elif state == "post":
                clock = "MS"
                minute = 90.0
                period = 2

            cs = comp.get("competitors", [])
            h_c = next((c for c in cs if c.get("homeAway") == "home"), None)
            a_c = next((c for c in cs if c.get("homeAway") == "away"), None)
            if not (h_c and a_c):
                continue
            h_id = str(h_c.get("team", {}).get("id", ""))
            a_id = str(a_c.get("team", {}).get("id", ""))
            h_name = str(h_c.get("team", {}).get("displayName", ""))
            a_name = str(a_c.get("team", {}).get("displayName", ""))
            sh = int(h_c.get("score") or 0)
            sa = int(a_c.get("score") or 0)

            # Parse live statistics (possession, shots, sot)
            def _stat_map(c_obj):
                mp = {}
                for s in c_obj.get("statistics", []) or []:
                    nm = str(s.get("name", ""))
                    try:
                        mp[nm] = float(s.get("displayValue", 0))
                    except Exception:
                        pass
                return mp

            hs_m, as_m = _stat_map(h_c), _stat_map(a_c)

            # Parse goals, red cards & yellow cards from ESPN details (zero extra requests!)
            red_h = red_a = 0
            events_out = []
            for det in comp.get("details", []) or []:
                tid = str(det.get("team", {}).get("id", ""))
                side = "home" if tid == h_id else ("away" if tid == a_id else "")
                if not side:
                    continue
                is_goal = bool(det.get("scoringPlay"))
                is_red = bool(det.get("redCard"))
                is_yellow = bool(det.get("yellowCard"))
                if not (is_goal or is_red or is_yellow):
                    continue
                if is_red:
                    if side == "home":
                        red_h += 1
                    else:
                        red_a += 1
                clk_d = str(det.get("clock", {}).get("displayValue", ""))
                aths = det.get("athletesInvolved") or []
                pname = str(aths[0].get("shortName") or aths[0].get("displayName") or "") if aths else ""
                ev_type = (
                    "red" if is_red
                    else ("pen" if det.get("penaltyKick") else ("og" if det.get("ownGoal") else ("goal" if is_goal else "yellow")))
                )
                events_out.append({
                    "minute": clk_d,
                    "side": side,
                    "type": ev_type,
                    "player": pname,
                })

            out.append({
                "espn_id": str(ev.get("id", "")),
                "league": lg,
                "league_name": LEAGUE_LABELS.get(lg, lg),
                "kickoff_utc": str(ev.get("date", "")),
                "home": h_name, "away": a_name,
                "state": state, "clock": clock, "minute": minute, "period": max(1, period) if state == "in" else period,
                "score_h": sh, "score_a": sa, "red_h": red_h, "red_a": red_a,
                "events": events_out[-16:],
                "live_stats": {
                    "poss_h": hs_m.get("possessionPct"), "poss_a": as_m.get("possessionPct"),
                    "shots_h": hs_m.get("totalShots"), "shots_a": as_m.get("totalShots"),
                    "sot_h": hs_m.get("shotsOnTarget"), "sot_a": as_m.get("shotsOnTarget"),
                    "corners_h": hs_m.get("wonCorners"), "corners_a": as_m.get("wonCorners"),
                },
            })
        return out

    def _fetch_espn_league(self, lg: str) -> list[dict]:
        """Merges today's live scoreboard (fresh every 8s) with yesterday's scoreboard (cached 10 min in RAM)."""
        now_utc = datetime.now(timezone.utc)
        y_ymd = (now_utc - timedelta(days=1)).strftime("%Y%m%d")
        t_ymd = now_utc.strftime("%Y%m%d")
        today_evs = self._fetch_espn_single_day(lg, t_ymd)
        now_ts = time.time()
        yest_key = f"{lg}:{y_ymd}"
        yest_evs: list[dict] = []
        with self._yest_lock:
            hit = self._yest_cache.get(yest_key)
            if hit and (now_ts - hit[0]) < 600.0:
                yest_evs = hit[1]
        if not yest_evs:
            try:
                yest_evs = self._fetch_espn_single_day(lg, y_ymd)
                with self._yest_lock:
                    self._yest_cache[yest_key] = (now_ts, yest_evs)
            except Exception:
                yest_evs = []
        seen_ids = {e["espn_id"] for e in today_evs}
        return today_evs + [e for e in yest_evs if e["espn_id"] not in seen_ids]

    def _to_trt_dt(self, iso_str: str) -> datetime | None:
        s = str(iso_str or "").strip()
        if not s:
            return None
        try:
            if s.endswith("Z"):
                return datetime.fromisoformat(s[:-1]).replace(tzinfo=timezone.utc).astimezone(TRT_TZ)
            dt = datetime.fromisoformat(s)
            if dt.tzinfo is None:
                return dt.replace(tzinfo=TRT_TZ)
            return dt.astimezone(TRT_TZ)
        except Exception:
            return None

    def get_live_matches_bytes(self, force: bool = False) -> tuple[bytes, bytes]:
        self.get_live_matches(force=force)
        with self._live_lock:
            return self._live_cache_raw, self._live_cache_gz

    def get_live_matches(self, force: bool = False) -> dict:
        now = time.time()
        ttl = 3.0 if force else 8.0
        with self._live_lock:
            if self._live_cache is not None and (now - self._live_cache_ts) < ttl:
                return self._live_cache

        with self._live_fetch_lock:
            # Single-flight recheck: if another thread just refreshed while we waited, reuse it!
            now = time.time()
            with self._live_lock:
                if self._live_cache is not None and (now - self._live_cache_ts) < ttl:
                    return self._live_cache
            return self._fetch_and_cache_live_matches()

    def get_live_detail_bytes(self, lg: str, espn_id: str) -> tuple[bytes, bytes]:
        """15-second cached rich ESPN boxscore stats (corners, saves, fouls, pass%, offsides) for the currently watched live match."""
        key = f"{lg}:{espn_id}"
        now = time.time()
        with self._live_det_lock:
            hit = self._live_det_cache.get(key)
            if hit and (now - hit[0]) < 15.0:
                return hit[1], hit[2]
        stats_out: dict = {"ok": False, "stats": {}}
        if lg in LIVE_LEAGUES and espn_id.isdigit():
            try:
                url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{lg}/summary?event={espn_id}"
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (ICTUS Analytics)"})
                with urllib.request.urlopen(req, timeout=6) as r:
                    sm = json.loads(r.read().decode("utf-8"))
                teams = (sm.get("boxscore") or {}).get("teams") or []
                hm, am = {}, {}
                for t in teams:
                    mp = {}
                    for s in t.get("statistics", []) or []:
                        nm = str(s.get("name", ""))
                        try:
                            mp[nm] = float(s.get("displayValue", 0))
                        except Exception:
                            pass
                    if t.get("homeAway") == "home":
                        hm = mp
                    elif t.get("homeAway") == "away":
                        am = mp
                if hm or am:
                    def _pct(val):
                        if val is None:
                            return None
                        return round(val * 100.0, 0) if val <= 1.0 else round(val, 0)
                    stats_out = {
                        "ok": True,
                        "stats": {
                            "corners_h": hm.get("wonCorners"), "corners_a": am.get("wonCorners"),
                            "saves_h": hm.get("saves"), "saves_a": am.get("saves"),
                            "fouls_h": hm.get("foulsCommitted"), "fouls_a": am.get("foulsCommitted"),
                            "yellow_h": hm.get("yellowCards"), "yellow_a": am.get("yellowCards"),
                            "offsides_h": hm.get("offsides"), "offsides_a": am.get("offsides"),
                            "pass_pct_h": _pct(hm.get("passPct")), "pass_pct_a": _pct(am.get("passPct")),
                            "crosses_h": hm.get("totalCrosses"), "crosses_a": am.get("totalCrosses"),
                        },
                    }
            except Exception:
                pass
        raw = json.dumps(stats_out, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        gz = gzip.compress(raw, compresslevel=5)
        with self._live_det_lock:
            if len(self._live_det_cache) > 40:
                self._live_det_cache.clear()
            self._live_det_cache[key] = (now, raw, gz)
        return raw, gz

    def _fetch_bbc_live(self) -> list[dict]:
        """Ultra-fast Opta-backed BBC Sport live feed (CDN max-age=5s) covering EPL, Championship & Primeira Liga in 1 call."""
        utc_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        url = (
            "https://web-cdn.api.bbci.co.uk/wc-poll-data/container/sport-data-scores-fixtures"
            f"?selectedEndDate={utc_iso}&selectedStartDate={utc_iso}&todayDate={utc_iso}"
            "&urn=urn%3Abbc%3Asportsdata%3Afootball%3Atournament-collection%3Acollated"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (ICTUS Analytics)"})
        with urllib.request.urlopen(req, timeout=4) as r:
            data = json.loads(r.read().decode("utf-8"))
        out = []
        for eg in data.get("eventGroups", []) or []:
            for sg in eg.get("secondaryGroups", []) or []:
                for ev in sg.get("events", []) or []:
                    st_raw = str(ev.get("status", "PreEvent"))
                    state = "in" if st_raw == "MidEvent" else ("post" if st_raw == "PostEvent" else "pre")
                    pl_val = str((ev.get("periodLabel") or {}).get("value", "")).strip()
                    clock = pl_val
                    minute = 0.0
                    period = 0
                    if state == "post" or pl_val.upper() in ("FT", "AET", "PENS"):
                        state = "post"
                        clock = "MS"
                        minute = 90.0
                        period = 2
                    elif state == "in":
                        if pl_val.upper() == "HT":
                            clock = "İY"
                            minute = 45.0
                            period = 1
                        else:
                            mm = re.search(r"(\d+)", pl_val)
                            minute = float(int(mm.group(1))) if mm else 1.0
                            period = 1 if minute <= 45.0 and "+" not in pl_val else (1 if pl_val.startswith("45") else 2)
                            clock = pl_val if pl_val else f"{int(minute)}'"
                    h_obj = ev.get("home") or {}
                    a_obj = ev.get("away") or {}
                    h_name = str(h_obj.get("fullName") or h_obj.get("shortName") or "")
                    a_name = str(a_obj.get("fullName") or a_obj.get("shortName") or "")
                    if not (h_name and a_name):
                        continue
                    try:
                        sh = int(h_obj.get("score") or 0)
                    except Exception:
                        sh = 0
                    try:
                        sa = int(a_obj.get("score") or 0)
                    except Exception:
                        sa = 0
                    red_h = red_a = 0
                    bbc_evs = []
                    for side, side_obj in (("home", h_obj), ("away", a_obj)):
                        for act_grp in side_obj.get("actions", []) or []:
                            pname = str(act_grp.get("playerName") or "")
                            atype_grp = str(act_grp.get("actionType") or "").lower()
                            for a_item in act_grp.get("actions", []) or []:
                                t_str = str(a_item.get("type") or "").lower()
                                m_str = str((a_item.get("timeLabel") or {}).get("value", ""))
                                if atype_grp == "goal" or "goal" in t_str or "penalty" in t_str:
                                    ev_t = "pen" if "penalty" in t_str else ("og" if "own" in t_str else "goal")
                                    bbc_evs.append({"minute": m_str, "side": side, "type": ev_t, "player": pname})
                                elif "red" in t_str or "second yellow" in t_str:
                                    if side == "home":
                                        red_h += 1
                                    else:
                                        red_a += 1
                                    bbc_evs.append({"minute": m_str, "side": side, "type": "red", "player": pname})
                    out.append({
                        "home": h_name, "away": a_name,
                        "state": state, "clock": clock, "minute": minute, "period": period,
                        "score_h": sh, "score_a": sa, "red_h": red_h, "red_a": red_a,
                        "events": bbc_evs,
                    })
        return out

    def _safe_fetch_bbc(self) -> list[dict]:
        try:
            return self._fetch_bbc_live()
        except Exception:
            return []

    def _merge_fast_bbc_into_espn(self, espn_events: list[dict], bbc_events: list[dict]) -> int:
        """Dual-source racing merge: whichever feed (BBC 5s Opta vs ESPN 10s) has fresher state/score/minute wins instantly."""
        if not bbc_events or not espn_events:
            return 0
        rank = {"pre": 0, "in": 1, "post": 2}
        boosted = 0
        for ev in espn_events:
            b = next(
                (x for x in bbc_events if _team_match_score(ev["home"], x["home"]) >= 78 and _team_match_score(ev["away"], x["away"]) >= 78),
                None,
            )
            if not b:
                continue
            changed = False
            # 1) Advance state if BBC already kicked off or finished
            if rank[b["state"]] > rank[ev["state"]]:
                ev["state"] = b["state"]
                ev["clock"] = b["clock"]
                ev["minute"] = b["minute"]
                ev["period"] = b["period"]
                changed = True
            # 2) Take higher score immediately when BBC reports a fresh goal first!
            if b["score_h"] > ev["score_h"]:
                ev["score_h"] = b["score_h"]
                changed = True
            if b["score_a"] > ev["score_a"]:
                ev["score_a"] = b["score_a"]
                changed = True
            if b["red_h"] > ev["red_h"]:
                ev["red_h"] = b["red_h"]
                changed = True
            if b["red_a"] > ev["red_a"]:
                ev["red_a"] = b["red_a"]
                changed = True
            # 3) Advance live clock/minute if BBC is ahead (including HT transition)
            if ev["state"] == "in" and b["state"] == "in":
                if (b["clock"] == "İY" and ev["clock"] != "İY" and ev["minute"] <= 46.0) or (b["minute"] > ev["minute"]):
                    ev["minute"] = b["minute"]
                    ev["clock"] = b["clock"]
                    ev["period"] = max(ev["period"], b["period"])
                    changed = True
            # 4) Backfill any brand-new BBC goal/red card not yet present in ESPN's event timeline
            if b["events"]:
                espn_g_cnt = sum(1 for e in ev["events"] if e.get("type") in ("goal", "pen", "og"))
                bbc_g_evs = [e for e in b["events"] if e.get("type") in ("goal", "pen", "og")]
                if len(bbc_g_evs) > espn_g_cnt:
                    existing_sigs = {(e.get("side"), re.sub(r"\D+", "", str(e.get("minute", "")))) for e in ev["events"] if e.get("type") in ("goal", "pen", "og")}
                    for ge in bbc_g_evs:
                        sig = (ge.get("side"), re.sub(r"\D+", "", str(ge.get("minute", ""))))
                        if sig not in existing_sigs:
                            ev["events"].append(ge)
                            existing_sigs.add(sig)
                            changed = True
                espn_r_cnt = sum(1 for e in ev["events"] if e.get("type") == "red")
                bbc_r_evs = [e for e in b["events"] if e.get("type") == "red"]
                if len(bbc_r_evs) > espn_r_cnt:
                    existing_rs = {(e.get("side"), re.sub(r"\D+", "", str(e.get("minute", "")))) for e in ev["events"] if e.get("type") == "red"}
                    for re_ev in bbc_r_evs:
                        sig = (re_ev.get("side"), re.sub(r"\D+", "", str(re_ev.get("minute", ""))))
                        if sig not in existing_rs:
                            ev["events"].append(re_ev)
                            existing_rs.add(sig)
                            changed = True
            if changed:
                boosted += 1
        return boosted

    def _fetch_and_cache_live_matches(self) -> dict:
        now = time.time()
        espn_events: list[dict] = []
        bbc_events: list[dict] = []
        fetch_ok = False
        try:
            with ThreadPoolExecutor(max_workers=5) as ex:
                fut_bbc = ex.submit(self._safe_fetch_bbc)
                fut_espn = [ex.submit(self._safe_fetch_espn, lg) for lg in LIVE_LEAGUES]
                for f in fut_espn:
                    res = f.result()
                    if res:
                        fetch_ok = True
                        espn_events.extend(res)
                bbc_events = fut_bbc.result()
                if bbc_events:
                    fetch_ok = True
        except Exception:
            pass

        self._merge_fast_bbc_into_espn(espn_events, bbc_events)

        now_trt = datetime.now(TRT_TZ)
        today_trt = now_trt.date()
        # Include:
        #   - ALL live ("in") matches
        #   - Upcoming ("pre") matches scheduled for TODAY TRT (+ early hours 00:00..02:59 tomorrow)
        #   - Finished ("post") matches completed within the last 48 hours so "Biten" is always populated!
        def _is_window_match(dt: datetime | None, state: str) -> bool:
            if state == "in":
                return True
            if dt is None:
                return False
            if state == "post":
                age_hrs = (now_trt - dt).total_seconds() / 3600.0
                return -2.0 <= age_hrs <= 48.0
            if dt.date() == today_trt:
                return True
            if dt.date() == (today_trt + timedelta(days=1)) and dt.hour < 3:
                return True
            return False

        matched_espn_ids: set[str] = set()
        cards: list[dict] = []

        def _attach_5m_deltas(fc_now: dict, lam_h: float, lam_a: float, minute: float, period: int, state: str, sh: int, sa: int, rh: int, ra: int, pre_hyb: list[float], events_l: list[dict], lstats: dict):
            """Exact Markov 5-minute probability delta (works immediately even after cold start using event timestamps!)."""
            if state != "in" or minute < 1.0:
                for k in ("d5_p1", "d5_px", "d5_p2", "d5_o25", "d5_btts"):
                    fc_now[k] = 0.0
                return
            min_prev = max(0.0, minute - 5.0)
            per_prev = 1 if min_prev <= 45.0 else period
            sh_p, sa_p, rh_p, ra_p = sh, sa, rh, ra
            for ev_i in events_l:
                mm = re.search(r"(\d+)", str(ev_i.get("minute", "")))
                if not mm:
                    continue
                em = float(int(mm.group(1)))
                if min_prev < em <= minute:
                    et = ev_i.get("type")
                    sd = ev_i.get("side")
                    if et in ("goal", "pen", "og"):
                        if sd == "home":
                            sh_p = max(0, sh_p - 1)
                        elif sd == "away":
                            sa_p = max(0, sa_p - 1)
                    elif et == "red":
                        if sd == "home":
                            rh_p = max(0, rh_p - 1)
                        elif sd == "away":
                            ra_p = max(0, ra_p - 1)
            fc_prev = compute_live_markov_forecast(
                lam_h, lam_a, min_prev, per_prev, "pre" if min_prev <= 0.0 else "in",
                sh_p, sa_p, rh_p, ra_p, pre_hyb,
                sot_h=lstats.get("sot_h"), sot_a=lstats.get("sot_a"),
            )
            fc_now["d5_p1"] = round(fc_now["p1"] - fc_prev["p1"], 1)
            fc_now["d5_px"] = round(fc_now["px"] - fc_prev["px"], 1)
            fc_now["d5_p2"] = round(fc_now["p2"] - fc_prev["p2"], 1)
            fc_now["d5_o25"] = round(fc_now["o25"] - fc_prev["o25"], 1)
            fc_now["d5_btts"] = round(fc_now["btts"] - fc_prev["btts"], 1)

        results_dirty = False
        # 1) Tracked bundle matches: capture live/finished results for Haftanın Maçları rail, and show 48h finished + today matches in Live view
        for m in self.bundle["matches"]:
            ev = next(
                (e for e in espn_events if _team_match_score(m["home"], e["home"]) >= 80 and _team_match_score(m["away"], e["away"]) >= 80),
                None,
            )
            if ev and ev["state"] in ("in", "post"):
                new_res = {
                    "state": ev["state"],
                    "score_h": ev["score_h"],
                    "score_a": ev["score_a"],
                    "clock": ev["clock"],
                }
                if self._tracked_results.get(m["id"]) != new_res:
                    self._tracked_results[m["id"]] = new_res
                    if ev["state"] == "post":
                        results_dirty = True
            dt_m = self._to_trt_dt(ev["kickoff_utc"]) if ev else self._to_trt_dt(m.get("kickoff_utc", ""))
            st_cand = ev["state"] if ev else "pre"
            if not _is_window_match(dt_m, st_cand):
                continue

            det = self.bundle["match_details"].get(m["id"], {})
            fs = det.get("finishing_summary", {})
            lam_h = float(fs.get("home_fin_xg", m.get("H_xG", 1.35)))
            lam_a = float(fs.get("away_fin_xg", m.get("A_xG", 1.20)))
            pre_hyb = [float(m["Hyb1"]), float(m["HybX"]), float(m["Hyb2"])]

            if ev:
                matched_espn_ids.add(ev["espn_id"])
                state, clock, minute, period = ev["state"], ev["clock"], ev["minute"], ev["period"]
                sh, sa, rh, ra = ev["score_h"], ev["score_a"], ev["red_h"], ev["red_a"]
                events_l, lstats = ev["events"], ev["live_stats"]
            else:
                state, clock, minute, period = "pre", "", 0.0, 0
                sh, sa, rh, ra = 0, 0, 0, 0
                events_l, lstats = [], {}

            fc = compute_live_markov_forecast(
                lam_h, lam_a, minute, period, state, sh, sa, rh, ra, pre_hyb,
                sot_h=lstats.get("sot_h"), sot_a=lstats.get("sot_a"),
            )
            if ev and ev["state"] in ("in", "post"):
                self._tracked_results[m["id"]] = {
                    "state": ev["state"],
                    "score_h": ev["score_h"],
                    "score_a": ev["score_a"],
                    "clock": ev["clock"],
                    "p1": fc["p1"],
                    "px": fc["px"],
                    "p2": fc["p2"],
                }
            _attach_5m_deltas(fc, lam_h, lam_a, minute, period, state, sh, sa, rh, ra, pre_hyb, events_l, lstats)
            cards.append({
                "match_id": m["id"],
                "detail_id": m["id"],
                "espn_id": ev["espn_id"] if ev else None,
                "sportoto_no": m.get("sportoto_no"),
                "league": m["league"],
                "league_name": LEAGUE_LABELS.get(m["league"], m["league"]),
                "kickoff_hhmm": dt_m.strftime("%H:%M") if dt_m else "",
                "kickoff_ts": dt_m.timestamp() if dt_m else 0.0,
                "home": m["home"], "away": m["away"],
                "state": state, "clock": clock, "minute": minute, "period": period,
                "score_h": sh, "score_a": sa, "red_h": rh, "red_a": ra,
                "events": events_l, "live_stats": lstats,
                "pre_xg_h": round(lam_h, 2), "pre_xg_a": round(lam_a, 2),
                "pre_hyb": pre_hyb, "pre_score": det.get("predicted_score", "1-1"),
                "forecast": fc,
                "is_tracked": True,
            })

        # 2) Other TODAY matches from our 4 leagues' ESPN scoreboard (e.g. today's Championship / Portugal matches)
        for ev in espn_events:
            if ev["espn_id"] in matched_espn_ids:
                continue
            dt_e = self._to_trt_dt(ev["kickoff_utc"])
            if not _is_window_match(dt_e, ev["state"]):
                continue
            lam_h, lam_a = 1.42, 1.18
            pre_fc = compute_live_markov_forecast(lam_h, lam_a, 0.0, 0, "pre", 0, 0)
            pre_hyb = [pre_fc["p1"], pre_fc["px"], pre_fc["p2"]]
            fc = compute_live_markov_forecast(
                lam_h, lam_a, ev["minute"], ev["period"], ev["state"],
                ev["score_h"], ev["score_a"], ev["red_h"], ev["red_a"], pre_hyb,
                sot_h=ev["live_stats"].get("sot_h"), sot_a=ev["live_stats"].get("sot_a"),
            )
            _attach_5m_deltas(fc, lam_h, lam_a, ev["minute"], ev["period"], ev["state"], ev["score_h"], ev["score_a"], ev["red_h"], ev["red_a"], pre_hyb, ev["events"], ev["live_stats"])
            cards.append({
                "match_id": f"espn_{ev['espn_id']}",
                "detail_id": None,
                "espn_id": ev["espn_id"],
                "sportoto_no": None,
                "league": ev["league"], "league_name": ev["league_name"],
                "kickoff_hhmm": dt_e.strftime("%H:%M") if dt_e else "",
                "kickoff_ts": dt_e.timestamp() if dt_e else 0.0,
                "home": ev["home"], "away": ev["away"],
                "state": ev["state"], "clock": ev["clock"], "minute": ev["minute"], "period": ev["period"],
                "score_h": ev["score_h"], "score_a": ev["score_a"], "red_h": ev["red_h"], "red_a": ev["red_a"],
                "events": ev["events"], "live_stats": ev["live_stats"],
                "pre_xg_h": lam_h, "pre_xg_a": lam_a,
                "pre_hyb": pre_hyb, "pre_score": pre_fc["live_score"],
                "forecast": fc,
                "is_tracked": False,
            })

        if results_dirty:
            self._save_results_cache()

        order_map = {"in": 0, "pre": 1, "post": 2}
        cards.sort(key=lambda c: (order_map.get(c["state"], 3), 0 if c["is_tracked"] else 1, c["sportoto_no"] or 99, -c["kickoff_ts"] if c["state"] == "post" else c["kickoff_ts"]))
        live_cnt = sum(1 for c in cards if c["state"] == "in")
        pre_times = [c["kickoff_hhmm"] for c in cards if c["state"] == "pre" and c["kickoff_hhmm"]]
        next_ko = min(pre_times) if pre_times else None
        payload = {
            "date_trt": now_trt.strftime("%d.%m.%Y"),
            "updated_trt": now_trt.strftime("%H:%M:%S"),
            "source_ok": fetch_ok,
            "live_count": live_cnt,
            "next_kickoff_hhmm": next_ko,
            "auto_odds_active": bool(os.environ.get("THE_ODDS_API_KEY", "").strip()),
            "auto_odds_last_trt": self._auto_odds_last_trt,
            "results_map": dict(self._tracked_results),
            "matches": cards,
        }
        raw_b = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        gz_b = gzip.compress(raw_b, compresslevel=5)
        with self._live_lock:
            self._live_cache = payload
            self._live_cache_raw = raw_b
            self._live_cache_gz = gz_b
            self._live_cache_ts = now
        return payload

    def _safe_fetch_espn(self, lg: str) -> list[dict]:
        try:
            return self._fetch_espn_league(lg)
        except Exception:
            return []

    def live_recalc(self, body: dict) -> dict:
        mid = str(body.get("match_id", ""))
        det = self.bundle["match_details"].get(mid, {})
        m = det.get("match", {})
        fs = det.get("finishing_summary", {})
        lam_h = float(body.get("pre_xg_h") or fs.get("home_fin_xg") or m.get("H_xG") or 1.40)
        lam_a = float(body.get("pre_xg_a") or fs.get("away_fin_xg") or m.get("A_xG") or 1.20)
        pre_hyb = body.get("pre_hyb") or ([float(m["Hyb1"]), float(m["HybX"]), float(m["Hyb2"])] if m else [40.0, 28.0, 32.0])
        minute = float(body.get("minute", 0.0))
        period = int(body.get("period", 1 if minute <= 45 else 2))
        state = str(body.get("state", "in" if minute > 0 else "pre"))
        sh = int(body.get("score_h", 0))
        sa = int(body.get("score_a", 0))
        rh = int(body.get("red_h", 0))
        ra = int(body.get("red_a", 0))
        return compute_live_markov_forecast(lam_h, lam_a, minute, period, state, sh, sa, rh, ra, pre_hyb)

    def play_match(self, match_id: str, seed: int | None = None) -> dict:
        detail = self.bundle["match_details"].get(match_id) or next(iter(self.bundle["match_details"].values()))
        m = detail["match"]
        h_xi = detail["home_tactics"]["xi"]
        a_xi = detail["away_tactics"]["xi"]
        rng = np.random.default_rng(seed)

        def pick_scorer(xi):
            out = [p for p in xi if p["slot_line"] != "GK"]
            w = np.array([0.2 + p["goals"] * 1.4 + p["shots_pm"] * 1.1 + (1.2 if p["slot_line"] == "ATT" else 0.4) for p in out])
            return out[int(rng.choice(len(out), p=w / w.sum()))]["name"]

        def pick_assist(xi, sc):
            out = [p for p in xi if p["slot_line"] != "GK" and p["name"] != sc]
            w = np.array([0.3 + p["assists"] * 1.8 + (0.9 if p["slot_line"] == "MID" else 0.4) for p in out])
            return out[int(rng.choice(len(out), p=w / w.sum()))]["name"]

        sh, sa, xh, xa, rh, ra = 0, 0, 0.0, 0.0, 0, 0
        events, blocks = [], []
        for idx, iv in enumerate(detail["sim_10min"]["intervals"]):
            lh, la = float(iv["exp_h"]), float(iv["exp_a"])
            if idx >= 6:
                if sh < sa:
                    lh *= 1.15
                elif sa < sh:
                    la *= 1.15
            if rh > ra:
                lh *= 0.72
                la *= 1.28
            elif ra > rh:
                la *= 0.72
                lh *= 1.28

            gh = int(rng.poisson(max(0.001, lh)))
            ga = int(rng.poisson(max(0.001, la)))
            xh += lh * float(rng.uniform(0.65, 1.35)) + gh * 0.22
            xa += la * float(rng.uniform(0.65, 1.35)) + ga * 0.22

            bev = []
            lo_m, hi_m = TEN_MIN_STARTS[idx] + 1, min(90, TEN_MIN_ENDS[idx])
            for _ in range(gh):
                sh += 1
                mn = int(rng.integers(lo_m, max(lo_m + 1, hi_m + 1)))
                ms = f"45+{int(rng.integers(1, 5))}'" if (idx == 4 and mn >= 45) else (f"90+{int(rng.integers(1, 6))}'" if (idx == 9 and mn >= 90) else f"{mn}'")
                sc = pick_scorer(h_xi)
                ast = pick_assist(h_xi, sc)
                bev.append({"min_sort": mn, "minute": ms, "team": "home", "type": "goal", "text": f"GOL! {sc} ({m['home']}) · Asist: {ast}", "score": f"{sh}-{sa}"})
            for _ in range(ga):
                sa += 1
                mn = int(rng.integers(lo_m, max(lo_m + 1, hi_m + 1)))
                ms = f"45+{int(rng.integers(1, 5))}'" if (idx == 4 and mn >= 45) else (f"90+{int(rng.integers(1, 6))}'" if (idx == 9 and mn >= 90) else f"{mn}'")
                sc = pick_scorer(a_xi)
                ast = pick_assist(a_xi, sc)
                bev.append({"min_sort": mn, "minute": ms, "team": "away", "type": "goal", "text": f"GOL! {sc} ({m['away']}) · Asist: {ast}", "score": f"{sh}-{sa}"})
            if rng.random() < 0.012:
                side = "home" if rng.random() < 0.48 else "away"
                if side == "home":
                    rh += 1
                    tn = m["home"]
                else:
                    ra += 1
                    tn = m["away"]
                mn = int(rng.integers(lo_m, max(lo_m + 1, hi_m + 1)))
                bev.append({"min_sort": mn, "minute": f"{mn}'", "team": side, "type": "red", "text": f"KIRMIZI KART! ({tn}) 10 kişi", "score": f"{sh}-{sa}"})
            if not bev and rng.random() < 0.55:
                dom_h = rng.random() < (lh / max(lh + la, 0.01))
                tn = m["home"] if dom_h else m["away"]
                shooter = pick_scorer(h_xi if dom_h else a_xi)
                mn = int(rng.integers(lo_m, max(lo_m + 1, hi_m + 1)))
                bev.append({"min_sort": mn, "minute": f"{mn}'", "team": "home" if dom_h else "away", "type": "chance", "text": f"Tehlikeli atak: {shooter} ({tn}) şut fırsatı", "score": f"{sh}-{sa}"})
            bev.sort(key=lambda x: x["min_sort"])
            events.extend(bev)
            blocks.append({"label": iv["label"], "score_h": sh, "score_a": sa, "xg_h": round(xh, 2), "xg_a": round(xa, 2), "events": bev})

        return {
            "match_id": match_id, "home": m["home"], "away": m["away"],
            "final_score": f"{sh} - {sa}", "score_h": sh, "score_a": sa,
            "xg_h": round(xh, 2), "xg_a": round(xa, 2), "red_h": rh, "red_a": ra,
            "events": events, "blocks": blocks,
        }

    def simulate_live(self, body: dict) -> dict:
        lam_h = float(body.get("lam_h", 1.50))
        lam_a = float(body.get("lam_a", 1.20))
        minute = float(body.get("minute", 0.0))
        period = int(body.get("period", 1 if minute <= 45.0 else 2))
        sh0 = int(body.get("score_h", 0))
        sa0 = int(body.get("score_a", 0))
        rh = int(body.get("red_h", 0))
        ra = int(body.get("red_a", 0))
        mid = str(body.get("match_id", "custom"))

        fracs = remaining_phase_fractions(minute, period)
        n_sims = 4000
        seed = zlib.crc32(f"live_{mid}_{minute}_{sh0}_{sa0}_{rh}_{ra}".encode()) & 0xFFFFFFFF
        rng = np.random.default_rng(seed)

        sh = np.full(n_sims, sh0, dtype=np.int32)
        sa = np.full(n_sims, sa0, dtype=np.int32)

        # Red-card multipliers
        rc_h = (0.72 ** rh) * (1.28 ** ra)
        rc_a = (0.72 ** ra) * (1.28 ** rh)

        rem_h_tot = 0.0
        rem_a_tot = 0.0
        phase_probs = []
        for i, pname in enumerate(self.phase_names):
            if fracs[i] <= 0:
                phase_probs.append({"phase": pname, "remaining_frac": 0.0, "any_goal_pct": 0.0})
                continue
            w = float(self.w_tot[i] * fracs[i])
            diff = sh - sa
            if i >= 6:
                mh = np.where(diff < 0, 1.12, np.where(diff > 0, 0.94, 1.0))
                ma = np.where(diff > 0, 1.12, np.where(diff < 0, 0.94, 1.0))
            else:
                mh, ma = 1.0, 1.0
            gh = rng.poisson(np.maximum(1e-4, lam_h * w * rc_h * mh), size=n_sims)
            ga = rng.poisson(np.maximum(1e-4, lam_a * w * rc_a * ma), size=n_sims)
            sh += gh
            sa += ga
            rem_h_tot += float(np.mean(gh))
            rem_a_tot += float(np.mean(ga))
            phase_probs.append({"phase": pname, "remaining_frac": round(float(fracs[i]), 2), "any_goal_pct": round(float(np.mean((gh + ga) > 0)) * 100, 1)})

        p1 = float(np.mean(sh > sa))
        px = float(np.mean(sh == sa))
        p2 = float(np.mean(sh < sa))
        p_o25 = float(np.mean((sh + sa) >= 3))
        p_btts = float(np.mean((sh >= 1) & (sa >= 1)))

        ev_cards = []
        for label, prob, key in [("1 (Ev)", p1, "odds_1"), ("0 (Ber)", px, "odds_x"), ("2 (Dep)", p2, "odds_2"), ("Üst 2.5", p_o25, "odds_o25")]:
            ov = body.get(key)
            if ov not in (None, "") and float(ov) > 1.01:
                o = float(ov)
                ev = prob * o - 1.0
                kq = max(0.0, (prob * (o - 1.0) - (1.0 - prob)) / (o - 1.0)) * 0.25
                ev_cards.append({"market": label, "model_pct": round(prob * 100, 1), "odds": o, "ev_pct": round(ev * 100, 2), "q_kelly_pct": round(kq * 100, 2)})

        return {
            "probs_1x2": {"p1": round(p1 * 100, 1), "px": round(px * 100, 1), "p2": round(p2 * 100, 1)},
            "prob_over25": round(p_o25 * 100, 1),
            "prob_btts": round(p_btts * 100, 1),
            "exp_rem_h": round(rem_h_tot, 2),
            "exp_rem_a": round(rem_a_tot, 2),
            "phases": phase_probs,
            "ev_cards": ev_cards,
        }

    def sportoto_optimize(self, body: dict) -> dict:
        max_cols = int(body.get("max_cols", 243))
        mode = str(body.get("mode", "hybrid"))
        matches = self.bundle["overview"]["sportoto"].get("matches", [])
        p_v6 = np.array([[m["P1"], m["PX"], m["P2"]] for m in matches], dtype=float) / 100.0
        p_mkt = np.array([[m["Mkt1"], m["MktX"], m["Mkt2"]] for m in matches], dtype=float) / 100.0
        p_hyb = np.array([[m["Hyb1"], m["HybX"], m["Hyb2"]] for m in matches], dtype=float) / 100.0
        for arr in (p_v6, p_mkt, p_hyb):
            arr /= arr.sum(axis=1, keepdims=True)
        p_b = p_hyb if mode == "hybrid" else (p_v6 if mode == "v6" else p_mkt)
        cols, n2, n3, ch = best_ticket_for_budget(p_b, max_cols)
        pb_mkt = poisson_binomial_tail_probs(ticket_hit_probs_under(ch, p_b, p_mkt))
        pb_v6 = poisson_binomial_tail_probs(ticket_hit_probs_under(ch, p_b, p_v6))
        marks = [format_mark(p_b[i], int(ch[i])) for i in range(len(matches))]
        return {
            "columns": int(cols), "cost_tl": int(cols * COLUMN_PRICE_TL),
            "n_tek": len(matches) - n2 - n3, "n_cifte": n2, "n_kapali": n3,
            "marks": marks,
            "under_market": {k: round(v * 100, 3) if k == "p_15" else round(v * 100, 2) if k.startswith("p_") else round(v, 2) for k, v in pb_mkt.items()},
            "under_v6": {k: round(v * 100, 3) if k == "p_15" else round(v * 100, 2) if k.startswith("p_") else round(v, 2) for k, v in pb_v6.items()},
        }

    def _load_save_lock_state(self) -> dict:
        default_st = {"locked": False, "updated_at": "", "updated_by": "default_open"}
        try:
            if self._save_lock_path.exists():
                obj = json.loads(self._save_lock_path.read_text(encoding="utf-8"))
                if isinstance(obj, dict) and "locked" in obj:
                    return {
                        "locked": bool(obj.get("locked", False)),
                        "updated_at": str(obj.get("updated_at") or ""),
                        "updated_by": str(obj.get("updated_by") or ""),
                    }
        except Exception:
            pass
        return default_st

    def _resolve_supabase_env(self) -> tuple[str, str]:
        sb_url = os.environ.get("SUPABASE_URL", "").strip().rstrip("/")
        m_dash = re.search(r"supabase\.com/dashboard/project/([a-z0-9]+)", sb_url, flags=re.IGNORECASE)
        if m_dash:
            sb_url = f"https://{m_dash.group(1)}.supabase.co"
        sb_key = os.environ.get("SUPABASE_ANON_KEY", "").strip()
        return sb_url, sb_key

    def set_manual_save_lock(self, locked: bool, auth_header: str) -> tuple[dict, int]:
        sb_url, sb_key = self._resolve_supabase_env()
        if sb_url and sb_key:
            tok = ""
            if auth_header and auth_header.lower().startswith("bearer "):
                tok = auth_header[7:].strip()
            if not tok:
                return {"error": "missing_token"}, 401
            try:
                req = urllib.request.Request(
                    f"{sb_url}/auth/v1/user",
                    headers={"Authorization": f"Bearer {tok}", "apikey": sb_key, "User-Agent": "ICTUSFootball/1.0"},
                )
                with urllib.request.urlopen(req, timeout=6) as resp:
                    u = json.loads(resp.read().decode("utf-8"))
                email = str(u.get("email") or "").strip().lower()
                if email != "bthnson@gmail.com":
                    return {"error": "forbidden"}, 403
            except Exception as exc:
                return {"error": f"auth_verify_failed: {exc}"}, 401
        now_str = datetime.now(TRT_TZ).strftime("%d.%m.%Y %H:%M")
        new_st = {"locked": bool(locked), "updated_at": now_str, "updated_by": "bthnson@gmail.com"}
        with self._save_lock_lock:
            self._save_lock_state = new_st
            try:
                self._save_lock_path.write_text(json.dumps(new_st, ensure_ascii=False), encoding="utf-8")
            except Exception:
                pass
        return {"ok": True, "save_locked": new_st["locked"], "save_lock_updated_at": now_str}, 200

    def get_auth_config(self) -> dict:
        sb_url, sb_key = self._resolve_supabase_env()
        wlbl = str(self.bundle.get("week_label") or "Hafta 25")
        st_matches = [m for m in self.bundle.get("matches", []) if m.get("is_sportoto")]
        ko_list = sorted(str(m.get("kickoff_utc") or "").strip() for m in st_matches if m.get("kickoff_utc"))
        first_ko_full = ko_list[0] if ko_list else ""
        first_ko_date = first_ko_full[:10]
        first_ko_trt = ""
        if first_ko_full:
            dt_trt = self._to_trt_dt(first_ko_full)
            if dt_trt:
                mo_tr = ["Oca", "Şub", "Mar", "Nis", "May", "Haz", "Tem", "Ağu", "Eyl", "Eki", "Kas", "Ara"][dt_trt.month - 1]
                first_ko_trt = f"{dt_trt.day} {mo_tr} {dt_trt.strftime('%H:%M')}"
        with self._save_lock_lock:
            save_locked = bool(self._save_lock_state.get("locked", False))
            save_lock_updated_at = str(self._save_lock_state.get("updated_at") or "")
        m_wk = re.search(r"(\d+)\.\s*hafta|hafta\s*(\d+)", wlbl.lower())
        wk_part = f"hafta_{m_wk.group(1) or m_wk.group(2)}" if m_wk else "hafta"
        week_key = f"{first_ko_date}_{wk_part}" if first_ko_date else wk_part
        return {
            "configured": bool(sb_url and sb_key),
            "supabase_url": sb_url,
            "supabase_anon_key": sb_key,
            "google_client_id": os.environ.get("GOOGLE_CLIENT_ID", "").strip(),
            "week_key": week_key,
            "week_label": wlbl,
            "first_kickoff_utc": first_ko_full,
            "first_kickoff_trt": first_ko_trt,
            "save_locked": save_locked,
            "save_lock_updated_at": save_lock_updated_at,
            "save_lock_manual": True,
        }


APP = RenderApp()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def _accepts_gzip(self) -> bool:
        return "gzip" in (self.headers.get("Accept-Encoding") or "").lower()

    def _send_bytes(self, raw: bytes, gz: bytes | None, ctype: str, status: int = 200, cache_ctrl: str = "no-store"):
        use_gz = gz is not None and self._accepts_gzip()
        body = gz if use_gz else raw
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache_ctrl)
        if use_gz:
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj: dict, status: int = 200):
        data = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        gz = gzip.compress(data, compresslevel=5) if len(data) > 1024 and self._accepts_gzip() else None
        self._send_bytes(data, gz, "application/json; charset=utf-8", status=status)

    def do_GET(self):
        path = urlparse(self.path).path
        norm_path = path.rstrip("/") or "/"
        is_spa_route = norm_path in (
            "/", "/index.html",
            "/haftanin-maclari", "/mac-analizi", "/kolon-planlayici", "/canli-mac", "/planlarim", "/admin",
            "/week", "/matches", "/analiz", "/kolon", "/canli", "/takip", "/profil",
            "/analysis", "/planner", "/live", "/plans", "/tracker",
        ) or norm_path.startswith("/haftanin-maclari/") or norm_path.startswith("/mac-analizi/")
        if is_spa_route:
            with APP._cache_lock:
                raw, gz = APP.html_bytes, APP._html_gz
            self._send_bytes(raw, gz, "text/html; charset=utf-8")
        elif path in APP._static_assets:
            ctype, raw, gz = APP._static_assets[path]
            self._send_bytes(raw, gz, ctype, cache_ctrl="public, max-age=86400")
        elif path == "/healthz":
            self._json({"status": "ok"})
        elif path == "/api/auth_config":
            self._json(APP.get_auth_config())
        elif path == "/api/auto_refresh":
            self._json(APP.trigger_auto_odds_refresh(force=False))
        elif path == "/api/matches":
            with APP._cache_lock:
                raw, gz = APP._matches_pair
            self._send_bytes(raw, gz, "application/json; charset=utf-8")
        elif path.startswith("/api/match/"):
            mid = path.split("/api/match/", 1)[1].strip("/")
            with APP._cache_lock:
                raw, gz = APP._detail_pairs.get(mid, APP._default_detail_pair)
            self._send_bytes(raw, gz, "application/json; charset=utf-8")
        elif path == "/api/overview":
            with APP._cache_lock:
                raw, gz = APP._overview_pair
            self._send_bytes(raw, gz, "application/json; charset=utf-8")
        elif path == "/api/live_matches":
            qs = parse_qs(urlparse(self.path).query)
            force = qs.get("force", ["0"])[0] == "1"
            raw, gz = APP.get_live_matches_bytes(force=force)
            self._send_bytes(raw, gz, "application/json; charset=utf-8")
        elif path.startswith("/api/live_detail/"):
            parts = path.split("/api/live_detail/", 1)[1].strip("/").split("/")
            if len(parts) == 2:
                raw, gz = APP.get_live_detail_bytes(parts[0], parts[1])
                self._send_bytes(raw, gz, "application/json; charset=utf-8")
            else:
                self._json({"ok": False, "stats": {}}, 400)
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        path = urlparse(self.path).path
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
        if path == "/api/play_match":
            seed = body.get("seed")
            self._json(APP.play_match(str(body.get("match_id", "st_01")), int(seed) if seed is not None else None))
        elif path == "/api/simulate_live":
            self._json(APP.simulate_live(body))
        elif path == "/api/live_recalc":
            self._json(APP.live_recalc(body))
        elif path == "/api/sportoto_optimize":
            self._json(APP.sportoto_optimize(body))
        elif path == "/api/admin/save_lock":
            res, code = APP.set_manual_save_lock(bool(body.get("locked", False)), self.headers.get("Authorization", ""))
            self._json(res, status=code)
        else:
            self._json({"error": "not found"}, 404)


class ICTUSHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 128


def main():
    port = int(os.environ.get("PORT", "8765"))
    srv = ICTUSHTTPServer(("0.0.0.0", port), Handler)
    print(f"ICTUS Football server listening on 0.0.0.0:{port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
