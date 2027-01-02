"""Standalone Ultra-Lightweight Render Free Web Service for Football Simulator v6.0.

Requires ONLY Python stdlib + numpy (~40 MB RAM, <0.3s cold start).
"""

from __future__ import annotations

import gzip
import hashlib
import itertools
import json
import math
import os
import re
import threading
import time
import unicodedata
import urllib.request
import uuid
import zlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

import numpy as np

from auto_update_leagues import (
    FORMATION_SLOTS,
    _build_xi,
    _is_bus_form,
    _is_sportoto_week_finished,
    _set_sportoto_pending_if_finished,
)
from legal_pages import build_ads_txt, build_robots_txt, build_sitemap_xml, render_legal_page
import api_football_client as af_client
from lobby_moderation import moderate_message as _mod_lobby_msg, normalize_word as _mod_norm_word, validate_username as _mod_validate_uname
from special_ui import build_special_ui_payload
from u4b_shield import (
    MS_PICK_FLOOR,
    apply_6x6_score_calibration,
    apply_u4b_hybrid_blend,
    compute_u4b_shield,
    pick_calibrated_exact_score,
)
from player_event_engine import compute_confirmed_xi_adjustment

BASE_DIR = Path(__file__).resolve().parent
ADMIN_EMAIL = "bthnson@gmail.com"
TRT_TZ = timezone(timedelta(hours=3))
LIVE_LEAGUES = ("eng.1", "eng.2", "tur.1", "esp.1", "ita.1", "ger.1", "fra.1", "ned.1", "por.1", "bel.1")
LEAGUE_LABELS = {
    "eng.1": "Premier League",
    "eng.2": "Championship",
    "tur.1": "Süper Lig",
    "esp.1": "La Liga",
    "ita.1": "Serie A",
    "ger.1": "Bundesliga",
    "fra.1": "Ligue 1",
    "ned.1": "Eredivisie",
    "por.1": "Liga Portugal",
    "bel.1": "Pro League",
}

def _ou_line_to_o25(p_over: float, line: float) -> float:
    """Convert Poisson P(Total > line) (for ESPN 1.5 / 2.5 / 3.5 total lines) into equivalent P(Total >= 3)."""
    p_over = max(0.03, min(0.97, float(p_over)))
    if abs(line - 2.5) < 0.05:
        return p_over
    k_max = int(math.floor(line))
    lo, hi = 0.3, 8.0
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        cdf = sum(math.exp(-mid) * (mid ** k) / math.factorial(k) for k in range(k_max + 1))
        if (1.0 - cdf) < p_over:
            lo = mid
        else:
            hi = mid
    lam = 0.5 * (lo + hi)
    cdf2 = math.exp(-lam) * (1.0 + lam + 0.5 * lam * lam)
    return max(0.05, min(0.95, 1.0 - cdf2))

# 18 five-minute time-intensity weights (aligned with ICTUS v6.5 Markov engine)
MARKOV_TW = np.array([0.047] * 8 + [0.068] + [0.052] * 8 + [0.090], dtype=float)
MARKOV_TW /= MARKOV_TW.sum()
BIN_BOUNDS = [
    (1, 0, 5), (1, 5, 10), (1, 10, 15), (1, 15, 20), (1, 20, 25),
    (1, 25, 30), (1, 30, 35), (1, 35, 40), (1, 40, 46),
    (2, 45, 50), (2, 50, 55), (2, 55, 60), (2, 60, 65), (2, 65, 70),
    (2, 70, 75), (2, 75, 80), (2, 80, 85), (2, 85, 96),
]


def _apply_z00_draw_lift(hyb1: float, hybx: float, hyb2: float, p00_ctx_pct: float) -> tuple[float, float, float, float]:
    """Backtest-calibrated 0-0 deadlock draw lift strictly for the 15-match planner layer.
    Calibrated on 725-match / 48-week blind OOS 2026-27 evaluation (12+ hit rate +1 to +2 weeks/48).
    """
    h1, hx, h2 = float(hyb1), float(hybx), float(hyb2)
    tot = h1 + hx + h2
    if tot <= 0:
        return 33.3, 33.4, 33.3, 0.0
    h1, hx, h2 = (h1 / tot) * 100.0, (hx / tot) * 100.0, (h2 / tot) * 100.0
    p00 = float(p00_ctx_pct or 0.0)
    boost = 3.0 if p00 >= 10.5 else (1.8 if p00 >= 9.0 else 0.0)
    if boost <= 0.0:
        return round(h1, 1), round(hx, 1), round(h2, 1), 0.0
    new_hx = min(36.0, hx + boost)
    d = max(0.0, new_hx - hx)
    if d <= 0.0:
        return round(h1, 1), round(hx, 1), round(h2, 1), 0.0
    rem = max(1e-6, h1 + h2)
    new_h1 = h1 - d * (h1 / rem)
    new_h2 = 100.0 - new_h1 - new_hx
    return round(new_h1, 1), round(new_hx, 1), round(new_h2, 1), round(d, 1)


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
        if len(top_scores) >= 5:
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
        # Sanitize tactics schemas across all 9 leagues (guarantees recent_form & formations_dist are lists!)
        for det in (self.bundle.get("match_details") or {}).values():
            for tk in ("home_tactics", "away_tactics"):
                t = det.get(tk)
                if not isinstance(t, dict):
                    continue
                rf = t.get("recent_form")
                if isinstance(rf, str):
                    t["recent_form"] = [c for c in re.split(r"[-\s,]+", rf.strip()) if c][:5]
                elif not isinstance(rf, list):
                    t["recent_form"] = []
                fd = t.get("formations_dist")
                if isinstance(fd, dict):
                    t["formations_dist"] = [{"formation": str(k), "count": 10, "pct": float(v)} for k, v in fd.items()]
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
        for _m in self.bundle.get("matches", []):
            _fs = _m.get("final_score")
            if isinstance(_fs, dict) and _fs.get("state") == "post" and _m.get("id") not in self._tracked_results:
                self._tracked_results[_m["id"]] = dict(_fs)
        self._save_lock_path = BASE_DIR / "admin_save_lock.json"
        self._save_lock_lock = threading.Lock()
        self._save_lock_state: dict = self._load_save_lock_state()
        self._special_access_path = BASE_DIR / "special_access.json"
        self._special_access_lock = threading.Lock()
        self._special_access_emails: set[str] = self._load_special_access_emails()
        self._special_db_cache: dict[str, tuple[bool, float]] = {}
        self._lobby_lock = threading.Lock()
        self._lobby_store_path = BASE_DIR / "lobby_store_cache.json"
        self._lobby_store: dict = self._load_lobby_store()
        self._lobby_rate: dict[str, tuple[float, str, float]] = {}
        self._lobby_last_purge_ts: float = 0.0
        self._odds_lock = threading.Lock()
        self._auto_odds_running: bool = False
        self._auto_odds_last_ts: float = 0.0
        self._auto_odds_last_trt: str | None = None
        self._auto_odds_last_status: str = "ready_15m_unlimited"
        self._prematch_lock_min: float = 2.0  # Unconditional server-clock freeze 2 minutes before kickoff
        self._prematch_locks_path = BASE_DIR / "prematch_locks_cache.json"
        self._prematch_locks: dict[str, dict] = {}
        self._prematch_locks_cloud_ok: bool = False
        self._orig_v6_baselines: dict[str, dict] = {
            m["id"]: {
                "P": (float(m.get("P1") or 33.3), float(m.get("PX") or 33.3), float(m.get("P2") or 33.4)),
                "xg": (float(m.get("H_xG") or 1.25), float(m.get("A_xG") or 1.15)),
                "Hyb0": (float(m.get("Hyb1") or 33.3), float(m.get("HybX") or 33.3), float(m.get("Hyb2") or 33.4)),
                "o25": float(m.get("Over25") or 52.0),
            }
            for m in self.bundle.get("matches", [])
        }
        self._load_and_hydrate_prematch_locks()
        self._apply_u4b_to_upcoming_on_boot()
        self._maybe_rollover_sportoto_week(rebuild_cache=False)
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

    def _rebuild_http_caches(self, refreshing: bool | None = None):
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
        # Public caches strip Special-Mode fields (sportoto / is_sportoto / sportoto_no / toto_q / pq_fav)
        strip_keys = ("is_sportoto", "sportoto_no", "toto_q", "pq_fav")
        pub_matches = [
            {k: v for k, v in m.items() if k not in strip_keys}
            for m in self.bundle["matches"]
        ]
        pub_ov = {k: v for k, v in self.bundle["overview"].items() if k != "sportoto"}
        pub_ov["auto_updated_trt"] = str(self.bundle.get("auto_updated_trt") or "")
        is_ref = (self._auto_odds_last_trt is None or self._auto_odds_running) if refreshing is None else bool(refreshing)
        pub_ov["server_refreshing"] = is_ref
        pub_ov["server_updated_trt"] = str(self._auto_odds_last_trt or "")
        pub_ov["prematch_lock_min"] = int(round(self._prematch_lock_min))
        pub_ov["prematch_locks_count"] = sum(1 for v in self._prematch_locks.values() if isinstance(v, dict) and v.get("locked"))
        pub_ov["prematch_locks_cloud"] = bool(self._prematch_locks_cloud_ok)
        m_raw = json.dumps({"matches": pub_matches}, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        m_gz = gzip.compress(m_raw, compresslevel=6)
        ov_raw = json.dumps(pub_ov, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ov_gz = gzip.compress(ov_raw, compresslevel=6)
        det_cache: dict[str, tuple[bytes, bytes]] = {}
        for mid, det in self.bundle["match_details"].items():
            # Public /api/match/<id> strips Special-Mode crowding/Spor Toto fields (re-hydrated via /api/special_bundle for approved users!)
            if isinstance(det, dict) and isinstance(det.get("match"), dict):
                pub_m = {k: v for k, v in det["match"].items() if k not in strip_keys}
                pub_det = dict(det)
                pub_det["match"] = pub_m
            else:
                pub_det = det
            dr = json.dumps(pub_det, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            det_cache[mid] = (dr, gzip.compress(dr, compresslevel=6))
        with self._cache_lock:
            self._html_gz = html_gz
            self._matches_pair = (m_raw, m_gz)
            self._overview_pair = (ov_raw, ov_gz)
            self._detail_pairs = det_cache
            self._default_detail_pair = next(iter(det_cache.values()))

    def _has_upcoming_match_window(self) -> bool:
        """True if at least 1 tracked match has not kicked off yet (within next 7 days)."""
        now_trt = datetime.now(TRT_TZ)
        for m in self.bundle["matches"]:
            dt = self._to_trt_dt(str(m.get("kickoff_utc", "")))
            if dt is None:
                continue
            hrs = (dt - now_trt).total_seconds() / 3600.0
            if -0.25 <= hrs <= 168.0:
                return True
        return False

    def _get_adaptive_odds_schedule(self) -> tuple[int, str, str]:
        """Europe (CET UTC+1: Germany..Western EU) to Turkey (TRT UTC+3) energy-saving schedule.
        - Sleep (02:00-09:00 TRT / 00:00-07:00 CET): every 3 hours (10,800s)
        - Work/Day (Weekdays 09:00-17:00 TRT, Weekends 09:00-13:00 TRT): every 1 hour (3,600s)
        - Match Windows (Weekdays 17:00-02:00 TRT, Weekends 13:00-02:00 TRT, OR within 2h of any kickoff): every 15 min (900s)
        """
        now_trt = datetime.now(TRT_TZ)
        # If any tracked match is within 2 hours of kickoff (or live -2h..+2h), always use 15-min match cadence!
        for m in self.bundle.get("matches", []):
            dt = self._to_trt_dt(str(m.get("kickoff_utc") or ""))
            if dt is None:
                continue
            hrs = (dt - now_trt).total_seconds() / 3600.0
            if -2.0 <= hrs <= 2.0:
                return 900, "match_window_15m", "Maç Penceresi (15 dk)"
        hr = now_trt.hour
        is_weekend = now_trt.weekday() in (5, 6)  # Sat, Sun
        if 2 <= hr < 9:
            return 10800, "sleep_3h", "Uyku / Gece Modu (3 saat)"
        match_start_hr = 13 if is_weekend else 17
        if hr >= match_start_hr or hr < 2:
            return 900, "match_window_15m", "Maç Penceresi (15 dk)"
        return 3600, "work_hours_1h", "İş / Gündüz Modu (1 saat)"

    def _maybe_rollover_sportoto_week(self, rebuild_cache: bool = True, now_override: datetime | None = None) -> str:
        """Runs ONLY >= 1 hour after the last match of the current Spor Toto week finishes (last KO + 4h).
        Zero external AI API calls, zero fake matches: switches cleanly to 'pending_bulletin'
        ('Çok yakında yüklenecek') until the official new week bulletin is loaded.
        """
        now_trt = now_override or datetime.now(TRT_TZ)
        if not _is_sportoto_week_finished(self.bundle, now_trt):
            return "still_active"
        st_cur = (self.bundle.get("overview") or {}).get("sportoto") or {}
        if st_cur.get("status") == "pending_bulletin":
            return "already_pending"
        with self._odds_lock:
            if not _is_sportoto_week_finished(self.bundle, now_trt):
                return "still_active"
            res = _set_sportoto_pending_if_finished(
                self.bundle,
                self.bundle.get("matches", []),
                self.bundle.get("match_details", {}),
                now_trt,
            )
            if res == "pending_bulletin" and rebuild_cache:
                self._rebuild_http_caches()
            return res

    def _start_auto_odds_thread(self):
        """Europe-to-Turkey adaptive scheduler: 3h sleep / 1h work / 15m match window + instant Spor Toto rollover."""
        def _loop():
            time.sleep(0.5)  # Bind /healthz first, then warm live odds & timestamp immediately
            while True:
                try:
                    self._maybe_rollover_sportoto_week(rebuild_cache=True)
                    self.trigger_auto_odds_refresh(force=False)
                except Exception:
                    pass
                # Wake every 60s to re-evaluate time window boundaries & post-week rollover cleanly!
                time.sleep(60)

        t = threading.Thread(target=_loop, daemon=True)
        t.start()

    def maybe_trigger_stale_refresh_async(self):
        """Sleep-proof Render free-tier trigger respecting current adaptive interval (3h / 1h / 15m)."""
        if self._auto_odds_running:
            return
        interval_sec, _, _ = self._get_adaptive_odds_schedule()
        if self._auto_odds_last_ts > 0 and (time.time() - self._auto_odds_last_ts) < max(300.0, interval_sec - 45.0):
            return
        def _bg():
            try:
                self.trigger_auto_odds_refresh(force=False)
            except Exception:
                pass
        threading.Thread(target=_bg, daemon=True).start()

    @staticmethod
    def _american_to_prob(val) -> float | None:
        if val is None:
            return None
        s = str(val).strip().upper()
        if not s:
            return None
        if s == "EVEN":
            return 0.5
        try:
            num = float(s.replace("+", ""))
        except Exception:
            return None
        if num == 0:
            return None
        if num > 0:
            return 100.0 / (num + 100.0)
        return abs(num) / (abs(num) + 100.0)

    # Smooth zero-noise historical score prior P_AVG (calibrated on 2024-2025 train matches)
    _U4B_P_AVG = np.array([
        [0.0560, 0.0680, 0.0490, 0.0250, 0.0095, 0.0030],
        [0.0840, 0.1180, 0.0750, 0.0360, 0.0140, 0.0045],
        [0.0640, 0.0890, 0.0610, 0.0300, 0.0120, 0.0038],
        [0.0360, 0.0470, 0.0330, 0.0165, 0.0068, 0.0022],
        [0.0155, 0.0205, 0.0145, 0.0075, 0.0030, 0.0010],
        [0.0055, 0.0075, 0.0052, 0.0027, 0.0011, 0.0004],
    ], dtype=float)
    _U4B_P_AVG = _U4B_P_AVG / _U4B_P_AVG.sum()

    @staticmethod
    def _dc_raw_matrix(lh: float, la: float, rho: float = -0.05, max_g: int = 8) -> np.ndarray:
        lh = max(0.22, min(4.0, lh))
        la = max(0.22, min(4.0, la))
        ph = np.array([math.exp(-lh) * (lh ** k) / math.factorial(k) for k in range(max_g)], dtype=float)
        pa = np.array([math.exp(-la) * (la ** k) / math.factorial(k) for k in range(max_g)], dtype=float)
        mat = np.outer(ph, pa)
        mat[0, 0] *= max(0.05, 1.0 - lh * la * rho)
        mat[0, 1] *= max(0.05, 1.0 + lh * rho)
        mat[1, 0] *= max(0.05, 1.0 + la * rho)
        mat[1, 1] *= max(0.05, 1.0 - rho)
        s = float(mat.sum())
        return mat / s if s > 0 else mat

    @classmethod
    def _solve_consistent_lambdas(cls, p1_pct: float, p2_pct: float, o25_pct: float, base_lh: float, base_la: float) -> tuple[float, float]:
        """Un-shrink (H_xG, A_xG) to stay mathematically consistent with (Hyb1, Hyb2, Over25)."""
        t1 = max(0.03, min(0.92, p1_pct / 100.0))
        t2 = max(0.03, min(0.92, p2_pct / 100.0))
        to = max(0.22, min(0.84, o25_pct / 100.0))
        lo, hi = 1.0, 4.8
        for _ in range(16):
            mid = 0.5 * (lo + hi)
            if 1.0 - math.exp(-mid) * (1.0 + mid + 0.5 * mid * mid) < to:
                lo = mid
            else:
                hi = mid
        tot = 0.5 * (lo + hi)
        lh = max(0.32, tot * (0.5 + 0.35 * (t1 - t2)))
        la = max(0.30, tot - lh)
        step = 0.25

        def _loss(x: float, y: float) -> float:
            if x < 0.28 or y < 0.28 or x > 3.8 or y > 3.8:
                return 1e9
            mt = cls._dc_raw_matrix(x, y)
            m1 = float(np.tril(mt, -1).sum())
            m2 = float(np.triu(mt, 1).sum())
            mo = float(sum(mt[i, j] for i in range(8) for j in range(8) if i + j >= 3))
            return 2.5 * (m1 - t1) ** 2 + 2.5 * (m2 - t2) ** 2 + 1.8 * (mo - to) ** 2

        cur = _loss(lh, la)
        for _ in range(24):
            imp = False
            for dx, dy in ((step, 0), (-step, 0), (0, step), (0, -step), (step, -step), (-step, step), (step, step), (-step, -step)):
                v = _loss(lh + dx, la + dy)
                if v < cur:
                    cur, lh, la, imp = v, lh + dx, la + dy, True
            if not imp:
                step *= 0.5
                if step < 0.008:
                    break
        return round(0.82 * lh + 0.18 * base_lh, 2), round(0.82 * la + 0.18 * base_la, 2)

    @staticmethod
    def _hybrid_dc_markov(lh: float, la: float, lead_boost: float = 0.24, trail_boost: float = 0.14, deadlock_damp: float = 0.10, rho: float = -0.04, max_g: int = 8) -> np.ndarray:
        """Empirical 6-phase Game-State Markov Cascade (counter-attack lead_boost > trail_boost + 0-0 lock-in) + DC rho."""
        state = np.zeros((max_g, max_g), dtype=float)
        state[0, 0] = 1.0
        phase_w = (0.135, 0.155, 0.175, 0.165, 0.175, 0.195)
        scale = 1.0 / (1.0 + 0.16 * (lead_boost + trail_boost))
        lh_s, la_s = max(0.20, lh * scale), max(0.20, la * scale)
        for ph_idx, w in enumerate(phase_w):
            nxt = np.zeros((max_g, max_g), dtype=float)
            for i in range(max_g):
                for j in range(max_g):
                    p_ij = state[i, j]
                    if p_ij < 1e-10:
                        continue
                    mh = ma = 1.0
                    if ph_idx >= 3:
                        if i > j:
                            mh, ma = 1.0 + lead_boost, 1.0 + trail_boost
                        elif j > i:
                            ma, mh = 1.0 + lead_boost, 1.0 + trail_boost
                        elif i == 0 and j == 0 and ph_idx >= 4:
                            mh = ma = 1.0 - deadlock_damp
                    bh = max(0.01, lh_s * w * mh)
                    ba = max(0.01, la_s * w * ma)
                    eh = (math.exp(-bh), math.exp(-bh) * bh, max(0.0, 1.0 - math.exp(-bh) * (1.0 + bh)))
                    ea = (math.exp(-ba), math.exp(-ba) * ba, max(0.0, 1.0 - math.exp(-ba) * (1.0 + ba)))
                    for dh in range(3):
                        ni = min(max_g - 1, i + dh)
                        for da in range(3):
                            nj = min(max_g - 1, j + da)
                            nxt[ni, nj] += p_ij * eh[dh] * ea[da]
            state = nxt
        state[0, 0] *= max(0.05, 1.0 - lh * la * rho)
        state[0, 1] *= max(0.05, 1.0 + lh * rho)
        state[1, 0] *= max(0.05, 1.0 + la * rho)
        state[1, 1] *= max(0.05, 1.0 - rho)
        tot = float(state.sum())
        return state / tot if tot > 0 else state

    @staticmethod
    def _ipf_rake_matrix(mat: np.ndarray, p1: float, px: float, p2: float, o25: float | None = None, iters: int = 6) -> np.ndarray:
        """Exact Iterative Proportional Fitting (Raking) locking score matrix to calibrated (P1, PX, P2) & Over25."""
        m = mat.copy()
        gi, gj = np.indices(m.shape)
        mh, md, ma = gi > gj, gi == gj, gj > gi
        mo = (gi + gj) >= 3
        mu = ~mo
        for _ in range(iters):
            for mk, tgt in ((mh, p1), (md, px), (ma, p2)):
                s = float(m[mk].sum())
                if s > 1e-8:
                    m[mk] *= (tgt / s)
            if o25 is not None and 0.10 < o25 < 0.92:
                so, su = float(m[mo].sum()), float(m[mu].sum())
                if so > 1e-8:
                    m[mo] *= (o25 / so)
                if su > 1e-8:
                    m[mu] *= ((1.0 - o25) / su)
        s_all = float(m.sum())
        return m / s_all if s_all > 0 else m

    @staticmethod
    def _apply_bayesian_00_context(mat8: np.ndarray, px_pct: float, z00_ctx: dict | None) -> tuple[np.ndarray, float]:
        """6-Signal Zero-Overfit Bayesian 0-0 Context Network (+0.0144 blind OOS AUC across 1,507 real matches)."""
        p00_base = float(mat8[0, 0])
        if not z00_ctx or p00_base <= 1e-5 or p00_base >= 0.95:
            return mat8, p00_base
        tf = 1.0 if z00_ctx.get("tired_fav") else 0.0
        eu = 1.0 if z00_ctx.get("euro_sandwich") else 0.0
        ma = 1.0 if z00_ctx.get("missing_att") else 0.0
        bus = float(min(2, int(z00_ctx.get("bus_sum") or 0)))
        lsot = 1.0 if float(z00_ctx.get("sot_sum") or 9.0) <= 7.8 else 0.0
        hfoul = 1.0 if float(z00_ctx.get("fouls_sum") or 21.0) >= 24.5 else 0.0
        mw = 1.0 if z00_ctx.get("is_midweek") else 0.0
        px_dec = px_pct / 100.0

        logit = math.log(p00_base / (1.0 - p00_base))
        boost = (
            0.20 * tf
            + 0.15 * eu
            + 0.14 * ma
            + 0.09 * bus
            + 0.07 * lsot
            + 0.05 * hfoul
            + 0.05 * mw
            + 1.35 * max(0.0, px_dec - 0.275)
        )
        p00_new = 1.0 / (1.0 + math.exp(-(logit + boost - 0.085)))
        p00_new = max(0.015, min(0.24, p00_new))
        m_out = mat8.copy()
        rem = max(1e-6, 1.0 - float(m_out[0, 0]))
        m_out *= (1.0 - p00_new) / rem
        m_out[0, 0] = p00_new
        s = float(m_out.sum())
        return (m_out / s if s > 0 else m_out), p00_new

    @classmethod
    def _dc_recalc_match_outputs(cls, lam_h: float, lam_a: float, p1_pct: float, px_pct: float, p2_pct: float, target_o25_pct: float | None = None, d_tot: float = 0.0, z00_ctx: dict | None = None) -> dict:
        """U4b Champion Engine + 6-Signal Bayesian 0-0 Context Network."""
        tot_b = lam_h + lam_a
        gd_b = lam_h - lam_a
        lb = max(0.12, min(0.34, 0.20 + 0.08 * abs(gd_b) + 0.10 * max(0.0, tot_b - 2.6) + 0.15 * max(0.0, d_tot)))
        tb = max(0.08, min(0.24, 0.12 + 0.06 * max(0.0, tot_b - 2.5)))
        dd = max(0.04, min(0.20, 0.08 + 0.08 * max(0.0, 2.55 - tot_b) + 0.15 * max(0.0, -d_tot)))
        mat = cls._hybrid_dc_markov(lam_h, lam_a, lead_boost=lb, trail_boost=tb, deadlock_damp=dd, rho=-0.04, max_g=8)

        s12 = max(1e-6, p1_pct + px_pct + p2_pct)
        o25_tgt = (target_o25_pct / 100.0) if (target_o25_pct is not None and 12.0 <= target_o25_pct <= 90.0) else None
        mat = cls._ipf_rake_matrix(mat, p1_pct / s12, px_pct / s12, p2_pct / s12, o25=o25_tgt, iters=6)
        mat = apply_6x6_score_calibration(mat, p1_pct, px_pct, p2_pct, target_o25_pct=target_o25_pct, blend_strength=1.0)
        mat, p00_ctx = cls._apply_bayesian_00_context(mat, px_pct, z00_ctx)
        max_g = 8

        p_o15 = float(1.0 - (mat[0, 0] + mat[1, 0] + mat[0, 1])) * 100.0
        p_o25 = float(sum(mat[i, j] for i in range(max_g) for j in range(max_g) if i + j >= 3)) * 100.0
        p_u25 = 100.0 - p_o25
        p_u35 = float(sum(mat[i, j] for i in range(max_g) for j in range(max_g) if i + j <= 3)) * 100.0
        p_o35 = 100.0 - p_u35
        p_btts = float(sum(mat[i, j] for i in range(1, max_g) for j in range(1, max_g))) * 100.0
        p_blowout2 = float(sum(mat[i, j] for i in range(max_g) for j in range(max_g) if abs(i - j) >= 2)) * 100.0

        # Phase 29 Calibrated Pure MAP inside Side + Tempo Coherent Mask + 6-Signal Bayesian 0-0 Lock Detector
        m6 = mat[:6, :6]
        bi, bj, top_p = pick_calibrated_exact_score(mat, p1_pct, px_pct, p2_pct, p_o25, p00_ctx, z00_ctx=z00_ctx)

        scores = sorted(((float(m6[i, j]), i, j) for i in range(6) for j in range(6)), reverse=True)
        pred_score = f"{bi}-{bj}"
        pred_score_prob = round(top_p * 100.0, 1)

        # Primary pick: anchored strictly to AI predicted_score side (bi, bj) so Ana Tahmin NEVER contradicts AI Skor!
        # Phase 28: raised MS floor to 62% (eliminates fragile 53-61% naked MS picks -> +8 to +12pp Blind OOS reliability!)
        sc_side = "1" if bi > bj else ("2" if bj > bi else "X")
        sc_tot = bi + bj
        if sc_side == "1" and p1_pct >= MS_PICK_FLOOR and p1_pct >= p2_pct:
            p1_pick = {"kind": "ms", "code": "1", "tr": f"MS 1 · %{round(p1_pct)}", "en": f"Home · {round(p1_pct)}%", "pct": round(p1_pct, 1)}
        elif sc_side == "2" and p2_pct >= MS_PICK_FLOOR and p2_pct > p1_pct:
            p1_pick = {"kind": "ms", "code": "2", "tr": f"MS 2 · %{round(p2_pct)}", "en": f"Away · {round(p2_pct)}%", "pct": round(p2_pct, 1)}
        else:
            dc_1x = p1_pct + px_pct
            dc_x2 = px_pct + p2_pct
            dc_12 = p1_pct + p2_pct
            if sc_side == "X":
                best_dc_p, best_dc_c = (dc_1x, "1X") if dc_1x >= dc_x2 else (dc_x2, "X2")
            elif sc_side == "1":
                best_dc_p, best_dc_c = (dc_12, "12") if (px_pct < 26.5 and dc_12 >= dc_1x + 3.0) else (dc_1x, "1X")
            else:
                best_dc_p, best_dc_c = (dc_12, "12") if (px_pct < 26.5 and dc_12 >= dc_x2 + 3.0) else (dc_x2, "X2")
            p1_pick = {"kind": "dc", "code": best_dc_c, "tr": f"ÇŞ {best_dc_c} · %{round(best_dc_p)}", "en": f"DC {best_dc_c} · {round(best_dc_p)}%", "pct": round(best_dc_p, 1)}

        # Secondary pick: cleanest high-confidence Over/Under market ALWAYS covering sc_tot = bi + bj
        if p_o25 >= 58.0 and sc_tot >= 3:
            p2_pick = {"kind": "ou", "code": "o25", "tr": f"2,5 Üst · %{round(p_o25)}", "en": f"O2.5 · {round(p_o25)}%", "pct": round(p_o25, 1)}
        elif p_u25 >= 58.0 and sc_tot <= 2:
            p2_pick = {"kind": "ou", "code": "u25", "tr": f"2,5 Alt · %{round(p_u25)}", "en": f"U2.5 · {round(p_u25)}%", "pct": round(p_u25, 1)}
        elif p_o15 >= 74.0 and sc_tot >= 2:
            p2_pick = {"kind": "ou", "code": "o15", "tr": f"1,5 Üst · %{round(p_o15)}", "en": f"O1.5 · {round(p_o15)}%", "pct": round(p_o15, 1)}
        elif p_u35 >= 72.0 and sc_tot <= 3:
            p2_pick = {"kind": "ou", "code": "u35", "tr": f"3,5 Alt · %{round(p_u35)}", "en": f"U3.5 · {round(p_u35)}%", "pct": round(p_u35, 1)}
        elif sc_tot >= 3:
            if p_o25 >= 50.0:
                p2_pick = {"kind": "ou", "code": "o25", "tr": f"2,5 Üst · %{round(p_o25)}", "en": f"O2.5 · {round(p_o25)}%", "pct": round(p_o25, 1)}
            else:
                p2_pick = {"kind": "ou", "code": "o15", "tr": f"1,5 Üst · %{round(p_o15)}", "en": f"O1.5 · {round(p_o15)}%", "pct": round(p_o15, 1)}
        elif sc_tot == 2:
            if p_u25 >= 52.0:
                p2_pick = {"kind": "ou", "code": "u25", "tr": f"2,5 Alt · %{round(p_u25)}", "en": f"U2.5 · {round(p_u25)}%", "pct": round(p_u25, 1)}
            elif p_o15 >= p_u35:
                p2_pick = {"kind": "ou", "code": "o15", "tr": f"1,5 Üst · %{round(p_o15)}", "en": f"O1.5 · {round(p_o15)}%", "pct": round(p_o15, 1)}
            else:
                p2_pick = {"kind": "ou", "code": "u35", "tr": f"3,5 Alt · %{round(p_u35)}", "en": f"U3.5 · {round(p_u35)}%", "pct": round(p_u35, 1)}
        else:
            if p_u25 >= 54.0:
                p2_pick = {"kind": "ou", "code": "u25", "tr": f"2,5 Alt · %{round(p_u25)}", "en": f"U2.5 · {round(p_u25)}%", "pct": round(p_u25, 1)}
            else:
                p2_pick = {"kind": "ou", "code": "u35", "tr": f"3,5 Alt · %{round(p_u35)}", "en": f"U3.5 · {round(p_u35)}%", "pct": round(p_u35, 1)}

        h_marg = mat.sum(axis=1)
        a_marg = mat.sum(axis=0)
        h_probs = [round(float(h_marg[0]) * 100, 1), round(float(h_marg[1]) * 100, 1), round(float(h_marg[2]) * 100, 1), round(float(h_marg[3:].sum()) * 100, 1)]
        a_probs = [round(float(a_marg[0]) * 100, 1), round(float(a_marg[1]) * 100, 1), round(float(a_marg[2]) * 100, 1), round(float(a_marg[3:].sum()) * 100, 1)]
        h_ord = sorted(range(4), key=lambda k: -h_probs[k])
        a_ord = sorted(range(4), key=lambda k: -a_probs[k])
        score_stretch = {
            "h_main": h_ord[0], "h_main_pct": h_probs[h_ord[0]],
            "h_pull": h_ord[1], "h_pull_pct": h_probs[h_ord[1]],
            "h_ratio": round(min(1.0, h_probs[h_ord[1]] / max(h_probs[h_ord[0]], 0.1)), 2),
            "a_main": a_ord[0], "a_main_pct": a_probs[a_ord[0]],
            "a_pull": a_ord[1], "a_pull_pct": a_probs[a_ord[1]],
            "a_ratio": round(min(1.0, a_probs[a_ord[1]] / max(a_probs[a_ord[0]], 0.1)), 2),
            "h_probs": h_probs, "a_probs": a_probs,
            "btts_pct": round(p_btts, 1), "over25_pct": round(p_o25, 1),
        }
        return {
            "predicted_score": pred_score,
            "predicted_score_prob": pred_score_prob,
            "p00_ctx_pct": round(p00_ctx * 100.0, 1),
            "Over25": round(p_o25, 1),
            "over35_pct": round(p_o35, 1),
            "btts_pct": round(p_btts, 1),
            "blowout2_pct": round(p_blowout2, 1),
            "primary_pick": p1_pick,
            "secondary_pick": p2_pick,
            "rec_chips": [p1_pick, p2_pick],
            "score_stretch": score_stretch,
            "matrix_6x6": [[round(float(m6[i, j]) * 100.0, 1) for j in range(6)] for i in range(6)],
            "top_scores_list": [{"score": f"{s[1]}-{s[2]}", "prob_pct": round(s[0] * 100.0, 1)} for s in scores[:8]],
            "top_scores_str": " · ".join(f"{s[1]}-{s[2]} (%{s[0]*100:.0f})" for s in scores[:3]),
        }

    @staticmethod
    def _sync_detail_outputs(m: dict, det: dict, dc_out: dict, new_h_xg: float, new_a_xg: float) -> None:
        """Keep match_details (match card, finishing_summary, sim_5min matrix/intervals) 100% synced with U4b outputs."""
        det["predicted_score"] = dc_out["predicted_score"]
        det["predicted_score_prob"] = dc_out["predicted_score_prob"]
        det["primary_pick"] = dc_out["primary_pick"]
        det["secondary_pick"] = dc_out["secondary_pick"]
        det["rec_chips"] = dc_out["rec_chips"]
        det["score_stretch"] = dc_out["score_stretch"]
        if "shield_score" in m:
            det["shield_score"] = m["shield_score"]
            det["shield_tier"] = m.get("shield_tier", 0)
            det["shield_tags"] = m.get("shield_tags", [])

        det_m = det.get("match")
        if isinstance(det_m, dict):
            for k in (
                "P1", "PX", "P2", "Mkt1", "MktX", "Mkt2", "Hyb1", "HybX", "Hyb2",
                "H_xG", "A_xG", "Over25", "btts_pct", "p00_ctx_pct",
                "predicted_score", "predicted_score_prob", "primary_pick", "secondary_pick", "rec_chips",
                "dp_total", "dp_fav", "pq_fav", "upset_risk", "top_scores_str",
                "confirmed_xi_synced", "home_out", "away_out", "injury_notes",
                "prematch_locked", "prematch_locked_at",
                "gnet_p", "match_chaos", "home_releg_zone", "fin_luck_h", "fin_luck_a",
                "def_h", "def_a", "g40_h", "g40_a", "g160_h", "g160_a", "c2_h", "c2_a", "fts_h", "fts_a",
                "shield_score", "shield_tier", "shield_tags",
            ):
                if k in m:
                    det_m[k] = m[k]

        fs = det.get("finishing_summary")
        if isinstance(fs, dict):
            h_r = round(float(new_h_xg), 2)
            a_r = round(float(new_a_xg), 2)
            fs["home_xg"] = h_r
            fs["away_xg"] = a_r
            fs["home_fin_xg"] = h_r
            fs["away_fin_xg"] = a_r

        s5 = det.get("sim_5min")
        if isinstance(s5, dict):
            if dc_out.get("top_scores_list"):
                s5["top_scores"] = dc_out["top_scores_list"]
            if dc_out.get("matrix_6x6"):
                s5["matrix_6x6"] = dc_out["matrix_6x6"]
            mcs = s5.get("mc_summary")
            if isinstance(mcs, dict):
                mcs["p1"] = round(float(m.get("Hyb1") or mcs.get("p1") or 33.3), 1)
                mcs["px"] = round(float(m.get("HybX") or mcs.get("px") or 33.3), 1)
                mcs["p2"] = round(float(m.get("Hyb2") or mcs.get("p2") or 33.4), 1)
                mcs["btts_pct"] = dc_out["btts_pct"]
                mcs["over25_pct"] = dc_out["Over25"]
                mcs["p00_pct"] = dc_out["p00_ctx_pct"]
                if "over35_pct" in dc_out:
                    mcs["over35_pct"] = dc_out["over35_pct"]
                if "blowout2_pct" in dc_out:
                    mcs["blowout2_pct"] = dc_out["blowout2_pct"]
            ivs = s5.get("intervals")
            if isinstance(ivs, list) and ivs:
                sum_eh = sum(float(iv.get("exp_h") or 0.0) for iv in ivs)
                sum_ea = sum(float(iv.get("exp_a") or 0.0) for iv in ivs)
                if sum_eh > 0.05 and sum_ea > 0.05:
                    sc_h = float(new_h_xg) / sum_eh
                    sc_a = float(new_a_xg) / sum_ea
                    cum_h = 0.0
                    cum_a = 0.0
                    for iv in ivs:
                        eh = max(0.001, float(iv.get("exp_h") or 0.0) * sc_h)
                        ea = max(0.001, float(iv.get("exp_a") or 0.0) * sc_a)
                        cum_h += eh
                        cum_a += ea
                        iv["exp_h"] = round(eh, 3)
                        iv["exp_a"] = round(ea, 3)
                        iv["home_goal_pct"] = round((1.0 - math.exp(-eh)) * 100.0, 1)
                        iv["away_goal_pct"] = round((1.0 - math.exp(-ea)) * 100.0, 1)
                        iv["any_goal_pct"] = round((1.0 - math.exp(-(eh + ea))) * 100.0, 1)
                        iv["cum_xg_h"] = round(cum_h, 2)
                        iv["cum_xg_a"] = round(cum_a, 2)

    def _resolve_supabase_service_key(self) -> str:
        """Server-only Supabase service_role key used strictly for tamper-proof backend writes (NEVER sent to clients)."""
        return os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "").strip()

    def _build_prematch_lock_snapshot(self, m: dict, det: dict | None, locked: bool, locked_at: str) -> dict:
        s5 = det.get("sim_5min") if isinstance(det, dict) else None
        mcs = s5.get("mc_summary") if isinstance(s5, dict) else None
        snap = {
            "match_id": str(m.get("id") or ""),
            "kickoff_utc": str(m.get("kickoff_utc") or ""),
            "locked": bool(locked),
            "locked_at": locked_at,
            "P1": m.get("P1"), "PX": m.get("PX"), "P2": m.get("P2"),
            "Mkt1": m.get("Mkt1"), "MktX": m.get("MktX"), "Mkt2": m.get("Mkt2"),
            "Hyb1": m.get("Hyb1"), "HybX": m.get("HybX"), "Hyb2": m.get("Hyb2"),
            "H_xG": m.get("H_xG"), "A_xG": m.get("A_xG"),
            "Over25": m.get("Over25"), "btts_pct": m.get("btts_pct"), "p00_ctx_pct": m.get("p00_ctx_pct"),
            "predicted_score": m.get("predicted_score"),
            "predicted_score_prob": det.get("predicted_score_prob") if isinstance(det, dict) else None,
            "primary_pick": m.get("primary_pick"),
            "secondary_pick": m.get("secondary_pick"),
            "rec_chips": m.get("rec_chips"),
            "score_stretch": det.get("score_stretch") if isinstance(det, dict) else None,
            "top_scores_str": m.get("top_scores_str"),
            "dp_total": m.get("dp_total"), "dp_fav": m.get("dp_fav"),
            "pq_fav": m.get("pq_fav"), "upset_risk": bool(m.get("upset_risk")),
            "confirmed_xi_synced": bool(m.get("confirmed_xi_synced")),
            "home_out": list(m.get("home_out") or []),
            "away_out": list(m.get("away_out") or []),
            "injury_notes": m.get("injury_notes"),
            "gnet_p": m.get("gnet_p"),
            "match_chaos": m.get("match_chaos"),
            "home_releg_zone": bool(m.get("home_releg_zone")),
            "fin_luck_h": m.get("fin_luck_h"),
            "fin_luck_a": m.get("fin_luck_a"),
            "def_h": m.get("def_h"), "def_a": m.get("def_a"),
            "g40_h": m.get("g40_h"), "g40_a": m.get("g40_a"),
            "g160_h": m.get("g160_h"), "g160_a": m.get("g160_a"),
            "c2_h": m.get("c2_h"), "c2_a": m.get("c2_a"),
            "fts_h": m.get("fts_h"), "fts_a": m.get("fts_a"),
            "shield_score": m.get("shield_score"),
            "shield_tier": m.get("shield_tier"),
            "shield_tags": m.get("shield_tags"),
        }
        if isinstance(s5, dict):
            if s5.get("top_scores"):
                snap["top_scores_list"] = s5["top_scores"]
            if s5.get("matrix_6x6"):
                snap["matrix_6x6"] = s5["matrix_6x6"]
        if isinstance(mcs, dict):
            if "over35_pct" in mcs:
                snap["over35_pct"] = mcs["over35_pct"]
            if "blowout2_pct" in mcs:
                snap["blowout2_pct"] = mcs["blowout2_pct"]
        return snap

    def _apply_prematch_lock_snapshot(self, m: dict, det: dict | None, snap: dict, st_by_no: dict) -> None:
        if not isinstance(snap, dict):
            return
        for k in (
            "P1", "PX", "P2", "Mkt1", "MktX", "Mkt2", "Hyb1", "HybX", "Hyb2",
            "H_xG", "A_xG", "Over25", "btts_pct", "p00_ctx_pct",
            "predicted_score", "primary_pick", "secondary_pick", "rec_chips",
            "top_scores_str", "dp_total", "dp_fav", "pq_fav", "upset_risk",
            "confirmed_xi_synced", "home_out", "away_out", "injury_notes",
            "gnet_p", "match_chaos", "home_releg_zone", "fin_luck_h", "fin_luck_a",
            "def_h", "def_a", "g40_h", "g40_a", "g160_h", "g160_a", "c2_h", "c2_a", "fts_h", "fts_a",
            "shield_score", "shield_tier", "shield_tags",
        ):
            if k in snap and snap[k] is not None:
                m[k] = snap[k]
        if snap.get("locked"):
            m["prematch_locked"] = True
            m["prematch_locked_at"] = str(snap.get("locked_at") or "")
        if isinstance(m.get("z00_ctx"), dict) and snap.get("p00_ctx_pct") is not None:
            m["z00_ctx"]["p00_ctx_pct"] = snap["p00_ctx_pct"]
        if m.get("is_sportoto") and m.get("sportoto_no"):
            sm = st_by_no.get(int(m["sportoto_no"]))
            if sm:
                for k in ("P1", "PX", "P2", "Mkt1", "MktX", "Mkt2", "Hyb1", "HybX", "Hyb2", "H_xG", "A_xG", "Over25", "dp_total", "dp_fav", "pq_fav", "upset_risk", "p00_ctx_pct", "predicted_score"):
                    if k in m:
                        sm[k] = m[k]
        if isinstance(det, dict) and snap.get("predicted_score") and snap.get("primary_pick") and snap.get("secondary_pick"):
            dc_like = {
                "predicted_score": snap["predicted_score"],
                "predicted_score_prob": snap.get("predicted_score_prob") or det.get("predicted_score_prob") or 10.0,
                "p00_ctx_pct": snap.get("p00_ctx_pct") if snap.get("p00_ctx_pct") is not None else float(m.get("p00_ctx_pct") or 6.0),
                "Over25": snap.get("Over25") if snap.get("Over25") is not None else float(m.get("Over25") or 52.0),
                "btts_pct": snap.get("btts_pct") if snap.get("btts_pct") is not None else float(m.get("btts_pct") or 50.0),
                "primary_pick": snap["primary_pick"],
                "secondary_pick": snap["secondary_pick"],
                "rec_chips": snap.get("rec_chips") or [snap["primary_pick"], snap["secondary_pick"]],
                "score_stretch": snap.get("score_stretch") or det.get("score_stretch") or {},
                "top_scores_list": snap.get("top_scores_list"),
                "matrix_6x6": snap.get("matrix_6x6"),
            }
            if snap.get("over35_pct") is not None:
                dc_like["over35_pct"] = snap["over35_pct"]
            if snap.get("blowout2_pct") is not None:
                dc_like["blowout2_pct"] = snap["blowout2_pct"]
            self._sync_detail_outputs(
                m, det, dc_like,
                float(m.get("H_xG") or 1.25), float(m.get("A_xG") or 1.15),
            )

    def _save_prematch_locks_local(self) -> None:
        try:
            # Keep last 300 locks so file stays tiny
            items = list(self._prematch_locks.items())[-300:]
            raw = json.dumps(dict(items), ensure_ascii=False, separators=(",", ":"))
            self._prematch_locks_path.write_text(raw, encoding="utf-8")
        except Exception:
            pass

    def _persist_prematch_locks_batch(self, snaps: list[dict]) -> None:
        """Persist closing snapshots to local JSON + Supabase prematch_locks (if SUPABASE_SERVICE_ROLE_KEY is set)."""
        if not snaps:
            return
        to_push: list[dict] = []
        with self._odds_lock:
            for snap in snaps:
                mid = str(snap.get("match_id") or "")
                if not mid:
                    continue
                prev = self._prematch_locks.get(mid)
                if isinstance(prev, dict) and prev.get("locked"):
                    continue  # Permanently immutable once sealed!
                self._prematch_locks[mid] = snap
                to_push.append(snap)
            if to_push:
                self._save_prematch_locks_local()
        if not to_push:
            return
        sb_url, _ = self._resolve_supabase_env()
        svc_key = self._resolve_supabase_service_key()
        if not (sb_url and svc_key):
            return
        rows = [
            {
                "match_id": s["match_id"],
                "kickoff_utc": s.get("kickoff_utc") or "",
                "locked": bool(s.get("locked")),
                "locked_at": s.get("locked_at") or "",
                "snapshot": s,
            }
            for s in to_push
        ]
        try:
            req = urllib.request.Request(
                f"{sb_url}/rest/v1/prematch_locks?on_conflict=match_id",
                data=json.dumps(rows, ensure_ascii=False).encode("utf-8"),
                headers={
                    "apikey": svc_key,
                    "Authorization": f"Bearer {svc_key}",
                    "Content-Type": "application/json",
                    "Prefer": "resolution=merge-duplicates,return=minimal",
                    "User-Agent": "ICTUSFootball/1.0",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=6) as resp:
                if int(resp.status) in (200, 201, 204):
                    self._prematch_locks_cloud_ok = True
        except Exception:
            pass

    def _load_and_hydrate_prematch_locks(self) -> None:
        """On boot, restore locked/closing pre-match snapshots from local cache + Supabase so restarts NEVER rollback."""
        loaded: dict[str, dict] = {}
        try:
            if self._prematch_locks_path.exists():
                data = json.loads(self._prematch_locks_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    loaded.update({str(k): v for k, v in data.items() if isinstance(v, dict)})
        except Exception:
            pass
        sb_url, sb_anon = self._resolve_supabase_env()
        sb_read_key = self._resolve_supabase_service_key() or sb_anon
        if sb_url and sb_read_key:
            try:
                req = urllib.request.Request(
                    f"{sb_url}/rest/v1/prematch_locks?select=match_id,locked,locked_at,snapshot&order=updated_at.desc&limit=300",
                    headers={
                        "apikey": sb_read_key,
                        "Authorization": f"Bearer {sb_read_key}",
                        "Accept": "application/json",
                        "User-Agent": "ICTUSFootball/1.0",
                    },
                    method="GET",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    if int(resp.status) == 200:
                        rows = json.loads(resp.read().decode("utf-8"))
                        if isinstance(rows, list):
                            self._prematch_locks_cloud_ok = True
                            for row in rows:
                                mid = str((row or {}).get("match_id") or "")
                                snap = (row or {}).get("snapshot")
                                if mid and isinstance(snap, dict):
                                    snap["locked"] = bool(row.get("locked") or snap.get("locked"))
                                    if row.get("locked_at"):
                                        snap["locked_at"] = str(row["locked_at"])
                                    loaded[mid] = snap
            except Exception:
                pass
        self._prematch_locks = loaded
        now_trt = datetime.now(TRT_TZ)
        st_by_no = {int(x["no"]): x for x in self.bundle["overview"]["sportoto"].get("matches", [])}
        for m in self.bundle.get("matches", []):
            mid = str(m.get("id") or "")
            det = self.bundle["match_details"].get(mid)
            dt_m = self._to_trt_dt(str(m.get("kickoff_utc") or ""))
            mins_to_ko = ((dt_m - now_trt).total_seconds() / 60.0) if dt_m is not None else 9999.0
            snap = loaded.get(mid)
            if isinstance(snap, dict):
                if mins_to_ko <= self._prematch_lock_min:
                    snap["locked"] = True
                self._apply_prematch_lock_snapshot(m, det, snap, st_by_no)
                m["_hydrated_from_lock"] = True
            elif mins_to_ko <= self._prematch_lock_min:
                m["prematch_locked"] = True
                if isinstance(det, dict) and isinstance(det.get("match"), dict):
                    det["match"]["prematch_locked"] = True

    def _seal_due_prematch_locks(self) -> int:
        """Immediately seal any match that has crossed T-2m into immutable closing lock (called from live poll too)."""
        now_trt = datetime.now(TRT_TZ)
        locked_at = now_trt.strftime("%d.%m.%Y %H:%M")
        sealed: list[dict] = []
        with self._odds_lock:
            for m in self.bundle.get("matches", []):
                if m.get("prematch_locked"):
                    continue
                dt_m = self._to_trt_dt(str(m.get("kickoff_utc") or ""))
                if dt_m is None:
                    continue
                mins_to_ko = (dt_m - now_trt).total_seconds() / 60.0
                if mins_to_ko <= self._prematch_lock_min:
                    m["prematch_locked"] = True
                    m["prematch_locked_at"] = locked_at
                    det = self.bundle["match_details"].get(m["id"])
                    if isinstance(det, dict) and isinstance(det.get("match"), dict):
                        det["match"]["prematch_locked"] = True
                        det["match"]["prematch_locked_at"] = locked_at
                    # Only write a fresh lock if kickoff is recent (<= 4h ago) so ancient finished bundle matches don't spam DB
                    if mins_to_ko >= -240.0 and not (self._prematch_locks.get(m["id"]) or {}).get("locked"):
                        sealed.append(self._build_prematch_lock_snapshot(m, det, True, locked_at))
        if sealed:
            self._persist_prematch_locks_batch(sealed)
        return len(sealed)

    def _apply_u4b_to_upcoming_on_boot(self):
        """Upgrade all unlocked future (>T-2m) matches on boot with U4b Champion Engine (never alters locked/started matches)."""
        now_trt = datetime.now(TRT_TZ)
        st_by_no = {int(x["no"]): x for x in self.bundle["overview"]["sportoto"].get("matches", [])}
        for m in self.bundle.get("matches", []):
            det = self.bundle["match_details"].get(m["id"])
            dt_m = self._to_trt_dt(str(m.get("kickoff_utc") or ""))
            is_locked_or_started = bool(
                m.get("prematch_locked")
                or m.get("_hydrated_from_lock")
                or (dt_m is not None and (dt_m - now_trt).total_seconds() <= self._prematch_lock_min * 60.0)
            )
            if is_locked_or_started:
                if dt_m is not None and (dt_m - now_trt).total_seconds() <= self._prematch_lock_min * 60.0:
                    m["prematch_locked"] = True
                # Attach deterministic U4b-Shield badge strictly from already-frozen pre-match values if absent
                if m.get("shield_score") is None:
                    sh_f = compute_u4b_shield(m, det)
                    m["shield_score"] = sh_f["shield_score"]
                    m["shield_tier"] = sh_f["shield_tier"]
                    m["shield_tags"] = sh_f["shield_tags"]
                    if isinstance(det, dict):
                        det["shield_score"] = sh_f["shield_score"]
                        det["shield_tier"] = sh_f["shield_tier"]
                        det["shield_tags"] = sh_f["shield_tags"]
                        if isinstance(det.get("match"), dict):
                            det["match"]["shield_score"] = sh_f["shield_score"]
                            det["match"]["shield_tier"] = sh_f["shield_tier"]
                            det["match"]["shield_tags"] = sh_f["shield_tags"]
                continue  # Keep locked / already-started / finished predictions completely frozen!
            lh, la = self._solve_consistent_lambdas(
                float(m.get("Hyb1") or 33.3), float(m.get("Hyb2") or 33.4),
                float(m.get("Over25") or 52.0), float(m.get("H_xG") or 1.25), float(m.get("A_xG") or 1.15),
            )
            dc_out = self._dc_recalc_match_outputs(
                lh, la, float(m.get("Hyb1") or 33.3), float(m.get("HybX") or 33.3), float(m.get("Hyb2") or 33.4),
                target_o25_pct=float(m.get("Over25") or 52.0), d_tot=0.0, z00_ctx=m.get("z00_ctx"),
            )
            m["H_xG"], m["A_xG"] = lh, la
            m["Over25"] = dc_out["Over25"]
            m["btts_pct"] = dc_out["btts_pct"]
            m["p00_ctx_pct"] = dc_out["p00_ctx_pct"]
            m["predicted_score"] = dc_out["predicted_score"]
            m["predicted_score_prob"] = dc_out["predicted_score_prob"]
            m["primary_pick"] = dc_out["primary_pick"]
            m["secondary_pick"] = dc_out["secondary_pick"]
            m["rec_chips"] = dc_out["rec_chips"]
            m["top_scores_str"] = dc_out["top_scores_str"]
            sh_u = compute_u4b_shield(m, det)
            m["shield_score"] = sh_u["shield_score"]
            m["shield_tier"] = sh_u["shield_tier"]
            m["shield_tags"] = sh_u["shield_tags"]
            if m.get("is_sportoto") and m.get("sportoto_no"):
                sm = st_by_no.get(int(m["sportoto_no"]))
                if sm:
                    sm["H_xG"], sm["A_xG"], sm["Over25"] = lh, la, dc_out["Over25"]
                    sm["p00_ctx_pct"] = dc_out["p00_ctx_pct"]
                    sm["predicted_score"] = dc_out["predicted_score"]
            if det:
                self._sync_detail_outputs(m, det, dc_out, lh, la)

    def trigger_auto_odds_refresh(self, force: bool = False) -> dict:
        """Adaptive Europe-to-Turkey rate-limited (3h night / 1h work / 15m match) zero-cost U4b drift refresh."""
        interval_sec, mode_key, mode_lbl = self._get_adaptive_odds_schedule()
        interval_min = max(1, int(interval_sec // 60))
        cooldown = max(300.0, float(interval_sec) - 45.0)
        now = time.time()
        elapsed = now - self._auto_odds_last_ts
        if not force and self._auto_odds_last_ts > 0 and elapsed < cooldown:
            return {
                "ok": True, "auto_odds_active": True,
                "schedule_mode": mode_key, "schedule_label": mode_lbl, "interval_min": interval_min,
                "refreshed": False, "reason": "cooldown",
                "next_allowed_in_sec": int(cooldown - elapsed),
                "updated_trt": self._auto_odds_last_trt,
            }
        if self._auto_odds_running:
            return {
                "ok": True, "auto_odds_active": True,
                "schedule_mode": mode_key, "schedule_label": mode_lbl, "interval_min": interval_min,
                "refreshed": False, "reason": "in_progress",
            }
        self._auto_odds_running = True
        try:
            cnt = self._refresh_prematch_drift_unlimited()
            return {
                "ok": True, "auto_odds_active": True,
                "schedule_mode": mode_key, "schedule_label": mode_lbl, "interval_min": interval_min,
                "source": "unlimited_open_vs_current_drift",
                "refreshed": cnt > 0, "updated_matches": cnt,
                "updated_trt": self._auto_odds_last_trt,
                "status": self._auto_odds_last_status,
            }
        finally:
            self._auto_odds_running = False

    def _fetch_espn_prematch_odds(self) -> list[dict]:
        """Fetch open & current 1X2 + O/U odds across all 4 leagues via zero-quota ESPN scoreboard."""
        # Collect default scoreboard + distinct upcoming fixture dates per league (avoids cross-year range 400s)
        today_ymd = datetime.now(timezone.utc).strftime("%Y%m%d")
        req_specs: list[tuple[str, str]] = []
        seen_specs: set[tuple[str, str]] = set()
        for lg in LIVE_LEAGUES:
            req_specs.append((lg, ""))
            seen_specs.add((lg, ""))
        for m in self.bundle.get("matches", []):
            lg = str(m.get("league") or "")
            if lg not in LIVE_LEAGUES:
                continue
            ko = str(m.get("kickoff_utc") or "").strip()[:10].replace("-", "")
            if len(ko) == 8 and ko.isdigit() and ko >= today_ymd:
                key = (lg, f"?dates={ko}")
                if key not in seen_specs:
                    seen_specs.add(key)
                    req_specs.append(key)

        out: list[dict] = []
        seen_ev_ids: set[str] = set()
        now_trt_fetch = datetime.now(TRT_TZ)

        def _one(spec: tuple[str, str]) -> list[dict]:
            lg, qs = spec
            url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{lg}/scoreboard{qs}"
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "ICTUSFootball/6.7"})
                with urllib.request.urlopen(req, timeout=8) as r:
                    data = json.loads(r.read().decode("utf-8"))
            except Exception:
                return []
            rows: list[dict] = []
            for ev in data.get("events", []):
                ev_id = str(ev.get("id") or "")
                comps = ev.get("competitions") or []
                if not comps:
                    continue
                comp = comps[0]
                state = str((comp.get("status") or {}).get("type", {}).get("state") or "pre")
                if state != "pre":
                    continue  # Freeze pre-match predictions once kickoff begins!
                ev_dt = self._to_trt_dt(str(ev.get("date") or ""))
                if ev_dt is not None and (ev_dt - now_trt_fetch).total_seconds() <= self._prematch_lock_min * 60.0:
                    continue  # Unconditional T-2m server-clock freeze regardless of ESPN state lag!
                odds_list = comp.get("odds") or []
                if not odds_list:
                    continue
                teams = comp.get("competitors") or []
                h_tm = next((t for t in teams if t.get("homeAway") == "home"), None)
                a_tm = next((t for t in teams if t.get("homeAway") == "away"), None)
                if not (h_tm and a_tm):
                    continue
                h_name = str((h_tm.get("team") or {}).get("displayName") or "")
                a_name = str((a_tm.get("team") or {}).get("displayName") or "")
                od = odds_list[0]
                if not isinstance(od, dict):
                    continue
                ml = od.get("moneyline") or {}
                c_h = self._american_to_prob(((ml.get("home") or {}).get("close") or {}).get("odds"))
                c_d = self._american_to_prob(((ml.get("draw") or {}).get("close") or {}).get("odds"))
                c_a = self._american_to_prob(((ml.get("away") or {}).get("close") or {}).get("odds"))
                if not (c_h and c_d and c_a):
                    c_h = self._american_to_prob((od.get("homeTeamOdds") or {}).get("moneyLine"))
                    c_d = self._american_to_prob((od.get("drawOdds") or {}).get("moneyLine"))
                    c_a = self._american_to_prob((od.get("awayTeamOdds") or {}).get("moneyLine"))
                if not (c_h and c_d and c_a):
                    continue
                sc = c_h + c_d + c_a
                p_curr = [c_h / sc, c_d / sc, c_a / sc]

                o_h = self._american_to_prob(((ml.get("home") or {}).get("open") or {}).get("odds"))
                o_d = self._american_to_prob(((ml.get("draw") or {}).get("open") or {}).get("odds"))
                o_a = self._american_to_prob(((ml.get("away") or {}).get("open") or {}).get("odds"))
                if o_h and o_d and o_a:
                    so = o_h + o_d + o_a
                    p_open = [o_h / so, o_d / so, o_a / so]
                else:
                    p_open = list(p_curr)

                # Optional Over/Under live prob & drift (supports 1.5 / 2.5 / 3.5 ESPN lines via Poisson conversion!)
                d_o25 = 0.0
                po_curr_val = None
                tot_obj = od.get("total") or {}
                ov_o = self._american_to_prob(((tot_obj.get("over") or {}).get("open") or {}).get("odds"))
                un_o = self._american_to_prob(((tot_obj.get("under") or {}).get("open") or {}).get("odds"))
                ov_c = self._american_to_prob(((tot_obj.get("over") or {}).get("close") or {}).get("odds"))
                un_c = self._american_to_prob(((tot_obj.get("under") or {}).get("close") or {}).get("odds"))
                line_s = str(((tot_obj.get("over") or {}).get("close") or {}).get("line") or od.get("overUnder") or "")
                line_v = 2.5 if "2.5" in line_s else (3.5 if "3.5" in line_s else (1.5 if "1.5" in line_s else None))
                if ov_c and un_c and line_v is not None:
                    po_curr_val = _ou_line_to_o25(ov_c / (ov_c + un_c), line_v)
                    if ov_o and un_o:
                        po_open = _ou_line_to_o25(ov_o / (ov_o + un_o), line_v)
                        d_o25 = po_curr_val - po_open

                rows.append({
                    "ev_id": ev_id, "league": lg, "home": h_name, "away": a_name,
                    "p_open": p_open, "p_curr": p_curr, "d_o25": d_o25, "po_curr": po_curr_val,
                })
            return rows

        with ThreadPoolExecutor(max_workers=9) as pool:
            for chunk in pool.map(_one, req_specs):
                for item in chunk:
                    eid = item.get("ev_id") or f"{item['home']}_{item['away']}"
                    if eid not in seen_ev_ids:
                        seen_ev_ids.add(eid)
                        out.append(item)
        return out

    def _refresh_prematch_drift_unlimited(self) -> int:
        """Confirmed-XI First + Model-First (v6 tactical/Elo/PageRank) + Market-Drift (open -> current steam) engine."""
        # 1) Sync official confirmed XIs & formations FIRST so U4b immediately recalculates with official lineups!
        xi_synced_items = self._refresh_confirmed_lineups_all_leagues()
        xi_synced_ids = {item["match_id"] for item in xi_synced_items}

        raw_evs = self._fetch_espn_prematch_odds()
        if not raw_evs and not xi_synced_ids:
            self._seal_due_prematch_locks()
            self._auto_odds_last_ts = time.time()
            self._auto_odds_last_status = "no_prematch_events"
            return 0
        updated_cnt = 0
        movers: list[tuple[float, dict]] = []
        now_trt_dt = datetime.now(TRT_TZ)
        locked_at_str = now_trt_dt.strftime("%d.%m.%Y %H:%M")
        pending_lock_snaps: list[dict] = []
        with self._odds_lock:
            st_by_no = {int(x["no"]): x for x in self.bundle["overview"]["sportoto"].get("matches", [])}
            for m in self.bundle["matches"]:
                if m.get("prematch_locked"):
                    continue
                dt_m = self._to_trt_dt(str(m.get("kickoff_utc") or ""))
                mins_to_ko = ((dt_m - now_trt_dt).total_seconds() / 60.0) if dt_m is not None else 9999.0
                if mins_to_ko <= self._prematch_lock_min:
                    # Unconditional T-2m hard freeze (even if ESPN state lags after kickoff!)
                    m["prematch_locked"] = True
                    m["prematch_locked_at"] = locked_at_str
                    det_lk = self.bundle["match_details"].get(m["id"])
                    if isinstance(det_lk, dict) and isinstance(det_lk.get("match"), dict):
                        det_lk["match"]["prematch_locked"] = True
                        det_lk["match"]["prematch_locked_at"] = locked_at_str
                    if mins_to_ko >= -240.0 and not (self._prematch_locks.get(m["id"]) or {}).get("locked"):
                        pending_lock_snaps.append(self._build_prematch_lock_snapshot(m, det_lk, True, locked_at_str))
                    continue

                ev = next(
                    (e for e in raw_evs
                     if _team_match_score(m["home"], e["home"]) >= 78
                     and _team_match_score(m["away"], e["away"]) >= 78),
                    None,
                )
                is_xi_fresh = m["id"] in xi_synced_ids
                if not ev and not is_xi_fresh:
                    continue

                base = self._orig_v6_baselines.get(m["id"])
                if not base:
                    continue
                pv = np.clip(np.array(base["P"], dtype=float) / 100.0, 1e-4, 1.0)
                pv /= pv.sum()

                # Phase 31 Confirmed-XI Adjustment (replaces harmful legacy flat 0.08*n_out & 1-0.03*n_out rules
                # which degraded 1X2 LL +0.0027..+0.0057 and O/U 2.5 LL +0.0049 p=0.0000 in Blind OOS!).
                # Applies event-weighted xi_xga_delta strictly to pure prior pv & xG (never over-shifts closing odds).
                orig_hx, orig_ax = float(base["xg"][0]), float(base["xg"][1])
                if m.get("confirmed_xi_synced"):
                    ev_p = self.bundle.get("p_ev") or {}
                    ev_t = self.bundle.get("t_ev") or {}
                    det_m = self.bundle.get("match_details", {}).get(m["id"]) or {}
                    h_ids = [str(p.get("id") or "") for p in ((det_m.get("home_tactics") or {}).get("xi") or []) if p.get("id")]
                    a_ids = [str(p.get("id") or "") for p in ((det_m.get("away_tactics") or {}).get("xi") or []) if p.get("id")]
                    th_ev = ev_t.get(str(m.get("home_id") or ""))
                    ta_ev = ev_t.get(str(m.get("away_id") or ""))
                    xi_adj = compute_confirmed_xi_adjustment(
                        h_ids, a_ids, th_ev, ta_ev, ev_p,
                        odds_mode=("closing" if ev else "pure"),
                    )
                    if xi_adj["logit_shift_1x2"] != 0.0:
                        pv_log = np.log(pv)
                        pv_log[0] += xi_adj["logit_shift_1x2"]
                        pv_log[2] -= xi_adj["logit_shift_1x2"]
                        pv_log -= pv_log.max()
                        pv = np.exp(pv_log)
                        pv /= pv.sum()
                    if not ev:
                        orig_hx *= xi_adj["goal_mult_h"]
                        orig_ax *= xi_adj["goal_mult_a"]
                    m["live_xi_delta_h"] = xi_adj["xi_xga_delta_h"]
                    m["live_xi_delta_a"] = xi_adj["xi_xga_delta_a"]
                    m["backup_gk_h"] = xi_adj["backup_gk_h"]
                    m["backup_gk_a"] = xi_adj["backup_gk_a"]
                    new_p1 = round(float(pv[0] * 100.0), 1)
                    new_px = round(float(pv[1] * 100.0), 1)
                    m["P1"], m["PX"], m["P2"] = new_p1, new_px, round(100.0 - new_p1 - new_px, 1)

                if ev:
                    p_curr = np.clip(np.array(ev["p_curr"], dtype=float), 1e-4, 1.0)
                    p_curr /= p_curr.sum()
                    p_open = np.clip(np.array(ev["p_open"], dtype=float), 1e-4, 1.0)
                    p_open /= p_open.sum()
                else:
                    p_curr = np.clip(
                        np.array([float(m.get("Mkt1") or 33.3), float(m.get("MktX") or 33.3), float(m.get("Mkt2") or 33.4)], dtype=float) / 100.0,
                        1e-4, 1.0,
                    )
                    p_curr /= p_curr.sum()
                    p_open = p_curr.copy()

                # Phase 28 U4b Calibrated Blend: Away-Fav Overshoot Dampening (p=0.009 OOS) + Adaptive w(drift) + Rest-Days Edge (4/4 leagues)
                z_ctx_m = m.get("z00_ctx") if isinstance(m.get("z00_ctx"), dict) else {}
                lp, w_mkt = apply_u4b_hybrid_blend(
                    pv, p_curr, p_open, now_trt_dt.month,
                    rest_h=z_ctx_m.get("rest_h"), rest_a=z_ctx_m.get("rest_a"),
                )

                old_mkt = [float(m.get("Mkt1") or 33.3), float(m.get("MktX") or 33.3), float(m.get("Mkt2") or 33.4)]
                new_m1 = round(float(p_curr[0] * 100.0), 1)
                new_mx = round(float(p_curr[1] * 100.0), 1)
                new_m2 = round(100.0 - new_m1 - new_mx, 1)
                new_mkt = [new_m1, new_mx, new_m2]

                new_h1 = round(float(lp[0] * 100.0), 1)
                new_hx = round(float(lp[1] * 100.0), 1)
                new_h2 = round(100.0 - new_h1 - new_hx, 1)
                fav_i = int(np.argmax([new_h1, new_hx, new_h2]))
                open_pct = [float(p_open[0] * 100.0), float(p_open[1] * 100.0), float(p_open[2] * 100.0)]
                dp_total = round(new_mkt[fav_i] - open_pct[fav_i], 1) if ev else float(m.get("dp_total") or 0.0)
                step_dp = round(new_mkt[fav_i] - old_mkt[fav_i], 1) if ev else float(m.get("dp_fav") or 0.0)

                # U4b Un-Shrunk Consistent xG + Live O2.5 blend (no overshoot!)
                orig_o25 = float(base.get("o25") or 52.0)
                if ev and ev.get("po_curr") is not None:
                    tgt_o25 = (1.0 - w_mkt) * orig_o25 + w_mkt * (float(ev["po_curr"]) * 100.0)
                else:
                    tgt_o25 = orig_o25 + float((ev or {}).get("d_o25") or 0.0) * 100.0
                tgt_o25 = max(22.0, min(84.0, tgt_o25))
                new_h_xg, new_a_xg = self._solve_consistent_lambdas(new_h1, new_h2, tgt_o25, orig_hx, orig_ax)

                dc_out = self._dc_recalc_match_outputs(
                    new_h_xg, new_a_xg, new_h1, new_hx, new_h2,
                    target_o25_pct=tgt_o25, d_tot=float((ev or {}).get("d_o25") or 0.0) * 2.5,
                    z00_ctx=m.get("z00_ctx"),
                )

                m["Mkt1"], m["MktX"], m["Mkt2"] = new_m1, new_mx, new_m2
                m["Hyb1"], m["HybX"], m["Hyb2"] = new_h1, new_hx, new_h2
                m["H_xG"], m["A_xG"] = new_h_xg, new_a_xg
                m["Over25"] = dc_out["Over25"]
                m["btts_pct"] = dc_out["btts_pct"]
                m["p00_ctx_pct"] = dc_out["p00_ctx_pct"]
                if isinstance(m.get("z00_ctx"), dict):
                    m["z00_ctx"]["p00_ctx_pct"] = dc_out["p00_ctx_pct"]
                m["predicted_score"] = dc_out["predicted_score"]
                m["predicted_score_prob"] = dc_out["predicted_score_prob"]
                m["primary_pick"] = dc_out["primary_pick"]
                m["secondary_pick"] = dc_out["secondary_pick"]
                m["rec_chips"] = dc_out["rec_chips"]
                m["top_scores_str"] = dc_out["top_scores_str"]
                m["dp_total"] = dp_total
                m["dp_fav"] = step_dp
                m["upset_risk"] = bool(dp_total <= -2.5)
                if m.get("toto_q") and len(m["toto_q"]) == 3:
                    hyb_now = [new_h1, new_hx, new_h2]
                    m["pq_fav"] = round(hyb_now[fav_i] / max(float(m["toto_q"][fav_i]), 2.0), 2)

                if m.get("is_sportoto") and m.get("sportoto_no"):
                    sm = st_by_no.get(int(m["sportoto_no"]))
                    if sm:
                        for k in ("P1", "PX", "P2", "Mkt1", "MktX", "Mkt2", "Hyb1", "HybX", "Hyb2", "H_xG", "A_xG", "Over25", "dp_total", "dp_fav", "pq_fav", "upset_risk", "p00_ctx_pct", "predicted_score"):
                            if k in m:
                                sm[k] = m[k]

                det = self.bundle["match_details"].get(m["id"])
                sh_now = compute_u4b_shield(m, det)
                m["shield_score"] = sh_now["shield_score"]
                m["shield_tier"] = sh_now["shield_tier"]
                m["shield_tags"] = sh_now["shield_tags"]
                if det:
                    self._sync_detail_outputs(m, det, dc_out, new_h_xg, new_a_xg)
                if mins_to_ko <= 90.0:
                    # Rolling pre-lock persistence in the final 90 min (XI + closing steam) so cold restarts never revert to morning bundle
                    pending_lock_snaps.append(self._build_prematch_lock_snapshot(m, det, False, locked_at_str))

                if is_xi_fresh:
                    movers.append((99.0, {
                        "type": "xi",
                        "match_id": m["id"],
                        "title": f"{m['home']} - {m['away']}",
                        "badge": f"Resmi 11 + U4b · AI {dc_out['predicted_score']}",
                        "desc": f"Resmi başlangıç kadroları ve dizilişler doğrulandı; U4b motoru yeni 11'lerle güncellendi ({dc_out['primary_pick']['tr']}, xG {new_h_xg:.2f}-{new_a_xg:.2f}).",
                    }))
                elif abs(dp_total) >= 1.2:
                    fav_team = m["home"] if fav_i == 0 else (m["away"] if fav_i == 2 else "Beraberlik")
                    movers.append((abs(dp_total), {
                        "type": "steam" if dp_total > 0 else "drift",
                        "match_id": m["id"],
                        "title": f"{m['home']} - {m['away']}",
                        "badge": f"Akış {'▲ +' if dp_total > 0 else '▼ '}{dp_total:.1f}p · AI {dc_out['predicted_score']}",
                        "desc": f"{fav_team} yönünde açılıştan bu yana {dp_total:+.1f}p olasılık hareketi gözlendi; U4b modeliyle yeni öngörü {dc_out['primary_pick']['tr']} ({dc_out['predicted_score']}).",
                    }))
                updated_cnt += 1

            self._auto_odds_last_ts = time.time()
            hhmm = now_trt_dt.strftime("%H:%M")
            day_lbl = now_trt_dt.strftime("%d.%m")
            full_trt = f"{now_trt_dt.strftime('%d.%m.%Y')} · {hhmm}"
            self._auto_odds_last_trt = full_trt
            self._auto_odds_last_status = f"ok_{updated_cnt}_matches_xi_{len(xi_synced_items)}"

            lc = self.bundle["overview"].get("live_changes")
            if isinstance(lc, dict):
                lc["updated_trt"] = full_trt
            if updated_cnt > 0 and isinstance(lc, dict):
                movers.sort(key=lambda x: -x[0])
                items_auto = [x[1] for x in movers[:6]]
                if not items_auto:
                    items_auto = [{
                        "type": "steam",
                        "match_id": "st_04",
                        "title": f"{updated_cnt} Maç Otomatik Piyasa Akışı Kontrolü ({hhmm})",
                        "badge": "Piyasa Sakin",
                        "desc": "15 dakikalık otomatik tarama tamamlandı; açılıştan ±1,2p üzerinde sert bir kırılım oluşmadığı için v6 model tahminleri korundu.",
                    }]
                rev_auto = {
                    "id": f"auto_{now_trt_dt.strftime('%Y%m%d_%H%M')}",
                    "tab_label": f"{day_lbl} {hhmm} (Oto)",
                    "updated_trt": full_trt,
                    "headline": f"15 dk Otomatik Kadro + Model Akışı ({hhmm})",
                    "items": items_auto,
                }
                revs = lc.get("revisions", [])
                if revs and str(revs[0].get("id", "")).startswith("auto_"):
                    revs[0] = rev_auto
                else:
                    revs.insert(0, rev_auto)
                lc["revisions"] = revs[:10]
                lc["headline"] = rev_auto["headline"]
                lc["items"] = rev_auto["items"]
        if pending_lock_snaps:
            self._persist_prematch_locks_batch(pending_lock_snaps)
        self._rebuild_http_caches(refreshing=False)
        return updated_cnt

    def _refresh_confirmed_lineups_all_leagues(self) -> list[dict]:
        """Auto-sync official confirmed Starting XIs & formations from ESPN across ALL 10 leagues (T-75m..T-2m, 0 TL)."""
        now_trt = datetime.now(TRT_TZ)
        targets: list[tuple[dict, str, str]] = []
        with self._odds_lock:
            for m in self.bundle.get("matches", []):
                if m.get("confirmed_xi_synced") or m.get("prematch_locked"):
                    continue
                lg = str(m.get("league") or "")
                if lg not in LIVE_LEAGUES:
                    continue
                m_eid = re.search(r"(\d{6,})$", str(m.get("id") or ""))
                if not m_eid:
                    continue
                dt_m = self._to_trt_dt(str(m.get("kickoff_utc") or ""))
                if dt_m is None:
                    continue
                mins_to_ko = (dt_m - now_trt).total_seconds() / 60.0
                if self._prematch_lock_min <= mins_to_ko <= 75.0:
                    targets.append((m, lg, m_eid.group(1)))
        if not targets:
            return []

        def _fetch_one(item):
            m, lg, eid = item
            try:
                url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{lg}/summary?event={eid}"
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (ICTUS-XI)", "Cache-Control": "no-cache"})
                with urllib.request.urlopen(req, timeout=8) as r:
                    return m, json.loads(r.read().decode("utf-8"))
            except Exception:
                return m, {}

        synced_items: list[dict] = []
        hhmm = now_trt.strftime("%H:%M")
        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(_fetch_one, targets[:16]))

        with self._odds_lock:
            for m, sd in results:
                rosters = sd.get("rosters") or []
                if len(rosters) < 2:
                    continue
                det = self.bundle.get("match_details", {}).get(m["id"])
                if not det:
                    continue
                parsed_sides: dict[str, dict] = {}
                for ros in rosters:
                    ha = str(ros.get("homeAway") or "").lower()
                    tname = str((ros.get("team") or {}).get("displayName") or "")
                    if ha not in ("home", "away"):
                        if _team_match_score(m["home"], tname) >= _team_match_score(m["away"], tname):
                            ha = "home"
                        else:
                            ha = "away"
                    starters = []
                    for p in ros.get("roster") or []:
                        if not p.get("starter"):
                            continue
                        ath = p.get("athlete") or {}
                        pos = str((p.get("position") or {}).get("abbreviation") or "M")
                        starters.append({
                            "id": int(ath.get("id") or 0),
                            "full": str(ath.get("displayName") or ath.get("shortName") or "Oyuncu"),
                            "jersey": str(p.get("jersey") or ""),
                            "pos": pos,
                            "is_gk": pos.upper() in ("G", "GK"),
                        })
                    if len(starters) >= 10:
                        parsed_sides[ha] = {
                            "players": starters[:11],
                            "formation": str(ros.get("formation") or "").strip(),
                        }
                if "home" not in parsed_sides or "away" not in parsed_sides:
                    continue

                note_parts = []
                att_missing_found = False
                for side_key, tac_key, t_lbl, out_key in (
                    ("home", "home_tactics", f"Ev ({m['home']})", "home_out"),
                    ("away", "away_tactics", f"Dep ({m['away']})", "away_out"),
                ):
                    tac = det.get(tac_key)
                    if not isinstance(tac, dict):
                        continue
                    old_xi = tac.get("xi") or []
                    old_names = [str(p.get("name") or "") for p in old_xi]
                    old_surnames = {nm.split()[-1].lower(): nm for nm in old_names if nm}
                    old_att_surnames = {
                        str(p.get("name") or "").split()[-1].lower()
                        for p in old_xi
                        if p.get("slot_line") == "ATT" and p.get("name")
                    }
                    info = parsed_sides[side_key]
                    off_form = info["formation"] or tac.get("primary_formation") or "4-2-3-1"
                    slot_form = off_form if off_form in FORMATION_SLOTS else (
                        "3-4-2-1" if off_form.startswith(("3-", "5-")) else ("4-3-3" if off_form.startswith("4-3") else ("4-4-2" if off_form.startswith("4-4") else "4-2-3-1"))
                    )
                    st_stats = tac.get("stats") or {}
                    att_elo = int(st_stats.get("oa_att_elo") or 52)
                    def_elo = int(st_stats.get("oa_def_elo") or 52)
                    new_xi = _build_xi(m[side_key], info["players"], slot_form, att_elo, def_elo)
                    new_surnames = {str(p.get("name") or "").split()[-1].lower() for p in new_xi if p.get("name")}
                    dropped = [orig for sn, orig in old_surnames.items() if sn not in new_surnames]
                    if any(sn not in new_surnames for sn in old_att_surnames):
                        att_missing_found = True
                    tac["xi"] = new_xi
                    tac["primary_formation"] = off_form
                    tac["formations_dist"] = [{"formation": off_form, "count": 1, "pct": 100.0}]
                    tac["excluded_out"] = dropped[:6]
                    m[out_key] = dropped[:6]
                    if dropped:
                        note_parts.append(f"{t_lbl} {off_form} [Resmi 11'de yok: {', '.join(dropped[:4])}]")
                    else:
                        note_parts.append(f"{t_lbl} {off_form} [Beklenen 11 ile aynı]")

                # Update 5-back bus & attacker-absence context if official formation/XI changed
                if isinstance(m.get("z00_ctx"), dict):
                    ht_f = str((det.get("home_tactics") or {}).get("primary_formation") or "")
                    at_f = str((det.get("away_tactics") or {}).get("primary_formation") or "")
                    m["z00_ctx"]["bus_sum"] = _is_bus_form(ht_f) + _is_bus_form(at_f)
                    if att_missing_found:
                        m["z00_ctx"]["missing_att"] = True

                full_note = f"Resmi İlk 11 Doğrulandı ({hhmm}): " + " · ".join(note_parts)
                m["injury_notes"] = full_note
                m["confirmed_xi_synced"] = True
                if isinstance(det.get("match"), dict):
                    det["match"]["injury_notes"] = full_note
                    det["match"]["confirmed_xi_synced"] = True
                    det["match"]["home_out"] = m.get("home_out", [])
                    det["match"]["away_out"] = m.get("away_out", [])
                synced_items.append({"match_id": m["id"], "home": m["home"], "away": m["away"]})
        return synced_items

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
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (ICTUS Analytics)",
                "Cache-Control": "no-cache",
                "Pragma": "no-cache",
            },
        )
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

            # Instant score reconciliation: ESPN details (goal events) often update 2-4 min faster than competitor.score!
            ev_gh = sum(1 for e in events_out if e.get("type") in ("goal", "pen", "og") and e.get("side") == "home")
            ev_ga = sum(1 for e in events_out if e.get("type") in ("goal", "pen", "og") and e.get("side") == "away")
            if ev_gh > sh:
                sh = ev_gh
            if ev_ga > sa:
                sa = ev_ga
            if state == "pre" and (sh > 0 or sa > 0):
                state = "in"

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

    def _compute_live_cache_ttl(self, cache: dict | None, now: float, force: bool) -> float:
        """Self-pausing live score TTL: quota-safe for API-Football Free (10m) / Pro (25s), sleeps when idle."""
        af_on = af_client.is_configured()
        af_free = af_on and (af_client.get_tier() == "free")
        if force:
            return 60.0 if af_free else 5.0
        if not cache:
            return 0.0
        if int(cache.get("live_count") or 0) > 0:
            if af_free:
                return 600.0
            return 25.0 if af_on else 8.0
        nxt_ts = float(cache.get("next_kickoff_ts") or 0.0)
        if nxt_ts > 0:
            secs_to_ko = nxt_ts - now
            if secs_to_ko <= 120.0:
                return 120.0 if af_free else 20.0
            return min(3600.0 if af_free else 1800.0, max(60.0, secs_to_ko - 90.0))
        return 3600.0 if af_free else 1800.0  # Passive cache when zero live and zero upcoming matches today

    def get_live_matches(self, force: bool = False) -> dict:
        now = time.time()
        with self._live_lock:
            ttl = self._compute_live_cache_ttl(self._live_cache, now, force)
            if self._live_cache is not None and (now - self._live_cache_ts) < ttl:
                return self._live_cache

        with self._live_fetch_lock:
            now = time.time()
            with self._live_lock:
                ttl = self._compute_live_cache_ttl(self._live_cache, now, force)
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
        if lg in LIVE_LEAGUES and re.fullmatch(r"\d{4,14}", espn_id or ""):
            try:
                url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{lg}/summary?event={espn_id}"
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (ICTUS Analytics)", "Cache-Control": "no-cache"})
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

    def _sync_event_scores(self, events: list[dict]) -> None:
        """Ensure main center scoreboard ALWAYS reflects all goal events immediately (zero lag)."""
        for ev in events:
            evs = ev.get("events") or []
            if not evs:
                continue
            ev_gh = sum(1 for e in evs if e.get("type") in ("goal", "pen", "og") and e.get("side") == "home")
            ev_ga = sum(1 for e in evs if e.get("type") in ("goal", "pen", "og") and e.get("side") == "away")
            if ev_gh > int(ev.get("score_h") or 0):
                ev["score_h"] = ev_gh
            if ev_ga > int(ev.get("score_a") or 0):
                ev["score_a"] = ev_ga

    def _fetch_and_cache_live_matches(self) -> dict:
        now = time.time()
        espn_events: list[dict] = []
        fetch_ok = False
        # Official licensed path: when APIFOOTBALL_KEY is set on Render, use API-Football v3 exclusively!
        if af_client.is_configured():
            try:
                af_evs = af_client.fetch_today_window_events()
                if af_evs:
                    espn_events = af_evs
                    fetch_ok = True
            except Exception:
                pass
        if not fetch_ok:
            try:
                with ThreadPoolExecutor(max_workers=5) as ex:
                    fut_espn = [ex.submit(self._safe_fetch_espn, lg) for lg in LIVE_LEAGUES]
                    for f in fut_espn:
                        res = f.result()
                        if res:
                            fetch_ok = True
                            espn_events.extend(res)
            except Exception:
                pass

        self._sync_event_scores(espn_events)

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
        self._seal_due_prematch_locks()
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
        pre_cards = [c for c in cards if c["state"] == "pre" and float(c.get("kickoff_ts") or 0) > (now - 300.0)]
        pre_cards.sort(key=lambda c: float(c.get("kickoff_ts") or 0))
        next_ko = pre_cards[0]["kickoff_hhmm"] if pre_cards else None
        next_ko_ts = float(pre_cards[0]["kickoff_ts"]) if pre_cards else 0.0
        next_ko_match = f"{pre_cards[0]['home']} - {pre_cards[0]['away']}" if pre_cards else ""
        if next_ko_ts <= 0:
            # Fallback: earliest upcoming match across all 9 leagues in bundle
            fut_dts = []
            for bm in self.bundle.get("matches", []):
                bdt = self._to_trt_dt(str(bm.get("kickoff_utc") or ""))
                if bdt and bdt.timestamp() > now:
                    fut_dts.append((bdt.timestamp(), bdt, bm))
            if fut_dts:
                fut_dts.sort(key=lambda x: x[0])
                next_ko_ts = fut_dts[0][0]
                bdt0 = fut_dts[0][1]
                mo_tr = ["Oca", "Şub", "Mar", "Nis", "May", "Haz", "Tem", "Ağu", "Eyl", "Eki", "Kas", "Ara"][bdt0.month - 1]
                next_ko = f"{bdt0.day} {mo_tr} {bdt0.strftime('%H:%M')}"
                next_ko_match = f"{fut_dts[0][2]['home']} - {fut_dts[0][2]['away']}"

        if live_cnt > 0:
            live_mode = "active_live"
            next_wakeup_sec = 25
        elif next_ko_ts > now:
            live_mode = "standby_until_kickoff"
            next_wakeup_sec = max(25, int(next_ko_ts - now - 60.0))
        else:
            live_mode = "passive_no_matches"
            next_wakeup_sec = 1800

        sched_sec, sched_mode, sched_lbl = self._get_adaptive_odds_schedule()
        payload = {
            "date_trt": now_trt.strftime("%d.%m.%Y"),
            "updated_trt": now_trt.strftime("%H:%M:%S"),
            "source_ok": fetch_ok,
            "live_count": live_cnt,
            "live_engine_mode": live_mode,
            "next_kickoff_hhmm": next_ko,
            "next_kickoff_ts": next_ko_ts,
            "next_kickoff_match": next_ko_match,
            "next_wakeup_sec": next_wakeup_sec,
            "auto_odds_active": True,
            "odds_schedule_mode": sched_mode,
            "odds_schedule_label": sched_lbl,
            "odds_interval_min": int(sched_sec // 60),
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
        ivs = detail["sim_10min"]["intervals"]
        n_ivs = max(1, len(ivs))
        step_m = 90.0 / n_ivs
        mid_idx = max(1, (n_ivs // 2) - 1)
        late_idx = int(round(n_ivs * 0.6))
        for idx, iv in enumerate(ivs):
            lh, la = float(iv["exp_h"]), float(iv["exp_a"])
            if idx >= late_idx:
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
            if n_ivs == len(TEN_MIN_STARTS):
                lo_m, hi_m = TEN_MIN_STARTS[idx] + 1, min(90, TEN_MIN_ENDS[idx])
            else:
                lo_m = max(1, int(round(idx * step_m)) + 1)
                hi_m = min(90, max(lo_m, int(round((idx + 1) * step_m))))
            for _ in range(gh):
                sh += 1
                mn = int(rng.integers(lo_m, max(lo_m + 1, hi_m + 1)))
                ms = f"45+{int(rng.integers(1, 5))}'" if (idx == mid_idx and mn >= 45) else (f"90+{int(rng.integers(1, 6))}'" if (idx == n_ivs - 1 and mn >= 90) else f"{mn}'")
                sc = pick_scorer(h_xi)
                ast = pick_assist(h_xi, sc)
                bev.append({"min_sort": mn, "minute": ms, "team": "home", "type": "goal", "text": f"GOL! {sc} ({m['home']}) · Asist: {ast}", "score": f"{sh}-{sa}"})
            for _ in range(ga):
                sa += 1
                mn = int(rng.integers(lo_m, max(lo_m + 1, hi_m + 1)))
                ms = f"45+{int(rng.integers(1, 5))}'" if (idx == mid_idx and mn >= 45) else (f"90+{int(rng.integers(1, 6))}'" if (idx == n_ivs - 1 and mn >= 90) else f"{mn}'")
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

        return {
            "probs_1x2": {"p1": round(p1 * 100, 1), "px": round(px * 100, 1), "p2": round(p2 * 100, 1)},
            "prob_over25": round(p_o25 * 100, 1),
            "prob_btts": round(p_btts * 100, 1),
            "exp_rem_h": round(rem_h_tot, 2),
            "exp_rem_a": round(rem_a_tot, 2),
            "phases": phase_probs,
        }

    def sportoto_optimize(self, body: dict) -> dict:
        max_cols = max(1, min(200000, int(body.get("max_cols", 243))))
        mode = str(body.get("mode", "hybrid"))
        matches = self.bundle["overview"]["sportoto"].get("matches", [])
        if not matches:
            return {
                "ok": False, "pending_bulletin": True,
                "columns": 0, "n_tek": 0, "n_cifte": 0, "n_kapali": 0, "marks": [],
                "message": str(self.bundle["overview"]["sportoto"].get("message_tr") or "Haftalık 15 maçlık program çok yakında yüklenecek."),
            }
        by_id_m = {m["id"]: m for m in self.bundle.get("matches", [])}
        by_no_m = {int(m["sportoto_no"]): m for m in self.bundle.get("matches", []) if m.get("is_sportoto") and m.get("sportoto_no")}
        hyb_rows = []
        for m in matches:
            src_m = by_id_m.get(m.get("id")) or by_no_m.get(int(m.get("no") or 0)) or {}
            p00_v = float(m.get("p00_ctx_pct") if m.get("p00_ctx_pct") is not None else (src_m.get("p00_ctx_pct") or 0.0))
            lh1, lhx, lh2, _ = _apply_z00_draw_lift(m["Hyb1"], m["HybX"], m["Hyb2"], p00_v)
            hyb_rows.append([lh1, lhx, lh2])
        p_v6 = np.array([[m["P1"], m["PX"], m["P2"]] for m in matches], dtype=float) / 100.0
        p_mkt = np.array([[m["Mkt1"], m["MktX"], m["Mkt2"]] for m in matches], dtype=float) / 100.0
        p_hyb = np.array(hyb_rows, dtype=float) / 100.0
        for arr in (p_v6, p_mkt, p_hyb):
            arr /= arr.sum(axis=1, keepdims=True)
        p_b = p_hyb if mode == "hybrid" else (p_v6 if mode == "v6" else p_mkt)
        cols, n2, n3, ch = best_ticket_for_budget(p_b, max_cols)
        pb_mkt = poisson_binomial_tail_probs(ticket_hit_probs_under(ch, p_b, p_mkt))
        pb_v6 = poisson_binomial_tail_probs(ticket_hit_probs_under(ch, p_b, p_v6))
        marks = [format_mark(p_b[i], int(ch[i])) for i in range(len(matches))]
        return {
            "columns": int(cols),
            "n_tek": len(matches) - n2 - n3, "n_cifte": n2, "n_kapali": n3,
            "marks": marks,
            "under_market": {k: round(v * 100, 3) if k == "p_15" else round(v * 100, 2) if k.startswith("p_") else round(v, 2) for k, v in pb_mkt.items()},
            "under_v6": {k: round(v * 100, 3) if k == "p_15" else round(v * 100, 2) if k.startswith("p_") else round(v, 2) for k, v in pb_v6.items()},
        }

    def _env_special_access_emails(self) -> set[str]:
        emails: set[str] = set()
        env_raw = os.environ.get("SPECIAL_ACCESS_EMAILS", "").strip()
        if env_raw:
            for item in re.split(r"[,;\s]+", env_raw):
                e = item.strip().lower()
                if "@" in e:
                    emails.add(e)
        return emails

    def _load_special_access_emails(self) -> set[str]:
        emails: set[str] = self._env_special_access_emails()
        try:
            if self._special_access_path.exists():
                obj = json.loads(self._special_access_path.read_text(encoding="utf-8"))
                if isinstance(obj, dict) and isinstance(obj.get("emails"), list):
                    for item in obj["emails"]:
                        e = str(item or "").strip().lower()
                        if "@" in e:
                            emails.add(e)
        except Exception:
            pass
        return emails

    def _save_special_access_emails(self):
        try:
            payload = {"emails": sorted(self._special_access_emails), "updated_at": datetime.now(TRT_TZ).strftime("%d.%m.%Y %H:%M")}
            self._special_access_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass

    def _extract_bearer_token(self, auth_header: str) -> str:
        if auth_header and auth_header.lower().startswith("bearer "):
            return auth_header[7:].strip()
        return ""

    def _sb_rest_request(self, method: str, path_qs: str, tok: str, payload: dict | None = None, extra_headers: dict | None = None) -> tuple[int, object]:
        sb_url, sb_key = self._resolve_supabase_env()
        if not (sb_url and sb_key and tok):
            return 0, None
        headers = {
            "apikey": sb_key,
            "Authorization": f"Bearer {tok}",
            "Accept": "application/json",
            "User-Agent": "ICTUSFootball/1.0",
        }
        data = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(payload).encode("utf-8")
        if extra_headers:
            headers.update(extra_headers)
        req = urllib.request.Request(f"{sb_url}/rest/v1/{path_qs}", data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=6) as resp:
                raw = resp.read().decode("utf-8")
                return int(resp.status), (json.loads(raw) if raw.strip() else None)
        except urllib.error.HTTPError as e:
            return int(e.code), None
        except Exception:
            return 0, None

    def _sb_fetch_all_special_grants(self, admin_tok: str) -> tuple[set[str] | None, bool]:
        code, body = self._sb_rest_request("GET", "special_access_grants?select=email", admin_tok)
        if code == 200 and isinstance(body, list):
            out = set()
            for row in body:
                if isinstance(row, dict):
                    em = str(row.get("email") or "").strip().lower()
                    if "@" in em:
                        out.add(em)
            return out, True
        return None, False

    def _sb_check_email_special_grant(self, email: str, user_tok: str) -> tuple[bool | None, bool]:
        code, body = self._sb_rest_request(
            "GET",
            f"special_access_grants?select=email&email=eq.{quote(email, safe='')}",
            user_tok,
        )
        if code == 200 and isinstance(body, list):
            return (len(body) > 0), True
        return None, False

    def _sb_upsert_special_grant(self, target_email: str, allowed: bool, admin_tok: str) -> bool:
        if allowed:
            code, _ = self._sb_rest_request(
                "POST",
                "special_access_grants",
                admin_tok,
                payload={"email": target_email},
                extra_headers={"Prefer": "resolution=merge-duplicates,return=minimal"},
            )
            return code in (200, 201, 204)
        code, _ = self._sb_rest_request(
            "DELETE",
            f"special_access_grants?email=eq.{quote(target_email, safe='')}",
            admin_tok,
        )
        return code in (200, 204)

    def _verify_supabase_user(self, auth_header: str) -> tuple[dict | None, str, int]:
        """Server-side fail-closed Supabase JWT verification returning user id, email, username & token."""
        sb_url, sb_key = self._resolve_supabase_env()
        if not (sb_url and sb_key):
            return None, "auth_not_configured", 503
        tok = ""
        if auth_header and auth_header.lower().startswith("bearer "):
            tok = auth_header[7:].strip()
        if not tok:
            return None, "missing_token", 401
        try:
            req = urllib.request.Request(
                f"{sb_url}/auth/v1/user",
                headers={"Authorization": f"Bearer {tok}", "apikey": sb_key, "User-Agent": "ICTUSFootball/1.0"},
            )
            with urllib.request.urlopen(req, timeout=6) as resp:
                u = json.loads(resp.read().decode("utf-8"))
            uid = str(u.get("id") or "").strip()
            email = str(u.get("email") or "").strip().lower()
            if not (uid and email):
                return None, "invalid_user", 401
            meta = u.get("user_metadata") if isinstance(u.get("user_metadata"), dict) else {}
            uname = str(meta.get("username") or "").strip().lower()
            return {"id": uid, "email": email, "username": uname, "token": tok}, "", 200
        except Exception:
            return None, "auth_verify_failed", 401

    def _verify_supabase_jwt(self, auth_header: str) -> tuple[str | None, str, int]:
        """Server-side fail-closed Supabase JWT verification returning verified lowercase user email."""
        u, err, code = self._verify_supabase_user(auth_header)
        if not u:
            return None, err, code
        return u["email"], "", 200

    # =========================================================================
    # ZERO-ADMIN AUTO-MODERATED PER-MATCH LOBBY FORUM
    # Opens before kickoff -> Closes 30 min after FT -> Auto-purges after 48h
    # =========================================================================
    _LOBBY_POST_GRACE_SEC = 30 * 60       # 30 minutes after match finish
    _LOBBY_MSG_TTL_AFTER_CLOSE = 48 * 3600 # 48 hours after lobby closes -> DB purge
    _LOBBY_MAX_PER_MATCH = 150
    _LOBBY_RATE_LIMIT_SEC = 15.0
    _LOBBY_REPORT_HIDE_THRESHOLD = 3

    @classmethod
    def _norm_lobby_word(cls, w: str) -> str:
        return _mod_norm_word(w)

    @classmethod
    def _validate_lobby_username(cls, raw: str) -> tuple[str | None, str]:
        return _mod_validate_uname(raw)

    @classmethod
    def _moderate_lobby_message(cls, raw: str) -> tuple[str | None, str]:
        return _mod_lobby_msg(raw)

    def _load_lobby_store(self) -> dict:
        try:
            if self._lobby_store_path.exists():
                d = json.loads(self._lobby_store_path.read_text(encoding="utf-8"))
                if isinstance(d, dict):
                    d.setdefault("messages", {})
                    d.setdefault("finished_ts", {})
                    d.setdefault("usernames", {})
                    return d
        except Exception:
            pass
        return {"messages": {}, "finished_ts": {}, "usernames": {}}

    def _save_lobby_store_locked(self):
        try:
            tmp = self._lobby_store_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._lobby_store, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self._lobby_store_path)
        except Exception:
            pass

    def _resolve_lobby_match(self, raw_match_id: str) -> dict:
        """Resolve canonical match_id, current state ('pre'/'in'/'post'), and exact 30-min post-match close window."""
        mid = re.sub(r"[^A-Za-z0-9_\-:]", "", str(raw_match_id or "").strip())[:64]
        now_ts = time.time()
        canon_id = mid
        state = "pre"
        kickoff_ts = None
        label = ""

        # Check live feed cache first (most current state)
        live_match = None
        with self._live_lock:
            l_matches = (self._live_cache or {}).get("matches") or []
        for lm in l_matches:
            if str(lm.get("match_id") or "") == mid or str(lm.get("detail_id") or "") == mid:
                live_match = lm
                break

        # Check main fixture bundle
        bm = None
        for m in self.bundle.get("matches", []):
            if str(m.get("id") or "") == mid or (live_match and str(m.get("id") or "") == str(live_match.get("detail_id") or "")):
                bm = m
                break

        if bm and bm.get("id"):
            canon_id = str(bm["id"])
            label = f"{bm.get('home', '')} - {bm.get('away', '')}"
            di = str(bm.get("date_iso") or "")
            kt = str(bm.get("kickoff_trt") or "")
            if di and kt and ":" in kt:
                try:
                    dt_k = datetime.strptime(f"{di} {kt[:5]}", "%Y-%m-%d %H:%M").replace(tzinfo=TRT_TZ)
                    kickoff_ts = dt_k.timestamp()
                except Exception:
                    pass
            fs = bm.get("final_score")
            if isinstance(fs, dict) and fs.get("state") == "post":
                state = "post"

        if live_match:
            if not bm and live_match.get("detail_id"):
                canon_id = str(live_match["detail_id"])
            elif not bm and live_match.get("match_id"):
                canon_id = str(live_match["match_id"])
            if not label:
                label = f"{live_match.get('home', '')} - {live_match.get('away', '')}"
            st_l = str(live_match.get("state") or "")
            if st_l in ("pre", "in", "post"):
                state = st_l
            if live_match.get("kickoff_ts"):
                try:
                    kickoff_ts = float(live_match["kickoff_ts"])
                except Exception:
                    pass

        tr_res = self._tracked_results.get(canon_id) or self._tracked_results.get(mid)
        if isinstance(tr_res, dict) and tr_res.get("state") == "post":
            state = "post"

        # Determine exact finished_at timestamp (first observed post time, or kickoff + 115 min fallback)
        finished_ts = None
        if state == "post":
            with self._lobby_lock:
                rec_ts = self._lobby_store.get("finished_ts", {}).get(canon_id)
                if rec_ts:
                    finished_ts = float(rec_ts)
                else:
                    # If match started > 115 min ago, anchor to kickoff + 115 min so old matches are immediately closed
                    if kickoff_ts and (now_ts - kickoff_ts) > 125 * 60:
                        finished_ts = kickoff_ts + 115 * 60
                    else:
                        finished_ts = now_ts
                    self._lobby_store.setdefault("finished_ts", {})[canon_id] = finished_ts
                    self._save_lobby_store_locked()

        closes_at_ts = (finished_ts + self._LOBBY_POST_GRACE_SEC) if finished_ts else None
        is_open = True if state in ("pre", "in") else bool(closes_at_ts and now_ts < closes_at_ts)
        closes_in_sec = max(0, int(closes_at_ts - now_ts)) if (closes_at_ts and now_ts < closes_at_ts) else (0 if state == "post" else None)
        # Purge deadline: 48h after close (or kickoff + 72h for upcoming matches, refreshed on post)
        if closes_at_ts:
            expires_at_ts = closes_at_ts + self._LOBBY_MSG_TTL_AFTER_CLOSE
        elif kickoff_ts:
            expires_at_ts = max(now_ts + 48 * 3600, kickoff_ts + 72 * 3600)
        else:
            expires_at_ts = now_ts + 72 * 3600

        return {
            "match_id": canon_id,
            "label": label,
            "state": state,
            "is_open": is_open,
            "closes_at_ts": closes_at_ts,
            "closes_in_sec": closes_in_sec,
            "expires_at_iso": datetime.fromtimestamp(expires_at_ts, tz=timezone.utc).isoformat(),
            "expires_at_ts": expires_at_ts,
        }

    def _purge_expired_lobby_messages(self, bearer_token: str = "", force: bool = False):
        """Auto-purge expired messages (>48h post-close) from both local cache and Supabase DB to keep storage tiny."""
        now_ts = time.time()
        if not force and (now_ts - self._lobby_last_purge_ts) < 600:
            return
        self._lobby_last_purge_ts = now_ts
        with self._lobby_lock:
            changed = False
            msgs_map = self._lobby_store.get("messages", {})
            for mid in list(msgs_map.keys()):
                kept = [x for x in (msgs_map.get(mid) or []) if float(x.get("expires_at_ts") or 0) > now_ts]
                if len(kept) != len(msgs_map.get(mid) or []):
                    changed = True
                if kept:
                    msgs_map[mid] = kept[-self._LOBBY_MAX_PER_MATCH:]
                else:
                    msgs_map.pop(mid, None)
                    changed = True
            # Also prune very old finished_ts markers (>14 days)
            fts = self._lobby_store.get("finished_ts", {})
            for mid in list(fts.keys()):
                if (now_ts - float(fts.get(mid) or 0)) > 14 * 86400:
                    fts.pop(mid, None)
                    changed = True
            if changed:
                self._save_lobby_store_locked()
        if bearer_token:
            try:
                self._sb_rest_request("POST", "rpc/purge_expired_match_chat", bearer_token, {})
            except Exception:
                pass

    def _sb_lobby_read(self, match_id: str, bearer_token: str = "") -> tuple[list[dict] | None, bool]:
        sb_url, sb_key = self._resolve_supabase_env()
        if not (sb_url and sb_key):
            return None, False
        now_iso = datetime.now(timezone.utc).isoformat()
        qs = (
            f"match_chat_messages?select=id,match_id,user_id,username,body,report_count,is_hidden,created_at,expires_at"
            f"&match_id=eq.{quote(match_id, safe='')}"
            f"&is_hidden=eq.false"
            f"&expires_at=gt.{quote(now_iso, safe='')}"
            f"&order=created_at.desc&limit={self._LOBBY_MAX_PER_MATCH}"
        )
        hdrs = {
            "apikey": sb_key,
            "Authorization": f"Bearer {bearer_token or sb_key}",
            "Accept": "application/json",
            "User-Agent": "ICTUSFootball/1.0",
        }
        try:
            req = urllib.request.Request(f"{sb_url}/rest/v1/{qs}", headers=hdrs, method="GET")
            with urllib.request.urlopen(req, timeout=5) as resp:
                rows = json.loads(resp.read().decode("utf-8"))
                if isinstance(rows, list):
                    return list(reversed(rows)), True
        except Exception:
            pass
        return None, False

    def get_lobby_messages(self, raw_match_id: str, auth_header: str = "") -> tuple[dict, int]:
        self._purge_expired_lobby_messages()
        win = self._resolve_lobby_match(raw_match_id)
        mid = win["match_id"]
        caller_uid = ""
        caller_is_admin = False
        bearer_tok = ""
        if auth_header and auth_header.lower().startswith("bearer "):
            u, _, _ = self._verify_supabase_user(auth_header)
            if u:
                caller_uid = u["id"]
                caller_is_admin = (u["email"] == ADMIN_EMAIL)
                bearer_tok = u["token"]

        sb_rows, sb_ok = self._sb_lobby_read(mid, bearer_tok)
        now_ts = time.time()
        out_msgs = []
        if sb_ok and sb_rows is not None:
            for r in sb_rows:
                uid_r = str(r.get("user_id") or "")
                out_msgs.append({
                    "id": str(r.get("id") or ""),
                    "username": str(r.get("username") or "uye"),
                    "text": str(r.get("body") or ""),
                    "created_at": str(r.get("created_at") or ""),
                    "report_count": int(r.get("report_count") or 0),
                    "is_mine": bool(caller_uid and uid_r == caller_uid),
                    "can_delete": bool(caller_is_admin or (caller_uid and uid_r == caller_uid)),
                })
            storage = "supabase"
        else:
            with self._lobby_lock:
                raw_list = list(self._lobby_store.get("messages", {}).get(mid) or [])
            for r in raw_list:
                if r.get("is_hidden") or float(r.get("expires_at_ts") or 0) <= now_ts:
                    continue
                uid_r = str(r.get("user_id") or "")
                out_msgs.append({
                    "id": str(r.get("id") or ""),
                    "username": str(r.get("username") or "uye"),
                    "text": str(r.get("body") or ""),
                    "created_at": str(r.get("created_at") or ""),
                    "report_count": len(r.get("reporters") or []),
                    "is_mine": bool(caller_uid and uid_r == caller_uid),
                    "can_delete": bool(caller_is_admin or (caller_uid and uid_r == caller_uid)),
                })
            storage = "cache"

        return {
            "ok": True,
            "match_id": mid,
            "label": win["label"],
            "state": win["state"],
            "is_open": win["is_open"],
            "closes_in_sec": win["closes_in_sec"],
            "ttl_hours": 48,
            "storage": storage,
            "messages": out_msgs,
        }, 200

    def post_lobby_message(self, raw_match_id: str, body: dict, auth_header: str) -> tuple[dict, int]:
        u, err, code = self._verify_supabase_user(auth_header)
        if not u:
            return {"ok": False, "error": "Yorum yazmak için ücretsiz Gmail hesabınızla giriş yapmalısınız.", "code": err}, code

        win = self._resolve_lobby_match(raw_match_id)
        if not win["is_open"]:
            return {
                "ok": False,
                "error": "Bu maçın lobisi maç bitiminden 30 dakika sonra otomatik olarak kapandı.",
                "code": "lobby_closed",
            }, 403

        # Resolve username (prefer verified metadata -> user_profiles DB lookup -> validated request)
        req_uname = str(u.get("username") or "").strip().lower()
        if not req_uname:
            p_code, p_rows = self._sb_rest_request(
                "GET",
                f"user_profiles?select=username&user_id=eq.{quote(u['id'], safe='')}&limit=1",
                u["token"],
            )
            if p_code == 200 and isinstance(p_rows, list) and p_rows:
                req_uname = str(p_rows[0].get("username") or "").strip().lower()
        if not req_uname:
            req_uname = str(body.get("username") or "").strip().lower()
        uname, u_err = self._validate_lobby_username(req_uname)
        if not uname:
            return {"ok": False, "error": u_err or "Yorum yazmak için geçerli bir kullanıcı adı belirlemelisiniz.", "code": "username_required"}, 400

        clean_txt, mod_err = self._moderate_lobby_message(str(body.get("text") or ""))
        if not clean_txt:
            return {"ok": False, "error": mod_err, "code": "moderated"}, 400

        # Rate limit & duplicate suppression (zero-admin anti-flood)
        now_ts = time.time()
        norm_hash = hashlib.sha1(self._norm_lobby_word(clean_txt).encode("utf-8")).hexdigest()[:16]
        with self._lobby_lock:
            prev = self._lobby_rate.get(u["id"])
            if prev:
                last_ts, last_hash, last_dup_ts = prev
                rem = self._LOBBY_RATE_LIMIT_SEC - (now_ts - last_ts)
                if rem > 0 and u["email"] != ADMIN_EMAIL:
                    return {
                        "ok": False,
                        "error": f"Spam koruması: Yeni mesaj için {int(math.ceil(rem))} saniye bekleyin.",
                        "code": "rate_limited",
                        "retry_after": int(math.ceil(rem)),
                    }, 429
                if norm_hash == last_hash and (now_ts - last_dup_ts) < 300 and u["email"] != ADMIN_EMAIL:
                    return {"ok": False, "error": "Aynı mesajı art arda gönderemezsiniz.", "code": "duplicate"}, 429
            self._lobby_rate[u["id"]] = (now_ts, norm_hash, now_ts)

        msg_id = str(uuid.uuid4())
        now_iso = datetime.now(timezone.utc).isoformat()
        mid = win["match_id"]
        sb_payload = {
            "id": msg_id,
            "match_id": mid,
            "user_id": u["id"],
            "username": uname,
            "body": clean_txt,
            "expires_at": win["expires_at_iso"],
        }
        sb_code, _ = self._sb_rest_request("POST", "match_chat_messages", u["token"], sb_payload)
        if sb_code not in (200, 201):
            with self._lobby_lock:
                arr = self._lobby_store.setdefault("messages", {}).setdefault(mid, [])
                arr.append({
                    "id": msg_id,
                    "match_id": mid,
                    "user_id": u["id"],
                    "username": uname,
                    "body": clean_txt,
                    "created_at": now_iso,
                    "expires_at_ts": win["expires_at_ts"],
                    "reporters": [],
                    "is_hidden": False,
                })
                if len(arr) > self._LOBBY_MAX_PER_MATCH:
                    del arr[:-self._LOBBY_MAX_PER_MATCH]
                self._save_lobby_store_locked()

        self._purge_expired_lobby_messages(u["token"])
        return {
            "ok": True,
            "message": {
                "id": msg_id,
                "username": uname,
                "text": clean_txt,
                "created_at": now_iso,
                "report_count": 0,
                "is_mine": True,
                "can_delete": True,
            },
        }, 201

    def report_lobby_message(self, raw_match_id: str, body: dict, auth_header: str) -> tuple[dict, int]:
        u, err, code = self._verify_supabase_user(auth_header)
        if not u:
            return {"ok": False, "error": "Raporlamak için giriş yapmalısınız.", "code": err}, code
        msg_id = str(body.get("message_id") or "").strip()[:64]
        if not msg_id:
            return {"ok": False, "error": "Geçersiz mesaj."}, 400
        win = self._resolve_lobby_match(raw_match_id)
        mid = win["match_id"]
        # Try Supabase RPC first (atomic deduplicated report + auto-hide at 3 reports)
        sb_code, sb_res = self._sb_rest_request("POST", "rpc/report_match_chat_message", u["token"], {"p_message_id": msg_id})
        if sb_code in (200, 204):
            return {"ok": True, "auto_hidden": bool(isinstance(sb_res, dict) and sb_res.get("hidden"))}, 200
        # Fallback local cache
        with self._lobby_lock:
            arr = self._lobby_store.get("messages", {}).get(mid) or []
            for r in arr:
                if str(r.get("id")) == msg_id:
                    reps = set(r.get("reporters") or [])
                    reps.add(u["id"])
                    r["reporters"] = list(reps)
                    if len(reps) >= self._LOBBY_REPORT_HIDE_THRESHOLD:
                        r["is_hidden"] = True
                    self._save_lobby_store_locked()
                    return {"ok": True, "auto_hidden": bool(r.get("is_hidden"))}, 200
        return {"ok": True, "auto_hidden": False}, 200

    def delete_lobby_message(self, raw_match_id: str, body: dict, auth_header: str) -> tuple[dict, int]:
        u, err, code = self._verify_supabase_user(auth_header)
        if not u:
            return {"ok": False, "error": "Yetkisiz işlem.", "code": err}, code
        msg_id = str(body.get("message_id") or "").strip()[:64]
        if not msg_id:
            return {"ok": False, "error": "Geçersiz mesaj."}, 400
        win = self._resolve_lobby_match(raw_match_id)
        mid = win["match_id"]
        sb_code, _ = self._sb_rest_request("DELETE", f"match_chat_messages?id=eq.{quote(msg_id, safe='')}", u["token"])
        with self._lobby_lock:
            arr = self._lobby_store.get("messages", {}).get(mid) or []
            new_arr = []
            for r in arr:
                if str(r.get("id")) == msg_id and (u["email"] == ADMIN_EMAIL or str(r.get("user_id")) == u["id"]):
                    continue
                new_arr.append(r)
            if len(new_arr) != len(arr):
                self._lobby_store["messages"][mid] = new_arr
                self._save_lobby_store_locked()
        return {"ok": True, "sb_status": sb_code}, 200

    def validate_profile_username(self, body: dict, auth_header: str) -> tuple[dict, int]:
        u, err, code = self._verify_supabase_user(auth_header)
        if not u:
            return {"ok": False, "error": "Önce giriş yapmalısınız.", "code": err}, code
        uname, u_err = self._validate_lobby_username(str(body.get("username") or ""))
        if not uname:
            return {"ok": False, "error": u_err}, 400
        # Check uniqueness in Supabase user_profiles if column exists + local registry
        sb_code, sb_rows = self._sb_rest_request(
            "GET",
            f"user_profiles?select=user_id,username&username=ilike.{quote(uname, safe='')}&limit=2",
            u["token"],
        )
        if sb_code == 200 and isinstance(sb_rows, list):
            for row in sb_rows:
                if str(row.get("user_id") or "") != u["id"]:
                    return {"ok": False, "error": "Bu kullanıcı adı zaten alınmış, lütfen farklı bir ad deneyin."}, 409
        with self._lobby_lock:
            reg = self._lobby_store.setdefault("usernames", {})
            owner = reg.get(uname)
            if owner and owner != u["id"]:
                return {"ok": False, "error": "Bu kullanıcı adı zaten alınmış, lütfen farklı bir ad deneyin."}, 409
            # Remove old alias owned by this user
            for k in [k for k, v in reg.items() if v == u["id"] and k != uname]:
                reg.pop(k, None)
            reg[uname] = u["id"]
            self._save_lobby_store_locked()
        return {"ok": True, "username": uname}, 200

    def get_special_bundle(self, auth_header: str) -> tuple[dict, int]:
        """Strictly fail-closed endpoint serving the 15-match weekly list ONLY to Admin or approved friends."""
        acc, _ = self.check_user_special_access(auth_header)
        if not acc.get("allowed"):
            return {"error": "special_access_required"}, 403
        st_raw = self.bundle.get("overview", {}).get("sportoto") or {"status": "pending_bulletin", "matches": []}
        st_obj = dict(st_raw)
        by_id_m = {m["id"]: m for m in self.bundle.get("matches", [])}
        by_no_m = {int(m["sportoto_no"]): m for m in self.bundle.get("matches", []) if m.get("is_sportoto") and m.get("sportoto_no")}
        st_ms_enriched = []
        for sm in st_raw.get("matches") or []:
            sm_copy = dict(sm)
            src_m = by_id_m.get(sm_copy.get("id")) or by_no_m.get(int(sm_copy.get("no") or 0))
            if src_m:
                if src_m.get("p00_ctx_pct") is not None:
                    sm_copy["p00_ctx_pct"] = src_m.get("p00_ctx_pct")
                if src_m.get("predicted_score"):
                    sm_copy["predicted_score"] = src_m.get("predicted_score")
            st_ms_enriched.append(sm_copy)
        st_obj["matches"] = st_ms_enriched
        flags = {}
        for m in self.bundle.get("matches", []):
            if m.get("is_sportoto"):
                flags[m["id"]] = {
                    "is_sportoto": True,
                    "sportoto_no": m.get("sportoto_no"),
                    "toto_q": m.get("toto_q"),
                    "pq_fav": m.get("pq_fav"),
                }
        return {
            "ok": True,
            "is_admin": bool(acc.get("is_admin")),
            "sportoto": st_obj,
            "flags": flags,
            "ui": build_special_ui_payload(bool(acc.get("is_admin"))),
        }, 200

    def check_user_special_access(self, auth_header: str) -> tuple[dict, int]:
        """Returns whether the authenticated caller is approved for Special Mode (Admin or persistent Supabase DB grant)."""
        email, err, code = self._verify_supabase_jwt(auth_header)
        if not email:
            return {"allowed": False, "is_admin": False, "email": "", "reason": err}, 200
        is_adm = (email == ADMIN_EMAIL)
        if is_adm or (email in self._env_special_access_emails()):
            return {"allowed": True, "is_admin": is_adm, "email": email}, 200

        now = time.time()
        with self._special_access_lock:
            cached = self._special_db_cache.get(email)
            if cached is not None and (now - cached[1]) < 20.0:
                return {"allowed": bool(cached[0]), "is_admin": False, "email": email}, 200

        tok = self._extract_bearer_token(auth_header)
        db_allowed, db_ok = self._sb_check_email_special_grant(email, tok)
        with self._special_access_lock:
            if db_ok and db_allowed is not None:
                allowed = bool(db_allowed)
                self._special_db_cache[email] = (allowed, now)
                if allowed:
                    self._special_access_emails.add(email)
                else:
                    self._special_access_emails.discard(email)
            else:
                allowed = (email in self._special_access_emails)
        return {"allowed": allowed, "is_admin": False, "email": email}, 200

    def get_admin_special_access(self, auth_header: str) -> tuple[dict, int]:
        email, err, code = self._verify_supabase_jwt(auth_header)
        if not email:
            return {"error": err}, code
        if email != ADMIN_EMAIL:
            return {"error": "forbidden"}, 403
        tok = self._extract_bearer_token(auth_header)
        db_emails, db_ok = self._sb_fetch_all_special_grants(tok)
        env_emails = self._env_special_access_emails()
        with self._special_access_lock:
            if db_ok and db_emails is not None:
                self._special_access_emails = set(db_emails) | env_emails
                self._save_special_access_emails()
                self._special_db_cache.clear()
            lst = sorted(self._special_access_emails)
        return {"ok": True, "emails": lst, "persistent_db": bool(db_ok), "env_sync": ",".join(lst)}, 200

    def set_admin_special_access(self, target_email: str, allowed: bool, auth_header: str) -> tuple[dict, int]:
        email, err, code = self._verify_supabase_jwt(auth_header)
        if not email:
            return {"error": err}, code
        if email != ADMIN_EMAIL:
            return {"error": "forbidden"}, 403
        tgt = str(target_email or "").strip().lower()
        if "@" not in tgt or len(tgt) > 120:
            return {"error": "invalid_email"}, 400
        tok = self._extract_bearer_token(auth_header)
        db_saved = self._sb_upsert_special_grant(tgt, bool(allowed), tok)
        with self._special_access_lock:
            if allowed:
                self._special_access_emails.add(tgt)
            else:
                self._special_access_emails.discard(tgt)
            self._special_db_cache.pop(tgt, None)
            self._save_special_access_emails()
            lst = sorted(self._special_access_emails)
        return {
            "ok": True,
            "target_email": tgt,
            "allowed": bool(allowed),
            "emails": lst,
            "persistent_db": bool(db_saved),
            "env_sync": ",".join(lst),
        }, 200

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
        email, err, code = self._verify_supabase_jwt(auth_header)
        if not email:
            return {"error": err}, code
        if email != ADMIN_EMAIL:
            return {"error": "forbidden"}, 403
        now_str = datetime.now(TRT_TZ).strftime("%d.%m.%Y %H:%M")
        new_st = {"locked": bool(locked), "updated_at": now_str, "updated_by": ADMIN_EMAIL}
        with self._save_lock_lock:
            self._save_lock_state = new_st
            try:
                self._save_lock_path.write_text(json.dumps(new_st, ensure_ascii=False), encoding="utf-8")
            except Exception:
                pass
        return {"ok": True, "save_locked": new_st["locked"], "save_lock_updated_at": now_str}, 200

    def admin_force_refresh(self, auth_header: str) -> tuple[dict, int]:
        email, err, code = self._verify_supabase_jwt(auth_header)
        if not email:
            return {"error": err}, code
        if email != ADMIN_EMAIL:
            return {"error": "forbidden"}, 403
        res = self.trigger_auto_odds_refresh(force=True)
        return res, 200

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
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "SAMEORIGIN")
        self.send_header("Referrer-Policy", "strict-origin-when-cross-origin")
        self.send_header("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        if use_gz:
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj: dict, status: int = 200):
        data = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        gz = gzip.compress(data, compresslevel=5) if len(data) > 1024 and self._accepts_gzip() else None
        self._send_bytes(data, gz, "application/json; charset=utf-8", status=status)

    def _base_url(self) -> str:
        proto = (self.headers.get("X-Forwarded-Proto") or "https").split(",")[0].strip()
        host = (self.headers.get("Host") or "ictusfootball.onrender.com").strip()
        return f"{proto}://{host}"

    def do_GET(self):
        path = urlparse(self.path).path
        norm_path = (path.rstrip("/") or "/").lower()
        legal_html = render_legal_page(norm_path, self._base_url())
        if legal_html is not None:
            gz = gzip.compress(legal_html, compresslevel=5) if self._accepts_gzip() else None
            self._send_bytes(legal_html, gz, "text/html; charset=utf-8", cache_ctrl="public, max-age=60, must-revalidate")
            return
        if norm_path == "/robots.txt":
            raw = build_robots_txt(self._base_url())
            self._send_bytes(raw, None, "text/plain; charset=utf-8", cache_ctrl="public, max-age=3600")
            return
        if norm_path == "/sitemap.xml":
            raw = build_sitemap_xml(self._base_url())
            self._send_bytes(raw, None, "application/xml; charset=utf-8", cache_ctrl="public, max-age=3600")
            return
        if norm_path == "/ads.txt":
            raw = build_ads_txt(os.environ.get("ADSENSE_PUB_ID", ""))
            self._send_bytes(raw, None, "text/plain; charset=utf-8", cache_ctrl="public, max-age=3600")
            return
        is_spa_route = norm_path in (
            "/", "/index.html",
            "/haftanin-maclari", "/mac-analizi", "/canli-mac", "/planlarim", "/admin",
            "/kolon-planlayici", "/kolon", "/planner", "/spor-toto", "/sportoto",
            "/week", "/matches", "/analiz", "/canli", "/takip", "/profil",
            "/analysis", "/live", "/plans", "/tracker",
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
        elif path == "/api/my_access":
            res, code = APP.check_user_special_access(self.headers.get("Authorization", ""))
            self._json(res, status=code)
        elif path == "/api/special_bundle":
            res, code = APP.get_special_bundle(self.headers.get("Authorization", ""))
            self._json(res, status=code)
        elif path == "/api/admin/special_access":
            res, code = APP.get_admin_special_access(self.headers.get("Authorization", ""))
            self._json(res, status=code)
        elif path == "/api/auto_refresh":
            self._json(APP.trigger_auto_odds_refresh(force=False))
        elif path == "/api/matches":
            APP.maybe_trigger_stale_refresh_async()
            with APP._cache_lock:
                raw, gz = APP._matches_pair
            self._send_bytes(raw, gz, "application/json; charset=utf-8")
        elif path.startswith("/api/match/"):
            mid = path.split("/api/match/", 1)[1].strip("/")
            with APP._cache_lock:
                raw, gz = APP._detail_pairs.get(mid, APP._default_detail_pair)
            self._send_bytes(raw, gz, "application/json; charset=utf-8")
        elif path == "/api/overview":
            APP.maybe_trigger_stale_refresh_async()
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
        elif path.startswith("/api/lobby/"):
            mid = path.split("/api/lobby/", 1)[1].strip("/").split("/")[0]
            res, code = APP.get_lobby_messages(mid, self.headers.get("Authorization", ""))
            self._json(res, status=code)
        else:
            static_exts = (".js", ".css", ".png", ".jpg", ".jpeg", ".svg", ".ico", ".json", ".map", ".woff", ".woff2", ".webp", ".txt", ".xml", ".mp4")
            if norm_path.startswith("/api/") or norm_path.startswith("/static/") or norm_path.endswith(static_exts):
                self._json({"error": "not found"}, 404)
            else:
                self.send_response(302)
                self.send_header("Location", "/")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", "0")
                self.end_headers()

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            length = int(self.headers.get("Content-Length", 0))
        except Exception:
            self._json({"error": "invalid content-length"}, 400)
            return
        if length < 0 or length > 65536:
            self._json({"error": "payload too large"}, 413)
            return
        try:
            raw_b = self.rfile.read(length) if length > 0 else b"{}"
            body = json.loads(raw_b.decode("utf-8")) if raw_b else {}
            if not isinstance(body, dict):
                raise ValueError("json body must be an object")
        except Exception:
            self._json({"error": "invalid json"}, 400)
            return
        if path == "/api/play_match":
            seed = body.get("seed")
            try:
                seed_i = int(seed) if seed is not None else None
            except Exception:
                seed_i = None
            self._json(APP.play_match(str(body.get("match_id", "st_01"))[:48], seed_i))
        elif path == "/api/simulate_live":
            self._json(APP.simulate_live(body))
        elif path == "/api/live_recalc":
            self._json(APP.live_recalc(body))
        elif path in ("/api/sportoto_optimize", "/api/combo_optimize"):
            # Strictly fail-closed: NEVER allow unauthenticated or unapproved callers even if env is missing!
            acc, _ = APP.check_user_special_access(self.headers.get("Authorization", ""))
            if not acc.get("allowed"):
                self._json({"error": "special_access_required"}, status=403)
                return
            self._json(APP.sportoto_optimize(body))
        elif path == "/api/admin/save_lock":
            res, code = APP.set_manual_save_lock(bool(body.get("locked", False)), self.headers.get("Authorization", ""))
            self._json(res, status=code)
        elif path == "/api/admin/special_access":
            res, code = APP.set_admin_special_access(str(body.get("email") or ""), bool(body.get("allowed", False)), self.headers.get("Authorization", ""))
            self._json(res, status=code)
        elif path == "/api/admin/force_refresh":
            res, code = APP.admin_force_refresh(self.headers.get("Authorization", ""))
            self._json(res, status=code)
        elif path == "/api/profile/username":
            res, code = APP.validate_profile_username(body, self.headers.get("Authorization", ""))
            self._json(res, status=code)
        elif path.startswith("/api/lobby/"):
            parts = path.split("/api/lobby/", 1)[1].strip("/").split("/")
            mid = parts[0] if len(parts) >= 1 else ""
            act = parts[1] if len(parts) >= 2 else "message"
            auth_h = self.headers.get("Authorization", "")
            if act == "message":
                res, code = APP.post_lobby_message(mid, body, auth_h)
            elif act == "report":
                res, code = APP.report_lobby_message(mid, body, auth_h)
            elif act == "delete":
                res, code = APP.delete_lobby_message(mid, body, auth_h)
            else:
                res, code = {"error": "not found"}, 404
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
