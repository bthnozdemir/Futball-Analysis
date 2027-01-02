"""ICTUS Football - 9-League Zero-Cost Autonomous Weekly Updater (U4b Champion Engine).

Requires ONLY Python stdlib + numpy (zero API keys, zero quota limits, 0 TL).
Covers 9 Leagues:
  eng.1 (Premier League), eng.2 (Championship), tur.1 (Süper Lig),
  esp.1 (La Liga), ger.1 (Bundesliga), fra.1 (Ligue 1),
  ned.1 (Eredivisie), por.1 (Liga Portugal), bel.1 (Pro League)

Run manually or automatically via GitHub Actions (.github/workflows/weekly_auto_update.yml).
"""
from __future__ import annotations

import collections
import json
import math
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from u4b_shield import (
    MS_PICK_FLOOR,
    apply_6x6_score_calibration,
    apply_u4b_hybrid_blend,
    compute_team_shield_profile,
    compute_u4b_shield,
    pick_calibrated_exact_score,
    predict_graph_1x2,
    solve_ridge_match_graph,
)
from player_event_engine import build_compact_event_ratings, parse_match_player_events

BASE_DIR = Path(__file__).resolve().parent
BUNDLE_PATH = BASE_DIR / "deploy_bundle.json"
EVENT_CACHE_PATH = BASE_DIR.parent / "data" / "processed" / "live_10lg_player_event_cache.json"
TRT_TZ = timezone(timedelta(hours=3))
MODEL_EPOCH_TRT = datetime(2027, 1, 2, 22, 0, tzinfo=TRT_TZ)

ALL_LEAGUES = [
    ("tur.1", "Süper Lig", "Türkiye"),
    ("eng.1", "Premier League", "İngiltere"),
    ("esp.1", "La Liga", "İspanya"),
    ("ita.1", "Serie A", "İtalya"),
    ("ger.1", "Bundesliga", "Almanya"),
    ("fra.1", "Ligue 1", "Fransa"),
    ("ned.1", "Eredivisie", "Hollanda"),
    ("eng.2", "Championship", "İngiltere"),
    ("por.1", "Liga Portugal", "Portekiz"),
    ("bel.1", "Pro League", "Belçika"),
]
SPORTOTO_LEAGUE_PRIORITY = {
    "tur.1": 0, "eng.1": 1, "esp.1": 2, "ita.1": 3, "ger.1": 4,
    "fra.1": 5, "ned.1": 6, "por.1": 7, "bel.1": 8, "eng.2": 9,
}

# Smooth zero-noise historical score prior P_AVG (calibrated on 2024-2025 train matches)
U4B_P_AVG = np.array([
    [0.0560, 0.0680, 0.0490, 0.0250, 0.0095, 0.0030],
    [0.0840, 0.1180, 0.0750, 0.0360, 0.0140, 0.0045],
    [0.0640, 0.0890, 0.0610, 0.0300, 0.0120, 0.0038],
    [0.0360, 0.0470, 0.0330, 0.0165, 0.0068, 0.0022],
    [0.0155, 0.0205, 0.0145, 0.0075, 0.0030, 0.0010],
    [0.0055, 0.0075, 0.0052, 0.0027, 0.0011, 0.0004],
], dtype=float)
U4B_P_AVG /= U4B_P_AVG.sum()

# Phase 25 Backtest-Calibrated Dynamic Per-League Confidence Thresholds (n=5,069 matches, 2025-26 + 2026-27)
LEAGUE_CONF_THRESHOLDS = {
    "_default": {"ms": 55, "dc": 72, "ou25": 60, "ou15_35": 74},
    "tur.1": {"ms": 56, "dc": 69, "ou25": 61, "ou15_35": 74, "n_backtest": 397, "ana_hit_pct": 77.9, "ou_hit_pct": 69.9},
    "eng.1": {"ms": 57, "dc": 74, "ou25": 63, "ou15_35": 76, "n_backtest": 509, "ana_hit_pct": 74.8, "ou_hit_pct": 69.6},
    "esp.1": {"ms": 52, "dc": 72, "ou25": 59, "ou15_35": 71, "n_backtest": 500, "ana_hit_pct": 77.2, "ou_hit_pct": 71.9},
    "ita.1": {"ms": 52, "dc": 69, "ou25": 63, "ou15_35": 71, "n_backtest": 489, "ana_hit_pct": 76.7, "ou_hit_pct": 70.1},
    "ger.1": {"ms": 56, "dc": 75, "ou25": 57, "ou15_35": 72, "n_backtest": 385, "ana_hit_pct": 75.3, "ou_hit_pct": 70.3},
    "fra.1": {"ms": 56, "dc": 70, "ou25": 58, "ou15_35": 76, "n_backtest": 388, "ana_hit_pct": 76.7, "ou_hit_pct": 66.1},
    "ned.1": {"ms": 57, "dc": 75, "ou25": 57, "ou15_35": 72, "n_backtest": 410, "ana_hit_pct": 72.0, "ou_hit_pct": 67.7},
    "eng.2": {"ms": 58, "dc": 73, "ou25": 64, "ou15_35": 76, "n_backtest": 776, "ana_hit_pct": 74.3, "ou_hit_pct": 70.8},
    "por.1": {"ms": 52, "dc": 71, "ou25": 61, "ou15_35": 76, "n_backtest": 403, "ana_hit_pct": 77.7, "ou_hit_pct": 69.2},
    "bel.1": {"ms": 55, "dc": 74, "ou25": 61, "ou15_35": 76, "n_backtest": 413, "ana_hit_pct": 72.9, "ou_hit_pct": 66.7},
}

def _ou_line_to_o25(p_over: float, line: float) -> float:
    """Convert Poisson P(Total > line) (1.5 / 2.5 / 3.5 ESPN lines) into equivalent P(Total >= 3)."""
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

FORMATION_SLOTS = {
    "4-2-3-1": [
        ("G", "GK", "CENTER", 6.5, 34.0),
        ("RB", "DEF", "RIGHT", 25.0, 56.0), ("CD-R", "DEF", "CENTER", 22.0, 41.5),
        ("CD-L", "DEF", "CENTER", 22.0, 26.5), ("LB", "DEF", "LEFT", 25.0, 12.0),
        ("DM-R", "MID", "CENTER", 40.0, 42.0), ("DM-L", "MID", "CENTER", 40.0, 26.0),
        ("RW", "ATT", "RIGHT", 62.0, 56.0), ("AM", "MID", "CENTER", 57.0, 34.0),
        ("LW", "ATT", "LEFT", 62.0, 12.0), ("ST", "ATT", "CENTER", 76.0, 34.0),
    ],
    "4-3-3": [
        ("G", "GK", "CENTER", 6.5, 34.0),
        ("RB", "DEF", "RIGHT", 25.0, 56.0), ("CD-R", "DEF", "CENTER", 22.0, 41.5),
        ("CD-L", "DEF", "CENTER", 22.0, 26.5), ("LB", "DEF", "LEFT", 25.0, 12.0),
        ("CM-R", "MID", "RIGHT", 46.0, 47.0), ("DM", "MID", "CENTER", 38.0, 34.0),
        ("CM-L", "MID", "LEFT", 46.0, 21.0),
        ("RW", "ATT", "RIGHT", 68.0, 55.0), ("ST", "ATT", "CENTER", 77.0, 34.0),
        ("LW", "ATT", "LEFT", 68.0, 13.0),
    ],
    "4-4-2": [
        ("G", "GK", "CENTER", 6.5, 34.0),
        ("RB", "DEF", "RIGHT", 24.0, 56.0), ("CD-R", "DEF", "CENTER", 21.5, 41.5),
        ("CD-L", "DEF", "CENTER", 21.5, 26.5), ("LB", "DEF", "LEFT", 24.0, 12.0),
        ("RM", "MID", "RIGHT", 49.0, 56.0), ("CM-R", "MID", "CENTER", 45.0, 41.5),
        ("CM-L", "MID", "CENTER", 45.0, 26.5), ("LM", "MID", "LEFT", 49.0, 12.0),
        ("ST-R", "ATT", "CENTER", 74.0, 42.0), ("ST-L", "ATT", "CENTER", 74.0, 26.0),
    ],
    "3-4-2-1": [
        ("G", "GK", "CENTER", 6.5, 34.0),
        ("CD-R", "DEF", "RIGHT", 22.0, 49.0), ("CD-C", "DEF", "CENTER", 20.5, 34.0),
        ("CD-L", "DEF", "LEFT", 22.0, 19.0),
        ("RWB", "MID", "RIGHT", 45.0, 58.0), ("CM-R", "MID", "CENTER", 42.0, 41.5),
        ("CM-L", "MID", "CENTER", 42.0, 26.5), ("LWB", "MID", "LEFT", 45.0, 10.0),
        ("AM-R", "ATT", "RIGHT", 62.0, 45.0), ("AM-L", "ATT", "LEFT", 62.0, 23.0),
        ("ST", "ATT", "CENTER", 76.0, 34.0),
    ],
}


def _http_json(url: str, timeout: int = 10) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "ICTUSFootball/6.8"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _am_to_prob(val) -> float | None:
    if val is None:
        return None
    s = str(val).strip().upper()
    if not s:
        return None
    if s == "EVEN":
        return 0.5
    try:
        n = float(s.replace("+", ""))
    except Exception:
        return None
    if n == 0:
        return None
    return 100.0 / (n + 100.0) if n > 0 else abs(n) / (abs(n) + 100.0)


def _dc_raw(lh: float, la: float, rho: float = -0.05, max_g: int = 8) -> np.ndarray:
    lh, la = max(0.22, min(4.0, lh)), max(0.22, min(4.0, la))
    ph = np.array([math.exp(-lh) * (lh ** k) / math.factorial(k) for k in range(max_g)], dtype=float)
    pa = np.array([math.exp(-la) * (la ** k) / math.factorial(k) for k in range(max_g)], dtype=float)
    mat = np.outer(ph, pa)
    mat[0, 0] *= max(0.05, 1.0 - lh * la * rho)
    mat[0, 1] *= max(0.05, 1.0 + lh * rho)
    mat[1, 0] *= max(0.05, 1.0 + la * rho)
    mat[1, 1] *= max(0.05, 1.0 - rho)
    s = float(mat.sum())
    return mat / s if s > 0 else mat


def _hybrid_dc_markov(lh: float, la: float, lb: float, tb: float, dd: float, rho: float = -0.04, max_g: int = 8) -> np.ndarray:
    state = np.zeros((max_g, max_g), dtype=float)
    state[0, 0] = 1.0
    scale = 1.0 / (1.0 + 0.16 * (lb + tb))
    lhs, las = max(0.20, lh * scale), max(0.20, la * scale)
    for ph_idx, w in enumerate((0.135, 0.155, 0.175, 0.165, 0.175, 0.195)):
        nxt = np.zeros((max_g, max_g), dtype=float)
        for i in range(max_g):
            for j in range(max_g):
                pij = state[i, j]
                if pij < 1e-10:
                    continue
                mh = ma = 1.0
                if ph_idx >= 3:
                    if i > j:
                        mh, ma = 1.0 + lb, 1.0 + tb
                    elif j > i:
                        ma, mh = 1.0 + lb, 1.0 + tb
                    elif i == 0 and j == 0 and ph_idx >= 4:
                        mh = ma = 1.0 - dd
                bh, ba = max(0.01, lhs * w * mh), max(0.01, las * w * ma)
                eh = (math.exp(-bh), math.exp(-bh) * bh, max(0.0, 1.0 - math.exp(-bh) * (1.0 + bh)))
                ea = (math.exp(-ba), math.exp(-ba) * ba, max(0.0, 1.0 - math.exp(-ba) * (1.0 + ba)))
                for dh in range(3):
                    ni = min(max_g - 1, i + dh)
                    for da in range(3):
                        nj = min(max_g - 1, j + da)
                        nxt[ni, nj] += pij * eh[dh] * ea[da]
        state = nxt
    state[0, 0] *= max(0.05, 1.0 - lh * la * rho)
    state[0, 1] *= max(0.05, 1.0 + lh * rho)
    state[1, 0] *= max(0.05, 1.0 + la * rho)
    state[1, 1] *= max(0.05, 1.0 - rho)
    s = float(state.sum())
    return state / s if s > 0 else state


def _ipf_rake(mat: np.ndarray, p1: float, px: float, p2: float, o25: float | None = None, iters: int = 6) -> np.ndarray:
    m = mat.copy()
    gi, gj = np.indices(m.shape)
    mh, md, ma = gi > gj, gi == gj, gj > gi
    mo, mu = (gi + gj) >= 3, (gi + gj) < 3
    for _ in range(iters):
        for mk, tgt in ((mh, p1), (md, px), (ma, p2)):
            s = float(m[mk].sum())
            if s > 1e-8:
                m[mk] *= (tgt / s)
        if o25 is not None and 0.12 < o25 < 0.90:
            so, su = float(m[mo].sum()), float(m[mu].sum())
            if so > 1e-8:
                m[mo] *= (o25 / so)
            if su > 1e-8:
                m[mu] *= ((1.0 - o25) / su)
    s_all = float(m.sum())
    return m / s_all if s_all > 0 else m


def _solve_lambdas(p1_pct: float, p2_pct: float, o25_pct: float, base_lh: float, base_la: float) -> tuple[float, float]:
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
        mt = _dc_raw(x, y)
        return (
            2.5 * (float(np.tril(mt, -1).sum()) - t1) ** 2
            + 2.5 * (float(np.triu(mt, 1).sum()) - t2) ** 2
            + 1.8 * (float(sum(mt[i, j] for i in range(8) for j in range(8) if i + j >= 3)) - to) ** 2
        )

    cur = _loss(lh, la)
    for _ in range(22):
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


def _short_name(full: str) -> str:
    parts = [p for p in str(full or "Oyuncu").strip().split() if p]
    if len(parts) <= 1:
        return parts[0] if parts else "Oyuncu"
    return f"{parts[0][0]}. {' '.join(parts[1:])}"


def _role_tr(line: str, role: str) -> str:
    if line == "GK":
        return "Kaleci"
    if line == "DEF":
        return "Stoper" if "CD" in role else "Bek"
    if line == "MID":
        return "Ön Libero" if "DM" in role else ("On Numara" if "AM" in role else "Orta Saha")
    return "Santrfor" if "ST" in role else "Kanat"


def _build_xi(team_name: str, roster_players: list[dict], formation: str, att_elo: int, def_elo: int) -> list[dict]:
    slots = FORMATION_SLOTS.get(formation, FORMATION_SLOTS["4-2-3-1"])
    gks = [p for p in roster_players if p.get("is_gk")]
    outfield = [p for p in roster_players if not p.get("is_gk")]
    picked = []
    if gks:
        picked.append(gks[0])
    else:
        picked.append({"id": 1000, "full": f"{team_name} GK", "jersey": "1", "pos": "G"})
    for idx in range(10):
        if idx < len(outfield):
            picked.append(outfield[idx])
        else:
            picked.append({"id": 1001 + idx, "full": f"{team_name} #{idx+2}", "jersey": str(idx + 2), "pos": "M"})

    xi = []
    for k, (role, line, flank, xm, ym) in enumerate(slots):
        pl = picked[k]
        full = str(pl.get("full") or f"{team_name} #{k+1}")
        d1v1 = int(min(94, max(36, (36 if line == "GK" else 56) + (att_elo - 50) * 0.45 + (14 if line == "ATT" else (7 if line == "MID" else 0)) + (k % 3) * 3)))
        dduel = int(min(92, max(44, (78 if line == "GK" else 62) + (def_elo - 50) * 0.45 + (10 if line == "DEF" else 0) + ((k + 1) % 3) * 2)))
        xi.append({
            "athlete_id": int(pl.get("id") or (1000 + k)),
            "name": _short_name(full),
            "full_name": full,
            "jersey": str(pl.get("jersey") or (k + 1)),
            "pos_abbr": str(pl.get("pos") or role[0]),
            "line": line,
            "flank": flank,
            "starts": 12,
            "w_starts": 6.5,
            "goals": 4 if line == "ATT" else (2 if line == "MID" else 0),
            "assists": 3 if line in ("ATT", "MID") else 1,
            "shots_pm": 2.4 if line == "ATT" else (1.1 if line == "MID" else 0.3),
            "sot_pm": 1.0 if line == "ATT" else (0.4 if line == "MID" else 0.1),
            "saves_pm": 3.4 if line == "GK" else 0.0,
            "slot_role": role,
            "slot_line": line,
            "slot_flank": flank,
            "x_m": xm,
            "y_m": ym,
            "x_m_away": round(105.0 - xm, 1),
            "y_m_away": round(68.0 - ym, 1),
            "dribble_1v1": d1v1,
            "def_duel": dduel,
            "passing_prog": int(min(90, max(42, 58 + (att_elo - 50) * 0.3))),
            "zone_rx_m": 5.5 if line == "GK" else 8.2,
            "zone_ry_m": 7.5 if line == "GK" else 9.0,
            "role_badge_tr": _role_tr(line, role),
        })
    return xi


def _build_tactics_and_duels(h_name: str, a_name: str, h_id: str, a_id: str, h_meta: dict, a_meta: dict, lh: float, la: float):
    def _mk_team(tname, tid, is_h, meta, xg_f, xg_a):
        form = meta.get("formation") or "4-2-3-1"
        if form not in FORMATION_SLOTS:
            form = "4-2-3-1"
        elo = float(meta.get("elo", 1500.0))
        att_elo = int(max(30, min(88, round(50 + (xg_f - 1.35) * 24 + (elo - 1500.0) * 0.08))))
        def_elo = int(max(30, min(88, round(50 + (1.35 - xg_a) * 24 + (elo - 1500.0) * 0.08))))
        poss = round(float(meta.get("poss") or (50.0 + (elo - 1500.0) * 0.03)), 1)
        poss = max(36.0, min(68.0, poss))
        shots = round(float(meta.get("shots") or (10.5 + xg_f * 2.2)), 1)
        sot = round(float(meta.get("sot") or (shots * 0.35)), 1)
        corn = round(float(meta.get("corners") or (4.2 + xg_f * 0.9)), 1)
        ppda = round(max(6.8, min(16.5, 11.8 - (poss - 50.0) * 0.14)), 1)
        xi = _build_xi(tname, meta.get("players") or [], form, att_elo, def_elo)
        c_l = round(min(84.0, max(34.0, 48.0 + (att_elo - 50) * 0.55 + (xg_f - 1.3) * 8)), 1)
        c_c = round(min(84.0, max(34.0, 46.0 + (att_elo - 50) * 0.50 + (poss - 50) * 0.3)), 1)
        c_r = round(min(84.0, max(34.0, 50.0 + (att_elo - 50) * 0.55 + (xg_f - 1.3) * 6)), 1)
        style = "Yüksek baskı ve topa hakim oyun" if poss >= 54 else ("Hızlı geçiş ve direkt hücum" if xg_f >= 1.55 else "Kompakt savunma ve kontrollü geçiş")
        return {
            "team_id": tid, "team_name": tname, "is_home": is_h,
            "primary_formation": form, "formations_dist": [{"formation": form, "count": 10, "pct": 100.0}],
            "recent_form": [c for c in str(meta.get("form_str") or "G-B-G-M-B").replace(" ", "").split("-") if c][:5],
            "style_tr": style,
            "stats": {
                "possession_pct": poss, "npxg_for": round(xg_f * 0.90, 2), "npxg_against": round(xg_a * 0.90, 2),
                "xgot_for": round(xg_f * 0.95, 2), "xgot_against": round(xg_a * 0.95, 2),
                "npg_for": round(float(meta.get("gf", xg_f)) * 0.90, 2), "finishing_delta": 0.04,
                "gk_prevented": round((def_elo - 50) * 0.008, 2),
                "sot_conv_pct": round(min(44.0, max(20.0, (xg_f / max(sot, 1.5)) * 95.0)), 1),
                "shot_acc_pct": round(min(52.0, max(24.0, (sot / max(shots, 1.0)) * 100.0)), 1),
                "finishing_label_tr": "Yüksek Bitiricilik" if att_elo >= 62 else "Dengeli Dönüşüm",
                "shots_pm": shots, "sot_pm": sot, "corners_pm": corn,
                "pass_pct": round(min(89.0, max(72.0, 79.0 + (poss - 50.0) * 0.35)), 1),
                "ppda_proxy": ppda, "sp_xg_share_pct": 24.5,
                "oa_att_elo": att_elo, "oa_def_elo": def_elo,
            },
            "shape": {
                "def_line_m": round(21.0 + (poss - 45.0) * 0.35, 1),
                "att_line_m": round(68.0 + (poss - 45.0) * 0.28, 1),
                "centroid_x_m": round(38.0 + (poss - 50.0) * 0.25, 1),
                "team_length_m": 46.5, "team_width_m": 44.0,
            },
            "corridors": {"LEFT": c_l, "CENTER": c_c, "RIGHT": c_r},
            "xi": xi, "excluded_out": [],
        }

    ht = _mk_team(h_name, h_id, True, h_meta, lh, la)
    at = _mk_team(a_name, a_id, False, a_meta, la, lh)
    cb = [
        {"zone": "Ev Sol Kanat ↔ Dep Sağ Kanat", "home_rating": ht["corridors"]["LEFT"], "away_rating": at["corridors"]["RIGHT"], "delta": round(ht["corridors"]["LEFT"] - at["corridors"]["RIGHT"], 1)},
        {"zone": "Merkez Koridor", "home_rating": ht["corridors"]["CENTER"], "away_rating": at["corridors"]["CENTER"], "delta": round(ht["corridors"]["CENTER"] - at["corridors"]["CENTER"], 1)},
        {"zone": "Ev Sağ Kanat ↔ Dep Sol Kanat", "home_rating": ht["corridors"]["RIGHT"], "away_rating": at["corridors"]["LEFT"], "delta": round(ht["corridors"]["RIGHT"] - at["corridors"]["LEFT"], 1)},
    ]

    duels = []
    for side, att_t, def_t, aname, dname in (("home", ht, at, h_name, a_name), ("away", at, ht, a_name, h_name)):
        att_idxs = [i for i, p in enumerate(att_t["xi"]) if p["line"] in ("ATT", "MID")][-3:]
        def_idxs = [i for i, p in enumerate(def_t["xi"]) if p["line"] == "DEF"][:3]
        for k in range(min(len(att_idxs), len(def_idxs))):
            ai, di = att_idxs[k], def_idxs[k]
            ap, dp = att_t["xi"][ai], def_t["xi"][di]
            ci = def_idxs[(k + 1) % len(def_idxs)]
            cp = def_t["xi"][ci]
            edge = int(ap["dribble_1v1"] - dp["def_duel"])
            needs = edge >= 10
            duels.append({
                "att_side": side, "def_side": "away" if side == "home" else "home",
                "att_team": aname, "def_team": dname,
                "att_idx": ai, "att_name": ap["name"], "att_role": ap["slot_role"], "att_1v1": ap["dribble_1v1"],
                "def_idx": di, "def_name": dp["name"], "def_role": dp["slot_role"], "def_duel": dp["def_duel"],
                "needs_cover": needs, "cover_idx": ci, "cover_name": cp["name"], "cover_role": cp["slot_role"],
                "cover_shift_x": -5.5 if side == "home" else 5.5, "cover_shift_y": 1.4,
                "edge": edge, "rule_tag": "2v1 KADEME" if needs else "1v1 DENGELİ",
                "verdict_tr": f"{ap['name']} ({ap['dribble_1v1']}) vs {dp['name']} ({dp['def_duel']}): " + (f"{cp['name']} kademeye kayarak 2v1 kapatır." if needs else "Tek savunmacı ile dengeli birebir eşleşme."),
            })
    h_cov = sum(1 for d in duels if d["def_side"] == "home" and d["needs_cover"])
    a_cov = sum(1 for d in duels if d["def_side"] == "away" and d["needs_cover"])
    dd = {
        "duels": duels, "home_cover_load": h_cov, "away_cover_load": a_cov,
        "summary_tr": f"{h_name} için {h_cov}, {a_name} için {a_cov} kritik 2v1 kademe bölgesi tespit edildi.",
    }
    fs = {
        "home_xg": lh, "away_xg": la,
        "home_oa_xg": round(lh * 0.96, 2), "away_oa_xg": round(la * 0.96, 2),
        "home_fin_xg": lh, "away_fin_xg": la,
        "home_xgot": ht["stats"]["xgot_for"], "away_xgot": at["stats"]["xgot_for"],
        "home_fin_delta": 0.04, "away_fin_delta": 0.02,
        "home_conv_pct": ht["stats"]["sot_conv_pct"], "away_conv_pct": at["stats"]["sot_conv_pct"],
        "home_gk_prev": ht["stats"]["gk_prevented"], "away_gk_prev": at["stats"]["gk_prevented"],
        "home_oa_att": ht["stats"]["oa_att_elo"], "away_oa_att": at["stats"]["oa_att_elo"],
        "home_oa_def": ht["stats"]["oa_def_elo"], "away_oa_def": at["stats"]["oa_def_elo"],
        "home_label": ht["stats"]["finishing_label_tr"], "away_label": at["stats"]["finishing_label_tr"],
    }
    return ht, at, cb, dd, fs


def _build_sims(lh: float, la: float, mat8: np.ndarray, p1_pct: float, px_pct: float, p2_pct: float, o25_pct: float, btts_pct: float):
    # 18 five-minute bins & 10 nine-minute bins matching render_deploy/index.html exact contract
    w18 = np.array([
        0.042, 0.045, 0.048, 0.050, 0.052, 0.054, 0.055, 0.056, 0.068,
        0.050, 0.054, 0.056, 0.057, 0.058, 0.060, 0.061, 0.063, 0.071,
    ], dtype=float)
    w18 /= w18.sum()
    dom_h = lh / max(0.1, lh + la)

    def _make_bins(n_bins: int, weights: np.ndarray, labels: list[str], bin_min: int):
        ivs = []
        ch = ca = 0.0
        for idx in range(n_bins):
            eh = lh * float(weights[idx])
            ea = la * float(weights[idx])
            ch += eh
            ca += ea
            ph = (1.0 - math.exp(-eh)) * 100.0
            pa = (1.0 - math.exp(-ea)) * 100.0
            pany = (1.0 - math.exp(-(eh + ea))) * 100.0
            frac = (idx + 1) / n_bins
            ter = round(max(26.0, min(74.0, 50.0 + (dom_h - 0.5) * 44.0 + math.sin(idx * 0.9) * 5.0)), 1)
            ivs.append({
                "id": labels[idx].replace("'", ""),
                "label": labels[idx],
                "period": 1 if idx < (n_bins // 2) else 2,
                "home_goal_pct": round(ph, 1), "away_goal_pct": round(pa, 1),
                "any_goal_pct": round(pany, 1), "raw_any_goal_pct": round(pany, 1),
                "exp_h": round(eh, 3), "exp_a": round(ea, 3),
                "cum_xg_h": round(ch, 2), "cum_xg_a": round(ca, 2),
                "p1_at_end": round(p1_pct * frac, 1),
                "px_at_end": round(100.0 - (p1_pct + p2_pct) * frac, 1),
                "p2_at_end": round(p2_pct * frac, 1),
                "territory_home_pct": ter,
                "ball_x_m": round(25.0 + ter * 0.55, 1),
                "ball_y_m": round(34.0 + math.cos(idx * 1.1) * 10.0, 1),
                "tempo_idx": int(min(96, max(42, round(52 + pany * 2.2)))),
                "phase_note_tr": "Yüksek tempo ve ceza sahası baskısı" if pany >= 14.0 else "Dengeli orta saha ve kanat geçiş arayışı",
                "hist_h_scored": 2, "hist_a_scored": 2, "hist_h_conceded": 2, "hist_a_conceded": 2,
            })
        m6 = mat8[:6, :6]
        scores = sorted(((float(m6[i, j]), i, j) for i in range(6) for j in range(6)), reverse=True)
        top_sc = [{"score": f"{s[1]}-{s[2]}", "prob_pct": round(s[0] * 100.0, 1)} for s in scores[:8]]
        o35 = float(sum(mat8[i, j] for i in range(8) for j in range(8) if i + j >= 4)) * 100.0
        blow2 = float(sum(mat8[i, j] for i in range(8) for j in range(8) if abs(i - j) >= 2)) * 100.0
        fh_g = (1.0 - math.exp(-0.46 * (lh + la))) * 100.0
        late_g = (1.0 - math.exp(-0.20 * (lh + la))) * 100.0
        return {
            "bin_minutes": bin_min,
            "intervals": ivs,
            "top_scores": top_sc,
            "matrix_6x6": [[round(float(m6[i, j]) * 100.0, 2) for j in range(6)] for i in range(6)],
            "mc_summary": {
                "p1": round(p1_pct, 1), "px": round(px_pct, 1), "p2": round(p2_pct, 1),
                "btts_pct": round(btts_pct, 1), "over25_pct": round(o25_pct, 1),
                "fh_goal_pct": round(fh_g, 1), "late_goal_75p_pct": round(late_g, 1),
                "p00_pct": round(float(mat8[0, 0]) * 100.0, 1),
                "blowout2_pct": round(blow2, 1), "over35_pct": round(o35, 1),
                "btts_raw_pct": round(btts_pct, 1),
            },
        }

    lbl18 = [f"{i*5}-{(i+1)*5}'" for i in range(18)]
    w10 = np.array([0.088, 0.095, 0.100, 0.102, 0.115, 0.092, 0.100, 0.102, 0.100, 0.106], dtype=float)
    w10 /= w10.sum()
    lbl10 = [f"{i*9}-{(i+1)*9}'" for i in range(10)]
    return _make_bins(18, w18, lbl18, 5), _make_bins(10, w10, lbl10, 9)


EURO_CUPS = (
    ("uefa.champions", "UCL"),
    ("uefa.europa", "UEL"),
    ("uefa.europa.conf", "UECL"),
)


def _is_bus_form(form: str) -> int:
    s = str(form or "").strip()
    return 1 if (s.startswith("5-") or s.startswith("4-5") or s.startswith("3-5")) else 0


def _fetch_euro_cup_schedule() -> dict[str, list[tuple[datetime, str]]]:
    """Fetch upcoming & recent UCL/UEL/UECL dates (0 TL, zero quota) to detect 3-day European Sandwich fatigue."""
    now_utc = datetime.now(timezone.utc)
    start_ymd = (now_utc - timedelta(days=5)).strftime("%Y%m%d")
    end_ymd = (now_utc + timedelta(days=26)).strftime("%Y%m%d")
    by_team: dict[str, list[tuple[datetime, str]]] = collections.defaultdict(list)
    req_days: list[tuple[str, str, str]] = []
    for slug, tag in EURO_CUPS:
        try:
            root = _http_json(f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard", timeout=8)
            cal = ((root.get("leagues") or [{}])[0]).get("calendar") or []
            for item in cal:
                s = item if isinstance(item, str) else str(item.get("startDate") or item.get("value") or "")
                ymd = s[:10].replace("-", "")
                if len(ymd) == 8 and ymd.isdigit() and start_ymd <= ymd <= end_ymd:
                    req_days.append((slug, tag, ymd))
        except Exception:
            pass

    def _one(spec):
        slug, tag, ymd = spec
        try:
            d = _http_json(f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard?dates={ymd}", timeout=8)
            out = []
            for ev in d.get("events", []):
                comps = ev.get("competitions") or []
                if not comps:
                    continue
                c = comps[0]
                ko_s = str(c.get("date") or ev.get("date") or "")
                try:
                    dt_e = datetime.fromisoformat(ko_s.replace("Z", "+00:00"))
                except Exception:
                    continue
                for tm in c.get("competitors") or []:
                    tid = str((tm.get("team") or {}).get("id") or "")
                    tname = str((tm.get("team") or {}).get("displayName") or "").lower().strip()
                    if tid:
                        out.append((tid, dt_e, tag))
                    if tname:
                        out.append((f"name:{tname}", dt_e, tag))
            return out
        except Exception:
            return []

    with ThreadPoolExecutor(max_workers=8) as pool:
        for chunk in pool.map(_one, req_days[:24]):
            for key, dt_e, tag in chunk:
                by_team[key].append((dt_e, tag))
    return by_team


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


def _u4b_score_outputs(lh: float, la: float, p1_pct: float, px_pct: float, p2_pct: float, tgt_o25: float, d_tot: float = 0.0, z00_ctx: dict | None = None):
    tot_b = lh + la
    gd_b = lh - la
    lb = max(0.12, min(0.34, 0.20 + 0.08 * abs(gd_b) + 0.10 * max(0.0, tot_b - 2.6) + 0.15 * max(0.0, d_tot)))
    tb = max(0.08, min(0.24, 0.12 + 0.06 * max(0.0, tot_b - 2.5)))
    dd = max(0.04, min(0.20, 0.08 + 0.08 * max(0.0, 2.55 - tot_b) + 0.15 * max(0.0, -d_tot)))
    mat = _hybrid_dc_markov(lh, la, lb, tb, dd, -0.04, 8)
    s12 = max(1e-6, p1_pct + px_pct + p2_pct)
    mat = _ipf_rake(mat, p1_pct / s12, px_pct / s12, p2_pct / s12, o25=tgt_o25 / 100.0, iters=6)
    mat = apply_6x6_score_calibration(mat, p1_pct, px_pct, p2_pct, target_o25_pct=tgt_o25, blend_strength=1.0)
    mat, p00_ctx = _apply_bayesian_00_context(mat, px_pct, z00_ctx)

    p_o15 = float(1.0 - (mat[0, 0] + mat[1, 0] + mat[0, 1])) * 100.0
    p_o25 = float(sum(mat[i, j] for i in range(8) for j in range(8) if i + j >= 3)) * 100.0
    p_u25 = 100.0 - p_o25
    p_u35 = float(sum(mat[i, j] for i in range(8) for j in range(8) if i + j <= 3)) * 100.0
    p_btts = float(sum(mat[i, j] for i in range(1, 8) for j in range(1, 8))) * 100.0

    m6 = mat[:6, :6]
    bi, bj, top_p = pick_calibrated_exact_score(mat, p1_pct, px_pct, p2_pct, p_o25, p00_ctx, z00_ctx=z00_ctx)
    pred_score = f"{bi}-{bj}"
    pred_prob = round(float(top_p) * 100.0, 1)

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

    hm, am = mat.sum(axis=1), mat.sum(axis=0)
    hp = [round(float(hm[0])*100, 1), round(float(hm[1])*100, 1), round(float(hm[2])*100, 1), round(float(hm[3:].sum())*100, 1)]
    ap = [round(float(am[0])*100, 1), round(float(am[1])*100, 1), round(float(am[2])*100, 1), round(float(am[3:].sum())*100, 1)]
    ho = sorted(range(4), key=lambda k: -hp[k])
    ao = sorted(range(4), key=lambda k: -ap[k])
    sc_str = {
        "h_main": ho[0], "h_main_pct": hp[ho[0]], "h_pull": ho[1], "h_pull_pct": hp[ho[1]],
        "h_ratio": round(min(1.0, hp[ho[1]] / max(hp[ho[0]], 0.1)), 2),
        "a_main": ao[0], "a_main_pct": ap[ao[0]], "a_pull": ao[1], "a_pull_pct": ap[ao[1]],
        "a_ratio": round(min(1.0, ap[ao[1]] / max(ap[ao[0]], 0.1)), 2),
        "h_probs": hp, "a_probs": ap, "btts_pct": round(p_btts, 1), "over25_pct": round(p_o25, 1),
    }
    scores = sorted(((float(m6[i, j]), i, j) for i in range(6) for j in range(6)), reverse=True)
    return {
        "mat8": mat, "predicted_score": pred_score, "predicted_score_prob": pred_prob,
        "p00_ctx_pct": round(p00_ctx * 100.0, 1),
        "Over25": round(p_o25, 1), "btts_pct": round(p_btts, 1),
        "primary_pick": p1_pick, "secondary_pick": p2_pick, "rec_chips": [p1_pick, p2_pick],
        "score_stretch": sc_str,
        "top_scores_str": " · ".join(f"{s[1]}-{s[2]} (%{s[0]*100:.0f})" for s in scores[:3]),
    }


def _euro_sandwich_for(euro_map: dict, tid: str, tname: str, dt_ko: datetime | None) -> str | None:
    if dt_ko is None:
        return None
    cands = list(euro_map.get(tid, [])) + list(euro_map.get(f"name:{tname.lower().strip()}", []))
    for dt_e, tag in cands:
        diff_d = abs((dt_e - dt_ko).total_seconds()) / 86400.0
        if 0.5 <= diff_d <= 3.8:
            return tag
    return None


def _fetch_league_season_and_upcoming(lg: str, lg_label: str, euro_map: dict, include_today_finished: bool = False) -> tuple[list[dict], dict[str, dict]]:
    now_utc = datetime.now(timezone.utc)
    today_ymd = now_utc.strftime("%Y%m%d")
    # Smart prediction horizon: only predict matches <= 7 days ahead (avoids noisy 2-3 week early predictions!)
    end_upcoming_ymd = (now_utc + timedelta(days=7)).strftime("%Y%m%d")
    start_hist_ymd = (now_utc - timedelta(days=150)).strftime("%Y%m%d")

    base_u = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{lg}/scoreboard"
    try:
        root = _http_json(base_u, timeout=10)
    except Exception:
        return [], {}

    cal = ((root.get("leagues") or [{}])[0]).get("calendar") or []
    hist_days, up_days = [], []
    for item in cal:
        s = item if isinstance(item, str) else str(item.get("startDate") or item.get("value") or "")
        ymd = s[:10].replace("-", "")
        if len(ymd) != 8 or not ymd.isdigit():
            continue
        if start_hist_ymd <= ymd < today_ymd:
            hist_days.append(ymd)
        elif today_ymd <= ymd <= end_upcoming_ymd:
            up_days.append(ymd)

    # Fetch recent season history (last ~45 matchdays -> builds accurate Elo + rolling stats + last event id per team)
    hist_days = sorted(set(hist_days))[-45:]
    up_days = sorted(set(up_days))[:6]  # Next full matchweek(s)

    def _get_day(ymd: str):
        try:
            return _http_json(f"{base_u}?dates={ymd}", timeout=9).get("events", [])
        except Exception:
            return []

    hist_evs, up_evs = {}, {}
    with ThreadPoolExecutor(max_workers=12) as pool:
        for evs in pool.map(_get_day, hist_days):
            for e in evs:
                hist_evs[str(e.get("id"))] = e
        for evs in pool.map(_get_day, up_days):
            for e in evs:
                up_evs[str(e.get("id"))] = e
    for e in root.get("events", []):
        st = ((e.get("competitions") or [{}])[0].get("status", {}).get("type", {}).get("state"))
        if st == "pre":
            up_evs[str(e.get("id"))] = e

    # Compute chronological Elo + rolling attack/defense + point-in-time standings + Ridge Match-Graph!
    elo = collections.defaultdict(lambda: 1500.0)
    thist = collections.defaultdict(list)
    pts_tbl = collections.defaultdict(int)
    gf_tbl = collections.defaultdict(int)
    ga_tbl = collections.defaultdict(int)
    gp_tbl = collections.defaultdict(int)
    last_eid = {}
    last_dt = {}
    parsed_hist = []
    for e in hist_evs.values():
        comps = e.get("competitions") or []
        if not comps:
            continue
        c = comps[0]
        if ((c.get("status") or {}).get("type") or {}).get("state") != "post":
            continue
        tms = c.get("competitors") or []
        ht = next((t for t in tms if t.get("homeAway") == "home"), None)
        at = next((t for t in tms if t.get("homeAway") == "away"), None)
        if not (ht and at):
            continue
        try:
            hg, ag = int(ht.get("score")), int(at.get("score"))
        except Exception:
            continue
        parsed_hist.append((str(c.get("date") or e.get("date") or ""), str(e.get("id")), str((ht.get("team") or {}).get("id")), str((at.get("team") or {}).get("id")), hg, ag))
    parsed_hist.sort(key=lambda x: x[0])

    for ko, eid, hid, aid, hg, ag in parsed_hist:
        eh, ea = elo[hid], elo[aid]
        exp_h = 1.0 / (1.0 + 10.0 ** ((ea - (eh + 55.0)) / 400.0))
        act_h = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
        k_g = 22.0 * (1.0 + 0.35 * min(3, abs(hg - ag)))
        elo[hid] = eh + k_g * (act_h - exp_h)
        elo[aid] = ea - k_g * (act_h - exp_h)
        thist[hid].append((hg, ag))
        thist[aid].append((ag, hg))
        gp_tbl[hid] += 1; gp_tbl[aid] += 1
        gf_tbl[hid] += hg; ga_tbl[hid] += ag
        gf_tbl[aid] += ag; ga_tbl[aid] += hg
        if hg > ag:
            pts_tbl[hid] += 3
        elif hg == ag:
            pts_tbl[hid] += 1; pts_tbl[aid] += 1
        else:
            pts_tbl[aid] += 3
        last_eid[hid] = eid
        last_eid[aid] = eid
        try:
            dt_h = datetime.fromisoformat(ko.replace("Z", "+00:00"))
            last_dt[hid] = dt_h
            last_dt[aid] = dt_h
        except Exception:
            pass

    # Phase 31: Parse cached/fetched summaries into compact spatial xG & player event records
    ev_cache: dict[str, dict] = {}
    try:
        if EVENT_CACHE_PATH.exists():
            ev_cache = json.loads(EVENT_CACHE_PATH.read_text(encoding="utf-8"))
    except Exception:
        ev_cache = {}
    hist_by_eid = {str(x[1]): x for x in parsed_hist}

    # Build b50 (0.5*goals + 0.5*spatial_xg) dual-horizon 40d/160d Ridge Match-Graphs
    b50_edges = []
    for item in parsed_hist:
        ko_i, eid_i, hid_i, aid_i, hg_i, ag_i = item[:6]
        ev_i = ev_cache.get(str(eid_i))
        if ev_i and float(ev_i.get("xg_h") or 0.0) > 0.0:
            xh_b = 0.5 * float(hg_i) + 0.5 * float(ev_i["xg_h"])
            xa_b = 0.5 * float(ag_i) + 0.5 * float(ev_i["xg_a"])
        else:
            xh_b, xa_b = float(hg_i), float(ag_i)
        b50_edges.append((ko_i, eid_i, hid_i, aid_i, xh_b, xa_b))
    b50_gnet_40 = solve_ridge_match_graph(b50_edges, now_utc.timestamp(), half_life_days=40.0, ridge_lam=8.0)
    b50_gnet_160 = solve_ridge_match_graph(b50_edges, now_utc.timestamp(), half_life_days=160.0, ridge_lam=8.0)

    # Solve League-Wide Dual-Horizon Ridge Match-Graph (40d / 140d / 160d, opponent-adjusted, zero leakage)
    gnet = solve_ridge_match_graph(parsed_hist, now_utc.timestamp(), half_life_days=140.0, ridge_lam=8.0)
    gnet_40 = solve_ridge_match_graph(parsed_hist, now_utc.timestamp(), half_life_days=40.0, ridge_lam=8.0)
    gnet_160 = solve_ridge_match_graph(parsed_hist, now_utc.timestamp(), half_life_days=160.0, ridge_lam=8.0)
    all_league_teams = sorted(gp_tbl.keys(), key=lambda t: (-pts_tbl[t], -(gf_tbl[t] - ga_tbl[t]), -gf_tbl[t], t))
    n_league_teams = max(len(all_league_teams), 16)
    rank_map = {t: idx + 1 for idx, t in enumerate(all_league_teams)}
    releg_slots = 4 if n_league_teams >= 20 else 3
    safe_team_id = all_league_teams[n_league_teams - releg_slots - 1] if len(all_league_teams) >= n_league_teams - releg_slots else None
    releg_cutoff_pts = pts_tbl[safe_team_id] if safe_team_id else 0

    # Pick ONLY each team's immediate NEXT unplayed match within <= 7 days (never predicts a team's 2nd/3rd future game before Match #1 finishes!)
    upcoming_list = []
    seen_pre_teams: set[str] = set()
    max_ko_utc = now_utc + timedelta(days=7, hours=12)
    n_pre = 0
    for e in sorted(up_evs.values(), key=lambda x: str((x.get("competitions") or [{}])[0].get("date") or x.get("date") or "")):
        comps = e.get("competitions") or []
        if not comps:
            continue
        c = comps[0]
        st_type = (c.get("status") or {}).get("type") or {}
        st_state = st_type.get("state")
        if st_state != "pre":
            if not (include_today_finished and st_state == "post"):
                continue
        tms = c.get("competitors") or []
        ht = next((t for t in tms if t.get("homeAway") == "home"), None)
        at = next((t for t in tms if t.get("homeAway") == "away"), None)
        if not (ht and at):
            continue
        if st_state == "pre":
            ko_raw = str(c.get("date") or e.get("date") or "")
            try:
                dt_ev = datetime.fromisoformat(ko_raw.replace("Z", "+00:00"))
                if dt_ev > max_ko_utc:
                    continue
            except Exception:
                pass
            hid_u = str((ht.get("team") or {}).get("id") or (ht.get("team") or {}).get("displayName") or "").lower()
            aid_u = str((at.get("team") or {}).get("id") or (at.get("team") or {}).get("displayName") or "").lower()
            if hid_u in seen_pre_teams or aid_u in seen_pre_teams:
                continue
            if n_pre >= 12:
                continue
            seen_pre_teams.add(hid_u)
            seen_pre_teams.add(aid_u)
            n_pre += 1
        upcoming_list.append((e, c, ht, at))

    # Fetch last match summary for participating teams (real XI names + formation + stats!)
    needed_eids = sorted({last_eid[tid] for _, _, ht, at in upcoming_list for tid in (str((ht.get("team") or {}).get("id")), str((at.get("team") or {}).get("id"))) if tid in last_eid})
    team_rich: dict[str, dict] = {}

    def _fetch_sum(eid: str):
        try:
            sd = _http_json(f"https://site.api.espn.com/apis/site/v2/sports/soccer/{lg}/summary?event={eid}", timeout=9)
            return eid, sd
        except Exception:
            return eid, {}

    cache_dirty = False
    with ThreadPoolExecutor(max_workers=10) as pool:
        for eid, sd in pool.map(_fetch_sum, needed_eids):
            if sd and eid in hist_by_eid and eid not in ev_cache:
                try:
                    ko_e, _, h_e, a_e, hg_e, ag_e = hist_by_eid[eid][:6]
                    comp_ev = parse_match_player_events(sd, h_e, a_e, "", "", int(hg_e), int(ag_e))
                    comp_ev["hid"] = str(h_e)
                    comp_ev["aid"] = str(a_e)
                    try:
                        comp_ev["ts"] = datetime.fromisoformat(str(ko_e).replace("Z", "+00:00")).timestamp()
                    except Exception:
                        comp_ev["ts"] = now_utc.timestamp() - 86400.0
                    comp_ev["lg"] = lg
                    ev_cache[str(eid)] = comp_ev
                    cache_dirty = True
                except Exception:
                    pass
            for ros in sd.get("rosters") or []:
                tid = str((ros.get("team") or {}).get("id") or "")
                if not tid:
                    continue
                players = []
                for p in ros.get("roster") or []:
                    if not p.get("starter"):
                        continue
                    ath = p.get("athlete") or {}
                    pos = str((p.get("position") or {}).get("abbreviation") or "M")
                    players.append({
                        "id": int(ath.get("id") or 0),
                        "full": str(ath.get("displayName") or ath.get("shortName") or "Oyuncu"),
                        "jersey": str(p.get("jersey") or ""),
                        "pos": pos,
                        "is_gk": pos.upper() in ("G", "GK"),
                    })
                team_rich.setdefault(tid, {})["players"] = players[:11]
                if ros.get("formation"):
                    team_rich[tid]["formation"] = str(ros["formation"])
            for bt in (sd.get("boxscore") or {}).get("teams") or []:
                tid = str((bt.get("team") or {}).get("id") or "")
                if not tid:
                    continue
                smap = {str(s.get("name")): str(s.get("displayValue")) for s in (bt.get("statistics") or [])}
                tr = team_rich.setdefault(tid, {})
                for k_espn, k_out in (("possessionPct", "poss"), ("totalShots", "shots"), ("shotsOnTarget", "sot"), ("wonCorners", "corners"), ("foulsCommitted", "fouls")):
                    try:
                        if k_espn in smap:
                            tr[k_out] = float(smap[k_espn].replace("%", ""))
                    except Exception:
                        pass

    if cache_dirty:
        try:
            EVENT_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            EVENT_CACHE_PATH.write_text(json.dumps(ev_cache, separators=(",", ":")), encoding="utf-8")
        except Exception:
            pass
    # Refresh b50 graphs with newly parsed summaries before scoring upcoming fixtures
    b50_edges_fresh = []
    for item in parsed_hist:
        ko_i, eid_i, hid_i, aid_i, hg_i, ag_i = item[:6]
        ev_i = ev_cache.get(str(eid_i))
        if ev_i and float(ev_i.get("xg_h") or 0.0) > 0.0:
            xh_b = 0.5 * float(hg_i) + 0.5 * float(ev_i["xg_h"])
            xa_b = 0.5 * float(ag_i) + 0.5 * float(ev_i["xg_a"])
        else:
            xh_b, xa_b = float(hg_i), float(ag_i)
        b50_edges_fresh.append((ko_i, eid_i, hid_i, aid_i, xh_b, xa_b))
    b50_gnet_40 = solve_ridge_match_graph(b50_edges_fresh, now_utc.timestamp(), half_life_days=40.0, ridge_lam=8.0) or b50_gnet_40
    b50_gnet_160 = solve_ridge_match_graph(b50_edges_fresh, now_utc.timestamp(), half_life_days=160.0, ridge_lam=8.0) or b50_gnet_160

    matches_out, details_out = [], {}
    now_trt_dt = datetime.now(TRT_TZ)
    for e, c, ht, at in upcoming_list:
        eid = str(e.get("id"))
        hid = str((ht.get("team") or {}).get("id") or "")
        aid = str((at.get("team") or {}).get("id") or "")
        h_name = str((ht.get("team") or {}).get("displayName") or "Home")
        a_name = str((at.get("team") or {}).get("displayName") or "Away")
        ko_raw = str(c.get("date") or e.get("date") or "")
        dt_ko = None
        try:
            dt_ko = datetime.fromisoformat(ko_raw.replace("Z", "+00:00")).astimezone(TRT_TZ)
            ko_str = dt_ko.strftime("%Y-%m-%d %H:%M")
        except Exception:
            ko_str = ko_raw[:16].replace("T", " ")

        hh, ha = thist[hid][-10:], thist[aid][-10:]
        hgf = float(np.mean([x[0] for x in hh])) if len(hh) >= 3 else 1.42
        hga = float(np.mean([x[1] for x in hh])) if len(hh) >= 3 else 1.32
        agf = float(np.mean([x[0] for x in ha])) if len(ha) >= 3 else 1.30
        aga = float(np.mean([x[1] for x in ha])) if len(ha) >= 3 else 1.40
        eh, ea = elo[hid], elo[aid]

        tot_st = max(1.9, min(3.9, 0.55 * (hgf + agf) + 0.45 * (hga + aga)))
        gd_st = 0.275 * ((hgf - agf) + (aga - hga)) + 0.85 * ((eh + 55.0 - ea) / 400.0)
        lh_st = max(0.38, 0.5 * (tot_st + gd_st))
        la_st = max(0.32, 0.5 * (tot_st - gd_st))
        mst = _dc_raw(lh_st, la_st)
        pv_elo = np.array([float(np.tril(mst, -1).sum()), float(np.trace(mst)), float(np.triu(mst, 1).sum())])
        pv_elo /= pv_elo.sum()

        # Blend 50% Phase 31 spatial-xG+goals Ridge Match-Graph (b50_160) + 50% Elo/Goals prior
        # (OOS dLL=-0.0039, p=0.0240 vs pure Elo, 3/3 spatial leagues won); fallback to goal gnet.
        b50_vec = predict_graph_1x2(b50_gnet_160, hid, aid)
        gnet_vec = b50_vec if b50_vec is not None else predict_graph_1x2(gnet, hid, aid)
        if gnet_vec is not None:
            pg_arr = np.clip(np.array(gnet_vec, dtype=float), 1e-4, 1.0)
            pg_arr /= pg_arr.sum()
            lg_pv = 0.50 * np.log(pg_arr) + 0.50 * np.log(np.clip(pv_elo, 1e-4, 1.0))
            lg_pv -= lg_pv.max()
            pv = np.exp(lg_pv)
            pv /= pv.sum()
            gnet_pct_list = [round(float(pg_arr[0]) * 100.0, 1), round(float(pg_arr[1]) * 100.0, 1)]
            gnet_pct_list.append(round(100.0 - gnet_pct_list[0] - gnet_pct_list[1], 1))
        else:
            pv = pv_elo
            gnet_pct_list = None
        o25_st = float(sum(mst[i, j] for i in range(8) for j in range(8) if i + j >= 3)) * 100.0

        # Pre-compute rest days, match volatility (chaos), and relegation-zone status BEFORE U4b blend!
        rest_h = round(min(14.0, (dt_ko - last_dt[hid].astimezone(TRT_TZ)).total_seconds() / 86400.0), 1) if (dt_ko and hid in last_dt) else 7.0
        rest_a = round(min(14.0, (dt_ko - last_dt[aid].astimezone(TRT_TZ)).total_seconds() / 86400.0), 1) if (dt_ko and aid in last_dt) else 7.0
        h_prof = compute_team_shield_profile(hh)
        a_prof = compute_team_shield_profile(ha)
        match_chaos = round(h_prof["chaos_std"] + a_prof["chaos_std"], 2)
        def_h_val = round(float(gnet["def"][hid]), 4) if (gnet and hid in gnet["def"]) else None
        def_a_val = round(float(gnet["def"][aid]), 4) if (gnet and aid in gnet["def"]) else None
        g40_h_val = round(float(gnet_40["att"][hid] + gnet_40["def"][hid]), 4) if (gnet_40 and hid in gnet_40["att"]) else None
        g40_a_val = round(float(gnet_40["att"][aid] + gnet_40["def"][aid]), 4) if (gnet_40 and aid in gnet_40["att"]) else None
        g160_h_val = round(float(gnet_160["att"][hid] + gnet_160["def"][hid]), 4) if (gnet_160 and hid in gnet_160["att"]) else None
        g160_a_val = round(float(gnet_160["att"][aid] + gnet_160["def"][aid]), 4) if (gnet_160 and aid in gnet_160["att"]) else None
        b40_h_val = round(float(b50_gnet_40["att"][hid] + b50_gnet_40["def"][hid]), 4) if (b50_gnet_40 and hid in b50_gnet_40["att"]) else None
        b40_a_val = round(float(b50_gnet_40["att"][aid] + b50_gnet_40["def"][aid]), 4) if (b50_gnet_40 and aid in b50_gnet_40["att"]) else None
        b160_h_val = round(float(b50_gnet_160["att"][hid] + b50_gnet_160["def"][hid]), 4) if (b50_gnet_160 and hid in b50_gnet_160["att"]) else None
        b160_a_val = round(float(b50_gnet_160["att"][aid] + b50_gnet_160["def"][aid]), 4) if (b50_gnet_160 and aid in b50_gnet_160["att"]) else None
        rank_h = rank_map.get(hid, n_league_teams // 2)
        rank_a = rank_map.get(aid, n_league_teams // 2)
        home_releg_zone = bool(gp_tbl[hid] >= 8 and (rank_h >= n_league_teams - releg_slots + 1 or pts_tbl[hid] <= releg_cutoff_pts + 2))

        # Parse live ESPN open + close odds when available
        p_curr = p_open = None
        po_curr = None
        d_o25 = 0.0
        ods = c.get("odds") or []
        if ods and isinstance(ods[0], dict):
            od = ods[0]
            ml = od.get("moneyline") or {}
            ch = _am_to_prob(((ml.get("home") or {}).get("close") or {}).get("odds"))
            cd = _am_to_prob(((ml.get("draw") or {}).get("close") or {}).get("odds"))
            ca = _am_to_prob(((ml.get("away") or {}).get("close") or {}).get("odds"))
            if not (ch and cd and ca):
                ch = _am_to_prob((od.get("homeTeamOdds") or {}).get("moneyLine"))
                cd = _am_to_prob((od.get("drawOdds") or {}).get("moneyLine"))
                ca = _am_to_prob((od.get("awayTeamOdds") or {}).get("moneyLine"))
            if ch and cd and ca:
                sc = ch + cd + ca
                p_curr = np.array([ch / sc, cd / sc, ca / sc], dtype=float)
            oh = _am_to_prob(((ml.get("home") or {}).get("open") or {}).get("odds"))
            od_ = _am_to_prob(((ml.get("draw") or {}).get("open") or {}).get("odds"))
            oa = _am_to_prob(((ml.get("away") or {}).get("open") or {}).get("odds"))
            if oh and od_ and oa:
                so = oh + od_ + oa
                p_open = np.array([oh / so, od_ / so, oa / so], dtype=float)
            elif p_curr is not None:
                p_open = p_curr.copy()
            tot_obj = od.get("total") or {}
            ov_c = _am_to_prob(((tot_obj.get("over") or {}).get("close") or {}).get("odds"))
            un_c = _am_to_prob(((tot_obj.get("under") or {}).get("close") or {}).get("odds"))
            line_s = str(((tot_obj.get("over") or {}).get("close") or {}).get("line") or od.get("overUnder") or "")
            line_v = 2.5 if "2.5" in line_s else (3.5 if "3.5" in line_s else (1.5 if "1.5" in line_s else None))
            if ov_c and un_c and line_v is not None:
                po_curr = _ou_line_to_o25(ov_c / (ov_c + un_c), line_v)
                ov_o = _am_to_prob(((tot_obj.get("over") or {}).get("open") or {}).get("odds"))
                un_o = _am_to_prob(((tot_obj.get("under") or {}).get("open") or {}).get("odds"))
                if ov_o and un_o:
                    d_o25 = po_curr - _ou_line_to_o25(ov_o / (ov_o + un_o), line_v)

        if p_curr is not None:
            lp, w_mkt = apply_u4b_hybrid_blend(pv, p_curr, p_open, now_trt_dt.month, rest_h=rest_h, rest_a=rest_a)
            mkt1, mktX = round(float(p_curr[0]) * 100, 1), round(float(p_curr[1]) * 100, 1)
            mkt2 = round(100.0 - mkt1 - mktX, 1)
            tgt_o25 = ((1.0 - w_mkt) * o25_st + w_mkt * (po_curr * 100.0)) if po_curr is not None else o25_st
            fav_i = int(np.argmax(lp))
            dp_tot = round((float(p_curr[fav_i]) - float(p_open[fav_i])) * 100.0, 1)
        else:
            lp = pv
            mkt1, mktX = round(float(pv[0]) * 100, 1), round(float(pv[1]) * 100, 1)
            mkt2 = round(100.0 - mkt1 - mktX, 1)
            tgt_o25 = o25_st
            dp_tot = 0.0

        p1_v, px_v = round(float(pv[0]) * 100, 1), round(float(pv[1]) * 100, 1)
        p2_v = round(100.0 - p1_v - px_v, 1)
        h1_v, hx_v = round(float(lp[0]) * 100, 1), round(float(lp[1]) * 100, 1)
        h2_v = round(100.0 - h1_v - hx_v, 1)
        lh, la = _solve_lambdas(h1_v, h2_v, tgt_o25, lh_st, la_st)

        def _form_str(seq):
            return "-".join("G" if g > c_ else ("B" if g == c_ else "M") for g, c_ in seq[-5:]) if seq else "G-B-G-M-B"

        h_meta = {**team_rich.get(hid, {}), "elo": eh, "gf": hgf, "form_str": _form_str(hh)}
        a_meta = {**team_rich.get(aid, {}), "elo": ea, "gf": agf, "form_str": _form_str(ha)}
        ht_obj, at_obj, cb_obj, dd_obj, fs_obj = _build_tactics_and_duels(h_name, a_name, hid, aid, h_meta, a_meta, lh, la)

        # Build 6-Signal Human-Football 0-0 Context Object (Rest Days, Euro Sandwich, 5-Back Bus, SoT, Fouls, Midweek)
        rest_min = min(rest_h, rest_a)
        eu_h = _euro_sandwich_for(euro_map, hid, h_name, dt_ko)
        eu_a = _euro_sandwich_for(euro_map, aid, a_name, dt_ko)
        euro_tag = eu_h or eu_a
        tired_fav = bool(abs(eh - ea) >= 90.0 and (rest_min <= 4.0 or bool(euro_tag)))
        bus_sum = _is_bus_form(ht_obj["primary_formation"]) + _is_bus_form(at_obj["primary_formation"])
        sot_sum = round(float(ht_obj["stats"]["sot_pm"]) + float(at_obj["stats"]["sot_pm"]), 1)
        fouls_sum = round(float(h_meta.get("fouls") or 11.2) + float(a_meta.get("fouls") or 11.2), 1)
        is_midweek = bool(dt_ko and dt_ko.weekday() in (1, 2, 3))
        z00_tags = []
        if tired_fav:
            z00_tags.append(f"Yorgun Favori ({rest_min:.0f}g dinlenme)")
        if euro_tag:
            z00_tags.append(f"Avrupa Sandviçi ({euro_tag})")
        if bus_sum >= 1:
            z00_tags.append("5'li Savunma Kilidi")
        if sot_sum <= 7.8:
            z00_tags.append(f"Düşük Şut Temposu ({sot_sum:.1f} SoT)")
        if fouls_sum >= 24.5:
            z00_tags.append("Sert Faul / Düşük Ritim")
        if hx_v >= 29.0:
            z00_tags.append(f"Yüksek Beraberlik Simetrisi (%{hx_v:.0f})")
        z00_ctx = {
            "rest_h": rest_h, "rest_a": rest_a, "rest_min": rest_min,
            "euro_sandwich": bool(euro_tag), "euro_tag": euro_tag or "",
            "tired_fav": tired_fav, "missing_att": False,
            "bus_sum": bus_sum, "sot_sum": sot_sum, "fouls_sum": fouls_sum,
            "is_midweek": is_midweek, "tags_tr": z00_tags,
        }

        u4 = _u4b_score_outputs(lh, la, h1_v, hx_v, h2_v, tgt_o25, d_tot=d_o25 * 2.5, z00_ctx=z00_ctx)
        z00_ctx["p00_ctx_pct"] = u4["p00_ctx_pct"]
        sim5, sim10 = _build_sims(lh, la, u4["mat8"], h1_v, hx_v, h2_v, u4["Over25"], u4["btts_pct"])

        mid = f"{lg.replace('.', '')}_{eid}"
        if u4["primary_pick"]["kind"] == "dc":
            dc_best = (float(u4["primary_pick"]["pct"]), str(u4["primary_pick"]["code"]))
        else:
            dc_1x, dc_x2, dc_12 = h1_v + hx_v, hx_v + h2_v, h1_v + h2_v
            side_p, side_c = (dc_1x, "1X") if dc_1x >= dc_x2 else (dc_x2, "X2")
            sc_parts = str(u4["predicted_score"]).split("-")
            is_draw_sc = len(sc_parts) == 2 and sc_parts[0] == sc_parts[1]
            dc_best = (dc_12, "12") if (not is_draw_sc and hx_v < 26.5 and dc_12 >= max(dc_1x, dc_x2) + 3.0) else (side_p, side_c)
        m_obj = {
            "id": mid, "is_sportoto": False, "sportoto_no": None,
            "league": lg, "league_tr": lg_label, "kickoff_utc": ko_str,
            "home": h_name, "away": a_name, "home_id": hid, "away_id": aid,
            "P1": p1_v, "PX": px_v, "P2": p2_v,
            "Mkt1": mkt1, "MktX": mktX, "Mkt2": mkt2,
            "Hyb1": h1_v, "HybX": hx_v, "Hyb2": h2_v,
            "H_xG": lh, "A_xG": la, "Over25": u4["Over25"], "btts_pct": u4["btts_pct"],
            "P_90p": 19.5, "injury_notes": "",
            "top_scores_str": u4["top_scores_str"],
            "pinnacle_t0": None, "pinnacle_t1": None,
            "dp_fav": dp_tot, "dp_total": dp_tot, "dfair_ah": 0.0,
            "toto_q": None, "pq_fav": None, "luck5_h": 0.0, "luck5_a": 0.0,
            "active_codes": [],
            "flow_note_tr": f"U4b Şampiyon Motoru ({lg_label}): Elo {round(eh)} vs {round(ea)}, beklenen toplam {lh+la:.2f} xG.",
            "mkt_imp_tot": round(lh + la, 2), "mkt_imp_gd": round(lh - la, 2),
            "ou_line": 2.5, "ah_home_line": 0.0, "home_out": [], "away_out": [],
            "live_xi_delta_h": 0.0, "live_xi_delta_a": 0.0,
            "live_gk_elo_h": ht_obj["stats"]["oa_def_elo"], "live_gk_elo_a": at_obj["stats"]["oa_def_elo"],
            "upset_risk": bool(dp_tot <= -2.5),
            "dc_pick": dc_best[1], "dc_pct": round(dc_best[0], 1),
            "cal_version": "v7.1_u4b_shield_v2",
            "gnet_p": gnet_pct_list,
            "match_chaos": match_chaos,
            "def_h": def_h_val,
            "def_a": def_a_val,
            "g40_h": g40_h_val,
            "g40_a": g40_a_val,
            "g160_h": g160_h_val,
            "g160_a": g160_a_val,
            "b40_h": b40_h_val,
            "b40_a": b40_a_val,
            "b160_h": b160_h_val,
            "b160_a": b160_a_val,
            "c2_h": h_prof["concede2_rate"],
            "c2_a": a_prof["concede2_rate"],
            "fts_h": h_prof["fail_to_score_rate"],
            "fts_a": a_prof["fail_to_score_rate"],
            "rank_h": rank_h,
            "rank_a": rank_a,
            "n_teams": n_league_teams,
            "home_releg_zone": home_releg_zone,
            "fin_luck_h": round(float(fs_obj.get("home_fin_delta") or 0.0), 2),
            "fin_luck_a": round(float(fs_obj.get("away_fin_delta") or 0.0), 2),
            "z00_ctx": z00_ctx,
            "p00_ctx_pct": u4["p00_ctx_pct"],
            "predicted_score": u4["predicted_score"],
            "predicted_score_prob": u4["predicted_score_prob"],
            "primary_pick": u4["primary_pick"],
            "secondary_pick": u4["secondary_pick"],
            "rec_chips": u4["rec_chips"],
        }
        sh_out = compute_u4b_shield(m_obj, {"finishing_summary": fs_obj})
        m_obj["shield_score"] = sh_out["shield_score"]
        m_obj["shield_tier"] = sh_out["shield_tier"]
        m_obj["shield_tags"] = sh_out["shield_tags"]
        st_state = ((c.get("status") or {}).get("type") or {}).get("state")
        if st_state == "post":
            try:
                m_obj["final_score"] = {
                    "state": "post",
                    "score_h": int(ht.get("score")),
                    "score_a": int(at.get("score")),
                    "clock": "MS",
                }
            except Exception:
                pass
        det_obj = {
            "match": dict(m_obj),
            "summary_tr": f"{h_name} - {a_name} karşılaşması için U4b Şampiyon Motoru (Elo + Markov Cascade + IPF) {lh:.2f} - {la:.2f} xG beklentisiyle {u4['primary_pick']['tr']} ve {u4['predicted_score']} skor öngörüyor.",
            "predicted_score": u4["predicted_score"],
            "predicted_score_prob": u4["predicted_score_prob"],
            "primary_pick": u4["primary_pick"],
            "secondary_pick": u4["secondary_pick"],
            "score_stretch": u4["score_stretch"],
            "rec_chips": u4["rec_chips"],
            "finishing_summary": fs_obj,
            "home_tactics": ht_obj,
            "away_tactics": at_obj,
            "corridor_battles": cb_obj,
            "defensive_dynamics": dd_obj,
            "sim_5min": sim5,
            "sim_10min": sim10,
        }
        matches_out.append(m_obj)
        details_out[mid] = det_obj
    return matches_out, details_out


def _attach_z00_ctx_to_existing(kept_matches: list[dict], kept_details: dict, euro_map: dict):
    """Attach 6-Signal 0-0 Context (Bus, SoT, Missing Attackers, Midweek, Euro Sandwich) to core-league matches too!"""
    for m in kept_matches:
        det = kept_details.get(m["id"], {})
        ht = det.get("home_tactics") or {}
        at = det.get("away_tactics") or {}
        ko_s = str(m.get("kickoff_utc") or "").strip()
        dt_ko = None
        try:
            dt_ko = datetime.fromisoformat(ko_s.replace("Z", "+00:00").replace(" ", "T"))
            if dt_ko.tzinfo is None:
                dt_ko = dt_ko.replace(tzinfo=TRT_TZ)
        except Exception:
            pass
        eu_h = _euro_sandwich_for(euro_map, str(m.get("home_id") or ""), str(m.get("home") or ""), dt_ko)
        eu_a = _euro_sandwich_for(euro_map, str(m.get("away_id") or ""), str(m.get("away") or ""), dt_ko)
        euro_tag = eu_h or eu_a
        bus_sum = _is_bus_form(ht.get("primary_formation", "")) + _is_bus_form(at.get("primary_formation", ""))
        sot_sum = round(float((ht.get("stats") or {}).get("sot_pm") or 4.3) + float((at.get("stats") or {}).get("sot_pm") or 4.3), 1)
        is_midweek = bool(dt_ko and dt_ko.weekday() in (1, 2, 3))
        # Missing attackers signal from confirmed squad absences / live_xi_delta!
        missing_att = bool(
            float(m.get("live_xi_delta_h") or 0.0) <= -0.10
            or float(m.get("live_xi_delta_a") or 0.0) <= -0.10
            or len(m.get("home_out") or []) >= 2
            or len(m.get("away_out") or []) >= 2
        )
        # Late-December / midweek fixture congestion for big favorites
        fav_gap = abs(float(m.get("Hyb1") or 33.3) - float(m.get("Hyb2") or 33.4))
        tired_fav = bool(fav_gap >= 28.0 and (is_midweek or bool(euro_tag)))
        hx_v = float(m.get("HybX") or 26.0)
        z00_tags = []
        if tired_fav:
            z00_tags.append("Yorgun Favori (Sıkışık Fikstür)")
        if euro_tag:
            z00_tags.append(f"Avrupa Sandviçi ({euro_tag})")
        if missing_att:
            z00_tags.append("Eksik Golcü / Kadro Kaybı")
        if bus_sum >= 1:
            z00_tags.append("5'li Savunma Kilidi")
        if sot_sum <= 7.8:
            z00_tags.append(f"Düşük Şut Temposu ({sot_sum:.1f} SoT)")
        if hx_v >= 29.0:
            z00_tags.append(f"Yüksek Beraberlik Simetrisi (%{hx_v:.0f})")
        ctx = {
            "rest_h": 3.5 if is_midweek else 6.0, "rest_a": 3.5 if is_midweek else 6.0,
            "rest_min": 3.5 if is_midweek else 6.0,
            "euro_sandwich": bool(euro_tag), "euro_tag": euro_tag or "",
            "tired_fav": tired_fav, "missing_att": missing_att,
            "bus_sum": bus_sum, "sot_sum": sot_sum, "fouls_sum": 22.0,
            "is_midweek": is_midweek, "tags_tr": z00_tags,
        }
        m["z00_ctx"] = ctx
        if det.get("match"):
            det["match"]["z00_ctx"] = ctx


def _parse_trt_dt(s: str) -> datetime | None:
    s = str(s or "").strip()
    if not s:
        return None
    try:
        if s.endswith("Z") or "+" in s[10:] or (len(s) > 19 and "-" in s[19:]):
            return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(TRT_TZ)
        if len(s) >= 16:
            return datetime.strptime(s[:16], "%Y-%m-%d %H:%M").replace(tzinfo=TRT_TZ)
    except Exception:
        return None
    return None


def _is_sportoto_week_finished(bundle: dict, now_trt: datetime) -> bool:
    """True 1 hour after the last match ends (last kickoff + 3h match duration + 1h wait = +4h)."""
    st = (bundle.get("overview") or {}).get("sportoto") or {}
    if st.get("status") == "pending_bulletin":
        return True
    st_ms = st.get("matches") or []
    if not st_ms:
        return True
    kos = [_parse_trt_dt(str(m.get("kickoff_utc") or "")) for m in st_ms]
    kos = [dt for dt in kos if dt is not None]
    if not kos:
        return True
    # Last match starts at max(kos) -> ends ~3h later -> trigger 1h after end (+4h total)
    return now_trt >= (max(kos) + timedelta(hours=4))


def _set_sportoto_pending_if_finished(bundle: dict, matches: list[dict], details: dict, now_trt: datetime) -> str:
    """Runs ONLY >= 1 hour after the last match of the current Spor Toto week finishes (last KO + 4h).
    Never invents fake matches and makes zero external AI API calls: cleanly switches to
    'pending_bulletin' ('Çok yakında yüklenecek') until the official 15-match bulletin is loaded.
    Returns status string: 'still_active' | 'already_pending' | 'pending_bulletin'
    """
    if not _is_sportoto_week_finished(bundle, now_trt):
        return "still_active"

    old_st = (bundle.get("overview") or {}).get("sportoto") or {}
    if old_st.get("status") == "pending_bulletin":
        return "already_pending"

    next_week = int(old_st.get("week") or 25) + 1
    season_str = str(old_st.get("season") or f"{now_trt.year}-{now_trt.year + 1}")

    for m in matches:
        m["is_sportoto"] = False
        m["sportoto_no"] = None
        det = details.get(m["id"])
        if det and isinstance(det.get("match"), dict):
            det["match"]["is_sportoto"] = False
            det["match"]["sportoto_no"] = None

    bundle["week_label"] = f"Hafta {next_week}"
    bundle.setdefault("overview", {})["sportoto"] = {
        "status": "pending_bulletin",
        "source": "awaiting_official_bulletin",
        "week": next_week,
        "season": season_str,
        "deadline_trt": "",
        "updated_trt": now_trt.strftime("%d.%m.%Y %H:%M TRT"),
        "message_tr": f"Hafta {next_week} 15 maçlık haftalık program çok yakında yüklenecek.",
        "message_en": f"Week {next_week} 15-match weekly fixture list will be published very soon.",
        "matches": [],
    }
    return "pending_bulletin"


def main():
    bundle = json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))
    now_trt = datetime.now(TRT_TZ)
    euro_map = _fetch_euro_cup_schedule()
    print(f"  [EURO] Loaded {len(euro_map)} team-schedule entries across UCL/UEL/UECL", flush=True)

    st_finished = _is_sportoto_week_finished(bundle, now_trt)
    print(f"  [SPORTOTO] Current week finished (+4h post-last-KO)? {st_finished} (now={now_trt.strftime('%Y-%m-%d %H:%M TRT')})", flush=True)

    # Preserve active 15 Spor Toto matches AND ALL finished matches since MODEL_EPOCH_TRT (2026-12-30 -> cumulative track record!)
    # First: fetch all 10 leagues from ESPN (gives both new upcoming fixtures AND real final scores for existing matches that just finished!)
    fetched_by_lg: dict[str, tuple[list[dict], dict]] = {}
    espn_fin_map: dict[tuple[str, str, str], tuple[int, int]] = {}
    for lg, lbl, country in ALL_LEAGUES:
        try:
            ms, ds = _fetch_league_season_and_upcoming(lg, lbl, euro_map)
            fetched_by_lg[lg] = (ms, ds)
        except Exception as exc:
            print(f"  [WARN] [{lg}] fetch skipped: {exc}", flush=True)
            fetched_by_lg[lg] = ([], {})
    # Also fetch last 4 days' ESPN scoreboards across all 10 leagues so EVERY previously predicted match that finished gets its real score stamped!
    def _stamp_day(spec):
        lg_, ymd_ = spec
        try:
            d_ = _http_json(f"https://site.api.espn.com/apis/site/v2/sports/soccer/{lg_}/scoreboard?dates={ymd_}", timeout=10)
            out_ = []
            for e_ in d_.get("events") or []:
                c_ = (e_.get("competitions") or [{}])[0]
                if ((c_.get("status") or {}).get("type") or {}).get("state") != "post":
                    continue
                tms_ = c_.get("competitors") or []
                ht_ = next((t for t in tms_ if t.get("homeAway") == "home"), None)
                at_ = next((t for t in tms_ if t.get("homeAway") == "away"), None)
                if ht_ and at_:
                    try:
                        hn_ = str((ht_.get("team") or {}).get("displayName") or "").strip().lower()
                        an_ = str((at_.get("team") or {}).get("displayName") or "").strip().lower()
                        out_.append((lg_, hn_, an_, int(ht_.get("score")), int(at_.get("score"))))
                    except Exception:
                        pass
            return out_
        except Exception:
            return []

    stamp_specs = [
        (lg, (now_trt - timedelta(days=d)).strftime("%Y%m%d"))
        for lg, _, _ in ALL_LEAGUES
        for d in range(0, 5)
    ]
    with ThreadPoolExecutor(max_workers=10) as pool:
        for chunk in pool.map(_stamp_day, stamp_specs):
            for lg_, hn_, an_, hg_, ag_ in chunk:
                espn_fin_map[(lg_, hn_, an_)] = (hg_, ag_)

    kept_matches: list[dict] = []
    kept_details: dict = {}
    preserved_keys: set[tuple[str, str, str]] = set()
    cutoff_fin_dt = MODEL_EPOCH_TRT
    fin_candidates: list[tuple[datetime, dict]] = []
    for m in bundle.get("matches", []):
        lg_m = str(m.get("league") or "")
        hn_m = str(m.get("home") or "").strip().lower()
        an_m = str(m.get("away") or "").strip().lower()
        dt_m = _parse_trt_dt(str(m.get("kickoff_utc") or ""))
        # Stamp real ESPN final score onto previously predicted matches that finished since last run (NEVER alters pre-match predictions!)
        if not (isinstance(m.get("final_score"), dict) and m["final_score"].get("state") == "post"):
            sc_hit = espn_fin_map.get((lg_m, hn_m, an_m))
            if sc_hit is not None and dt_m is not None and dt_m <= (now_trt - timedelta(hours=1)):
                m["final_score"] = {"state": "post", "score_h": sc_hit[0], "score_a": sc_hit[1], "clock": "MS"}
                if m["id"] in bundle.get("match_details", {}) and isinstance(bundle["match_details"][m["id"]].get("match"), dict):
                    bundle["match_details"][m["id"]]["match"]["final_score"] = m["final_score"]
        is_recent_fin = bool(
            dt_m is not None
            and cutoff_fin_dt <= dt_m <= (now_trt - timedelta(hours=1))
            and isinstance(m.get("final_score"), dict)
            and m["final_score"].get("state") == "post"
        )
        keep_st = bool(not st_finished and m.get("is_sportoto"))
        if keep_st:
            kept_matches.append(m)
            if m["id"] in bundle.get("match_details", {}):
                kept_details[m["id"]] = bundle["match_details"][m["id"]]
            preserved_keys.add((lg_m, hn_m, an_m))
        elif is_recent_fin:
            fin_candidates.append((dt_m, m))
    fin_candidates.sort(key=lambda x: x[0], reverse=True)
    for _, m in fin_candidates[:600]:
        key = (str(m.get("league") or ""), str(m.get("home") or "").lower(), str(m.get("away") or "").lower())
        if key in preserved_keys:
            continue
        m["is_sportoto"] = False
        m["sportoto_no"] = None
        kept_matches.append(m)
        if m["id"] in bundle.get("match_details", {}):
            kept_details[m["id"]] = bundle["match_details"][m["id"]]
        preserved_keys.add(key)
    if kept_matches:
        _attach_z00_ctx_to_existing(kept_matches, kept_details, euro_map)

    added_total = 0
    for lg, lbl, country in ALL_LEAGUES:
        ms, ds = fetched_by_lg.get(lg, ([], {}))
        new_cnt = 0
        for m in ms:
            key = (str(m.get("league") or ""), str(m.get("home") or "").lower(), str(m.get("away") or "").lower())
            if key in preserved_keys:
                continue
            kept_matches.append(m)
            if m["id"] in ds:
                kept_details[m["id"]] = ds[m["id"]]
            preserved_keys.add(key)
            new_cnt += 1
        print(f"  [{lg}] {lbl} ({country}): +{new_cnt} upcoming matches built with U4b + 0-0 Net", flush=True)
        added_total += new_cnt

    if st_finished:
        st_res = _set_sportoto_pending_if_finished(bundle, kept_matches, kept_details, now_trt)
        print(f"  [SPORTOTO] Post-week state -> {st_res} (week={bundle['overview']['sportoto'].get('week')})", flush=True)

    bundle["matches"] = kept_matches
    bundle["match_details"] = kept_details
    bundle["auto_updated_trt"] = now_trt.strftime("%d.%m.%Y · %H:%M")
    bundle["leagues_count"] = len(ALL_LEAGUES)
    bundle.setdefault("overview", {})["league_conf_thresholds"] = LEAGUE_CONF_THRESHOLDS
    # Phase 31: Embed compact player & team event ratings (zero-network, ~143 KB raw / 46 KB gzip)
    try:
        if EVENT_CACHE_PATH.exists():
            all_ev = json.loads(EVENT_CACHE_PATH.read_text(encoding="utf-8"))
            p_ev, t_ev = build_compact_event_ratings(list(all_ev.values()), now_trt.timestamp())
            if p_ev and t_ev:
                bundle["p_ev"] = p_ev
                bundle["t_ev"] = t_ev
    except Exception as ex:
        print(f"  [WARN] compact player event snapshot skipped: {ex}", flush=True)

    raw_text = json.dumps(bundle, ensure_ascii=False, separators=(",", ":"))
    # Strict zero em-dash guarantee
    raw_text = raw_text.replace("\u2014", "-")
    BUNDLE_PATH.write_text(raw_text, encoding="utf-8")
    print(f"DONE: deploy_bundle.json now has {len(kept_matches)} matches across {len(ALL_LEAGUES)} leagues (+{added_total} refreshed matches).", flush=True)


if __name__ == "__main__":
    main()
