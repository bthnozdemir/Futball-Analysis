"""ICTUS Phase 31: Player-Level & Spatial Event Intelligence Engine.

Stdlib + numpy only (~0.003 ms/match runtime lookup, zero network on Render).

Two-tier architecture across all 10 tracked leagues:
  - Tier 1 (8 spatial leagues: eng.1, esp.1, ita.1, ger.1, fra.1, ned.1, eng.2, por.1):
      Normalized meter-coordinate shot-xG (Blind OOS 2026-27 Brier 0.0756, LL 0.2688)
      and on-target PSxG (Blind OOS 2026-27 Brier 0.1647, sum_ratio 1.0154).
      Supports BOTH legacy [0,1] half-pitch and 2026-27+ [0,100] full-pitch schemas.
  - Tier 2 (2 non-spatial leagues: tur.1, bel.1):
      Calibrated 14-stat roster fallback xG / xA / PSxG on identical goal scale.

Strictly zero-leakage Regime B Confirmed-XI adjustments (validated Blind OOS 2026-27):
  - Pure model (no market odds): xi_xga_delta (w_1x2=0.2035, w_pois=0.2451)
      OOS 1X2 dLL=-0.00152 (p=0.0415, 3/4 lg), Goals Poisson NLL=-0.00186 (p=0.0080).
  - Opening-odds window (T-55m): xi_core_delta (w=0.0150)
      OOS hyb_open dLL=-0.00106 (p=0.0385, 3/4 lg).
  - Closing-odds window: 0.0 log-odds shift (closing line absorbs lineup news).
      Replaces the legacy flat 0.08*n_out / 1-0.03*n_out rule which hurt
      1X2 LL (+0.0027..+0.0057) and O/U 2.5 LL (+0.0049, p=0.0000).
      Emits backup_gk_h / backup_gk_a strictly as informational UI telemetry (NO Shield penalty).

Provider-agnostic adapter notes:
  - When licensed API-Football ingestion is enabled via APIFOOTBALL_KEY, the same
    compact {p_ev, t_ev} schema is populated without changing downstream math.
"""

from __future__ import annotations

import math
import re
import unicodedata
from typing import Any

# Train-only (<= 2025-26) spatial shot-xG coefficients (56,853 non-penalty shots)
PEN_XG: float = 0.75388
XG_COEFFS: tuple[float, ...] = (
    0.504644,   # intercept
    -0.050671,  # dist_m
    -0.863259,  # log(dist_m + 1)
    0.667916,   # ang_rad
    -1.372776,  # is_header
    1.581626,   # is_fast_break
    0.841509,   # is_set_piece
    1.048755,   # is_through_ball
)

# Train-only (<= 2025-26) on-target PSxG coefficients (18,365 shots on target)
PSXG_COEFFS: tuple[float, ...] = (
    -9.268159,  # intercept
    -0.061619,  # dist_m
    0.144520,   # log(dist_m + 1)
    1.835118,   # ang_rad
    8.696474,   # f2y_off
    7.886127,   # has_f2
    -0.885609,  # is_header
    8.429221,   # is_fast_break
)

# Train-only (<= 2025-26) non-spatial roster fallback weights (tur.1, bel.1)
FALLBACK_SOT_W: float = 0.2233
FALLBACK_OFF_W: float = 0.0430
FALLBACK_PSXG_SOT_RATE: float = 0.3101

# Train-only (<= 2025-26) Regime B Confirmed-XI slopes
XI_XGA_W_1X2: float = 0.2035
XI_XGA_W_POIS: float = 0.2451
XI_CORE_W_OPEN: float = 0.0150

POST_HALF_WIDTH_M: float = 3.66
PITCH_W_M: float = 68.0

_EXCLUDE_WORDS = (
    "kickoff", "yellow", "red", "second yellow", "substitution", "corner",
    "offside", "foul", "handball", "var", "halftime", "end ", "start ", "delay",
    "awarded", "free kick won", "free kick lost", "lineup", "comment",
)
_TEAM_RE = re.compile(r"\(([^()]+)\)")

POS_GROUP_BASE_XGA: dict[str, float] = {
    "GK": 0.00,
    "DEF": 0.04,
    "MID": 0.14,
    "ATT": 0.32,
}


def norm_name(s: str) -> str:
    txt = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", txt).strip().lower()


def _pos_group(pos_abbr: str) -> str:
    p = str(pos_abbr or "").upper().strip()
    if p in ("G", "GK"):
        return "GK"
    if p.startswith("D") or p in ("CB", "LB", "RB", "WB", "LWB", "RWB", "CD", "FB"):
        return "DEF"
    if p.startswith("F") or p in ("ST", "CF", "LW", "RW", "SS", "FW"):
        return "ATT"
    return "MID"


def _sigmoid(z: float) -> float:
    zc = max(-12.0, min(12.0, z))
    return 1.0 / (1.0 + math.exp(-zc))


def _norm_coords(fx_raw: float, fy_raw: float, f2y_raw: float) -> tuple[bool, float, float, float, float]:
    """Return (has_coord, x_m, y_m, has_f2, f2y_off) normalized onto target-goal meters."""
    if fx_raw <= 0.0:
        return False, 14.0, 0.0, 0.0, 0.0
    if fx_raw > 1.5:
        if fx_raw > 100.5:
            return False, 14.0, 0.0, 0.0, 0.0
        x_m = max(0.3, min(105.0, (100.0 - fx_raw) * 1.05))
        fy_n = max(0.0, min(1.0, fy_raw / 100.0))
        y_m = (fy_n - 0.5) * PITCH_W_M
        f2y_n = f2y_raw / 100.0 if f2y_raw > 1.5 else f2y_raw
    else:
        x_m = max(0.3, min(105.0, fx_raw * 52.5))
        fy_n = max(0.0, min(1.0, fy_raw))
        y_m = (fy_n - 0.5) * PITCH_W_M
        f2y_n = f2y_raw
    has_f2 = 1.0 if (0.01 < f2y_n < 0.99 and abs(f2y_n - 0.5) <= 0.25) else 0.0
    f2y_off = abs(f2y_n - 0.5) if has_f2 > 0 else 0.0
    return True, x_m, y_m, has_f2, f2y_off


def _shot_geom(x_m: float, y_m: float) -> tuple[float, float]:
    d = max(0.5, min(55.0, math.sqrt(x_m * x_m + y_m * y_m)))
    num = 2.0 * POST_HALF_WIDTH_M * x_m
    den = x_m * x_m + y_m * y_m - POST_HALF_WIDTH_M * POST_HALF_WIDTH_M
    if den > 0:
        ang = math.atan2(num, den)
    elif den < 0:
        ang = math.pi + math.atan2(num, den)
    else:
        ang = math.pi / 2.0
    return d, max(0.01, min(math.pi, ang))


def _is_shot(tl: str, xl: str) -> bool:
    if any(ex in tl for ex in _EXCLUDE_WORDS):
        if "goal" not in tl and "penalty - saved" not in tl and "penalty - missed" not in tl and "penalty - scored" not in tl:
            return False
    if "own goal" in tl or "own goal" in xl:
        return False
    if any(k in tl for k in ("shot on target", "shot off target", "shot blocked", "shot hit woodwork", "goal", "penalty - saved", "penalty - missed", "penalty - scored", "missed penalty")):
        return True
    if "penalty" in tl and any(w in xl for w in ("saved", "missed", "scores", "goal", "converts", "hits the", "too high", "wide")):
        return True
    return False


def parse_match_player_events(
    summary_json: dict[str, Any],
    hid: str,
    aid: str,
    h_name: str,
    a_name: str,
    hg: int = 0,
    ag: int = 0,
) -> dict[str, Any]:
    """Extract compact spatial team xG/PSxG and per-player event records from one ESPN summary JSON.

    Works uniformly across all 10 leagues:
      - 8 spatial leagues: commentary[].play [0,100] (or legacy [0,1]) shot-xG & PSxG
      - 2 non-spatial leagues (tur.1, bel.1): calibrated 14-stat roster fallback
    Links shooters/assisters via normalized displayName (100.0% live verified rate).
    """
    hid_s, aid_s = str(hid), str(aid)
    team_ids = {hid_s, aid_s}
    team_name_map = {norm_name(h_name): hid_s, norm_name(a_name): aid_s}
    name2info: dict[str, tuple[str, str, str]] = {}
    players: dict[str, dict[str, Any]] = {}
    og_against = {hid_s: 0, aid_s: 0}
    starter_gk = {hid_s: "", aid_s: ""}
    r_shots_tm = {hid_s: 0.0, aid_s: 0.0}
    r_sot_tm = {hid_s: 0.0, aid_s: 0.0}
    r_xg_fb_tm = {hid_s: 0.0, aid_s: 0.0}

    for ros in (summary_json.get("rosters") or []):
        t_obj = ros.get("team") or {}
        tid = str(t_obj.get("id") or "")
        if tid not in team_ids:
            ha = str(ros.get("homeAway") or "").lower()
            tid = hid_s if ha == "home" else (aid_s if ha == "away" else "")
        if not tid:
            continue
        for k_nm in ("displayName", "shortDisplayName"):
            nv = norm_name(str(t_obj.get(k_nm) or ""))
            if nv:
                team_name_map[nv] = tid
        for pl in (ros.get("roster") or []):
            ath = pl.get("athlete") or {}
            pid = str(ath.get("id") or "")
            if not pid:
                continue
            disp = str(ath.get("displayName") or ath.get("shortName") or "").strip()
            nd = norm_name(disp)
            pg = _pos_group(str((pl.get("position") or {}).get("abbreviation") or "M"))
            if nd:
                name2info[nd] = (pid, tid, pg)
            st = {str(s.get("name") or ""): float(s.get("value") or 0.0) for s in (pl.get("stats") or []) if s.get("name")}
            starter = 1 if pl.get("starter") else 0
            sub_in = 1 if pl.get("subbedIn") else 0
            played = bool(starter or sub_in or st.get("appearances", 0.0) > 0)
            og = int(st.get("ownGoals", 0.0))
            if og > 0:
                og_against[tid] += og
            if not played:
                continue
            if starter and pg == "GK":
                starter_gk[tid] = pid
            rs = float(st.get("totalShots", 0.0))
            rsot = float(st.get("shotsOnTarget", 0.0))
            r_shots_tm[tid] += rs
            r_sot_tm[tid] += rsot
            r_xg_fb_tm[tid] += FALLBACK_SOT_W * rsot + FALLBACK_OFF_W * max(0.0, rs - rsot)
            players[pid] = {
                "pid": pid,
                "nm": disp,
                "tid": tid,
                "pg": pg,
                "st": starter,
                "r_g": float(st.get("totalGoals", 0.0)),
                "r_a": float(st.get("goalAssists", 0.0)),
                "r_sh": rs,
                "r_sot": rsot,
                "r_sv": float(st.get("saves", 0.0)),
                "r_gc": float(st.get("goalsConceded", 0.0)),
                "r_red": float(st.get("redCards", 0.0)),
                "sp_xg": 0.0,
                "sp_xa": 0.0,
            }

    ev_xg = {hid_s: 0.0, aid_s: 0.0}
    ev_psxg = {hid_s: 0.0, aid_s: 0.0}
    has_spatial = False
    seen_ids: set[str] = set()
    seen_sig: set[tuple] = set()

    raw_items = []
    for c in (summary_json.get("commentary") or []):
        pl = c.get("play") or {}
        if pl:
            raw_items.append((pl, str(c.get("text") or pl.get("text") or "")))
    for ke in (summary_json.get("keyEvents") or []):
        if isinstance(ke, dict):
            raw_items.append((ke, str(ke.get("text") or "")))

    for pl, txt in raw_items:
        pid_ev = str(pl.get("id") or "")
        tl = str(((pl.get("type") or {}).get("text")) or "").lower().strip()
        xl = txt.lower().strip()
        if not _is_shot(tl, xl):
            continue
        if pid_ev and pid_ev in seen_ids:
            continue
        try:
            cmin = int(float((pl.get("clock") or {}).get("value") or 0.0) // 60)
        except Exception:
            cmin = 0
        parts = pl.get("participants") or []
        nm0 = norm_name(((parts[0].get("athlete") or {}).get("displayName")) if len(parts) >= 1 else "")
        nm1 = norm_name(((parts[1].get("athlete") or {}).get("displayName")) if len(parts) >= 2 else "")
        sig = (cmin, tl, nm0)
        if not pid_ev and sig in seen_sig:
            continue
        if pid_ev:
            seen_ids.add(pid_ev)
        seen_sig.add(sig)

        is_goal = 1.0 if (pl.get("scoringPlay") or tl.startswith("goal") or "penalty - scored" in tl) else 0.0
        is_sot = 1.0 if (is_goal > 0 or "on target" in tl or "saved" in tl or "attempt saved" in xl) else 0.0
        is_hdr = 1.0 if ("header" in tl or "header" in xl) else 0.0
        is_pen = 1.0 if ("penalty" in tl or ("penalty" in xl and ("converts" in xl or "spot" in xl))) else 0.0
        if is_pen > 0 and ("free kick" in xl and "penalty" not in tl):
            is_pen = 0.0
        is_fb = 1.0 if ("fast break" in xl or "counter" in xl) else 0.0
        is_sp = 1.0 if (is_pen == 0 and ("following a corner" in xl or "following a set piece" in xl or "from a free kick" in xl or "direct free kick" in xl or "free kick" in tl)) else 0.0
        is_tb = 1.0 if ("through ball" in xl) else 0.0

        fx_r = float(pl.get("fieldPositionX") or 0.0)
        fy_r = float(pl.get("fieldPositionY") or 0.0)
        f2y_r = float(pl.get("fieldPosition2Y") or 0.0)
        hc, x_m, y_m, has_f2, f2y_off = _norm_coords(fx_r, fy_r, f2y_r)
        if hc:
            has_spatial = True

        shooter_id = ""
        assister_id = ""
        tid = str((pl.get("team") or {}).get("id") or "")
        if nm0 in name2info:
            shooter_id, t_res, _ = name2info[nm0]
            if tid not in team_ids:
                tid = t_res
        if nm1 in name2info:
            assister_id, t_a, _ = name2info[nm1]
            if tid not in team_ids:
                tid = t_a
        if tid not in team_ids:
            for tn in _TEAM_RE.findall(txt):
                nt = norm_name(tn)
                if nt in team_name_map:
                    tid = team_name_map[nt]
                    break
        if tid not in team_ids:
            continue

        if is_pen > 0:
            xg = PEN_XG
            psxg = PEN_XG if is_sot > 0 else 0.0
        elif hc:
            d, ang = _shot_geom(x_m, y_m)
            z_xg = (
                XG_COEFFS[0]
                + XG_COEFFS[1] * d
                + XG_COEFFS[2] * math.log(d + 1.0)
                + XG_COEFFS[3] * ang
                + XG_COEFFS[4] * is_hdr
                + XG_COEFFS[5] * is_fb
                + XG_COEFFS[6] * is_sp
                + XG_COEFFS[7] * is_tb
            )
            xg = _sigmoid(z_xg)
            if is_sot > 0:
                z_ps = (
                    PSXG_COEFFS[0]
                    + PSXG_COEFFS[1] * d
                    + PSXG_COEFFS[2] * math.log(d + 1.0)
                    + PSXG_COEFFS[3] * ang
                    + PSXG_COEFFS[4] * f2y_off
                    + PSXG_COEFFS[5] * has_f2
                    + PSXG_COEFFS[6] * is_hdr
                    + PSXG_COEFFS[7] * is_fb
                )
                psxg = _sigmoid(z_ps)
            else:
                psxg = 0.0
        else:
            xg = 0.095
            psxg = 0.30 if is_sot > 0 else 0.0

        ev_xg[tid] += xg
        ev_psxg[tid] += psxg
        if shooter_id in players:
            players[shooter_id]["sp_xg"] += xg
        if is_pen == 0 and assister_id in players:
            players[assister_id]["sp_xa"] += xg

    # Unified effective xG / PSxG per side
    xg_h = ev_xg[hid_s] if has_spatial else r_xg_fb_tm[hid_s]
    xg_a = ev_xg[aid_s] if has_spatial else r_xg_fb_tm[aid_s]
    psxg_faced_h = ev_psxg[aid_s] if has_spatial else FALLBACK_PSXG_SOT_RATE * r_sot_tm[aid_s]
    psxg_faced_a = ev_psxg[hid_s] if has_spatial else FALLBACK_PSXG_SOT_RATE * r_sot_tm[hid_s]

    p_compact = []
    for p in players.values():
        pxg = p["sp_xg"] if has_spatial else (FALLBACK_SOT_W * p["r_sot"] + FALLBACK_OFF_W * max(0.0, p["r_sh"] - p["r_sot"]))
        pxa = p["sp_xa"] if has_spatial else (0.55 * p["r_a"])
        p_compact.append([
            p["pid"], p["tid"], p["pg"], p["st"],
            round(pxg, 4), round(pxa, 4),
            round(p["r_sv"], 1), round(p["r_gc"], 1),
            1 if p["r_red"] >= 1.0 else 0,
        ])

    return {
        "has_spatial": 1 if has_spatial else 0,
        "xg_h": round(xg_h, 4),
        "xg_a": round(xg_a, 4),
        "psxg_faced_h": round(psxg_faced_h, 4),
        "psxg_faced_a": round(psxg_faced_a, 4),
        "ga_non_og_h": max(0, int(hg) - og_against[hid_s]),
        "ga_non_og_a": max(0, int(ag) - og_against[aid_s]),
        "gk_h": starter_gk[hid_s],
        "gk_a": starter_gk[aid_s],
        "players": p_compact,
    }


def build_compact_event_ratings(
    team_records: list[dict[str, Any]],
    now_ts: float,
    half_life_days: float = 120.0,
) -> tuple[dict[str, list], dict[str, dict[str, Any]]]:
    """Compute point-in-time compact {p_ev, t_ev} dicts for deploy_bundle.json (~143 KB total).

    p_ev[pid] = [p_xga, core_share, gk_psxg_oe, pos_g]
    t_ev[tid] = {"b_xga": baseline_xi_xga, "b_core": baseline_xi_core, "gk1": reg_gk_id, "gk_starts": {gk: cnt}}
    """
    dk = math.log(2.0) / (half_life_days * 86400.0)
    p_xga_num: dict[str, float] = {}
    p_w_sum: dict[str, float] = {}
    p_pg: dict[str, str] = {}
    p_gk_oe_num: dict[str, float] = {}
    p_gk_w: dict[str, float] = {}

    tm_recent_xis: dict[str, list[list[str]]] = {}
    tm_recent_gks: dict[str, list[str]] = {}
    tm_red_last: dict[str, list[str]] = {}

    for rec in sorted(team_records, key=lambda r: float(r.get("ts") or 0.0)):
        ts = float(rec.get("ts") or 0.0)
        if ts >= now_ts:
            continue
        w = math.exp(-dk * max(0.0, now_ts - ts))
        if w < 0.03:
            continue
        hid, aid = str(rec["hid"]), str(rec["aid"])
        xi_map: dict[str, list[str]] = {hid: [], aid: []}
        red_map: dict[str, list[str]] = {hid: [], aid: []}
        gk_psxg = {hid: float(rec.get("psxg_faced_h") or 0.0), aid: float(rec.get("psxg_faced_a") or 0.0)}
        gk_ga = {hid: float(rec.get("ga_non_og_h") or 0.0), aid: float(rec.get("ga_non_og_a") or 0.0)}

        for row in (rec.get("players") or []):
            pid, tid, pg, st, pxg, pxa, _rsv, _rgc, rred = row
            pid_s, tid_s = str(pid), str(tid)
            p_pg[pid_s] = str(pg)
            p_xga_num[pid_s] = p_xga_num.get(pid_s, 0.0) + w * (float(pxg) + 0.70 * float(pxa))
            p_w_sum[pid_s] = p_w_sum.get(pid_s, 0.0) + w
            if st:
                xi_map.setdefault(tid_s, []).append(pid_s)
                if pg == "GK":
                    p_gk_oe_num[pid_s] = p_gk_oe_num.get(pid_s, 0.0) + w * (gk_psxg.get(tid_s, 0.0) - gk_ga.get(tid_s, 0.0))
                    p_gk_w[pid_s] = p_gk_w.get(pid_s, 0.0) + w
            if rred:
                red_map.setdefault(tid_s, []).append(pid_s)

        for tid_s in (hid, aid):
            if xi_map.get(tid_s):
                tm_recent_xis.setdefault(tid_s, []).append(xi_map[tid_s])
                tm_recent_xis[tid_s] = tm_recent_xis[tid_s][-10:]
            gk_id = str(rec.get("gk_h") if tid_s == hid else rec.get("gk_a") or "")
            if gk_id:
                tm_recent_gks.setdefault(tid_s, []).append(gk_id)
                tm_recent_gks[tid_s] = tm_recent_gks[tid_s][-10:]
            tm_red_last[tid_s] = red_map.get(tid_s, [])

    p_ev: dict[str, list] = {}
    t_ev: dict[str, dict[str, Any]] = {}

    for tid_s, xis in tm_recent_xis.items():
        last8 = xis[-8:]
        n8 = max(1, len(last8))
        start_cnt: dict[str, int] = {}
        for xi in last8:
            for pid_s in xi:
                start_cnt[pid_s] = start_cnt.get(pid_s, 0) + 1
        # Update p_ev for players appearing in this team's recent matches
        for pid_s in {p for xi in xis for p in xi}:
            pg = p_pg.get(pid_s, "MID")
            prior_xga = POS_GROUP_BASE_XGA.get(pg, 0.14)
            ws = p_w_sum.get(pid_s, 0.0)
            p_xga = (p_xga_num.get(pid_s, 0.0) + 6.0 * prior_xga) / (ws + 6.0)
            core = start_cnt.get(pid_s, 0) / n8
            gkw = p_gk_w.get(pid_s, 0.0)
            gk_oe = (p_gk_oe_num.get(pid_s, 0.0)) / (gkw + 12.0) if pg == "GK" else 0.0
            p_ev[pid_s] = [round(p_xga, 3), round(core, 3), round(gk_oe, 3), pg]

        # Team rolling last-5-match baseline XI sums
        last5 = xis[-5:]
        b_xga = sum(sum(p_ev.get(p, [0.14])[0] for p in xi) for xi in last5) / max(1, len(last5))
        b_core = sum(sum(p_ev.get(p, [0.14, 0.0])[1] for p in xi) for xi in last5) / max(1, len(last5))
        gks = tm_recent_gks.get(tid_s, [])
        gk_counts: dict[str, int] = {}
        for g in gks:
            gk_counts[g] = gk_counts.get(g, 0) + 1
        gk1 = max(gk_counts.items(), key=lambda kv: kv[1])[0] if gk_counts else ""
        t_ev[tid_s] = {
            "b_xga": round(b_xga, 3),
            "b_core": round(b_core, 3),
            "gk1": gk1,
            "gk_cnt": gk_counts,
            "red": tm_red_last.get(tid_s, []),
        }

    return p_ev, t_ev


def compute_confirmed_xi_adjustment(
    confirmed_h_ids: list[str],
    confirmed_a_ids: list[str],
    team_h_ev: dict[str, Any] | None,
    team_a_ev: dict[str, Any] | None,
    p_ev: dict[str, list] | None,
    odds_mode: str = "closing",
) -> dict[str, Any]:
    """Compute zero-leakage event-weighted Regime B Confirmed-XI adjustment.

    odds_mode:
      - 'pure':    returns xi_xga log-odds shift (w=0.2035) & Poisson goal multipliers (w=0.2451).
      - 'open':    returns xi_core log-odds shift (w=0.0150) for T-55m opening-odds window.
      - 'closing': returns 0.0 shifts (closing line prices in lineups!) + backup_gk UI telemetry.
    """
    out: dict[str, Any] = {
        "xi_xga_delta_h": 0.0,
        "xi_xga_delta_a": 0.0,
        "xi_core_delta_h": 0.0,
        "xi_core_delta_a": 0.0,
        "backup_gk_h": False,
        "backup_gk_a": False,
        "logit_shift_1x2": 0.0,
        "goal_mult_h": 1.0,
        "goal_mult_a": 1.0,
    }
    if not p_ev or not team_h_ev or not team_a_ev or len(confirmed_h_ids) < 9 or len(confirmed_a_ids) < 9:
        return out

    def _side_deltas(pids: list[str], tev: dict[str, Any]) -> tuple[float, float, bool]:
        xga_sum = 0.0
        core_sum = 0.0
        gk_id = ""
        for p in pids:
            ps = str(p)
            row = p_ev.get(ps)
            if row:
                xga_sum += float(row[0])
                core_sum += float(row[1])
                if len(row) >= 4 and row[3] == "GK":
                    gk_id = ps
            else:
                xga_sum += 0.10
        d_xga = xga_sum - float(tev.get("b_xga", xga_sum))
        d_core = core_sum - float(tev.get("b_core", core_sum))
        gk_cnt = tev.get("gk_cnt") or {}
        is_backup = bool(gk_id and tev.get("gk1") and gk_id != str(tev["gk1"]) and int(gk_cnt.get(gk_id, 0)) < 3)
        return d_xga, d_core, is_backup

    dx_h, dc_h, b_h = _side_deltas(confirmed_h_ids, team_h_ev)
    dx_a, dc_a, b_a = _side_deltas(confirmed_a_ids, team_a_ev)

    out["xi_xga_delta_h"] = round(dx_h, 3)
    out["xi_xga_delta_a"] = round(dx_a, 3)
    out["xi_core_delta_h"] = round(dc_h, 3)
    out["xi_core_delta_a"] = round(dc_a, 3)
    out["backup_gk_h"] = b_h
    out["backup_gk_a"] = b_a

    # Always return pure-prior xG multipliers (applied strictly to baseline pure prior pv & xG, never to closing odds!)
    out["goal_mult_h"] = round(max(0.88, min(1.12, math.exp(XI_XGA_W_POIS * dx_h))), 4)
    out["goal_mult_a"] = round(max(0.88, min(1.12, math.exp(XI_XGA_W_POIS * dx_a))), 4)

    if odds_mode == "pure":
        out["logit_shift_1x2"] = round(max(-0.22, min(0.22, XI_XGA_W_1X2 * (dx_h - dx_a))), 5)
    elif odds_mode == "open":
        out["logit_shift_1x2"] = round(max(-0.14, min(0.14, XI_CORE_W_OPEN * (dc_h - dc_a))), 5)
    else:
        out["logit_shift_1x2"] = 0.0
    return out
