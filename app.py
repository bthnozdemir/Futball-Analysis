"""Standalone Ultra-Lightweight Render Free Web Service for Football Simulator v6.0.

Requires ONLY Python stdlib + numpy (~40 MB RAM, <0.3s cold start).
"""

from __future__ import annotations

import itertools
import json
import os
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
COLUMN_PRICE_TL = 10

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
                bev.append({"min_sort": mn, "minute": ms, "team": "home", "type": "goal", "text": f"GOL! {sc} ({m['home']}) — Asist: {ast}", "score": f"{sh}-{sa}"})
            for _ in range(ga):
                sa += 1
                mn = int(rng.integers(lo_m, max(lo_m + 1, hi_m + 1)))
                ms = f"45+{int(rng.integers(1, 5))}'" if (idx == 4 and mn >= 45) else (f"90+{int(rng.integers(1, 6))}'" if (idx == 9 and mn >= 90) else f"{mn}'")
                sc = pick_scorer(a_xi)
                ast = pick_assist(a_xi, sc)
                bev.append({"min_sort": mn, "minute": ms, "team": "away", "type": "goal", "text": f"GOL! {sc} ({m['away']}) — Asist: {ast}", "score": f"{sh}-{sa}"})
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


APP = RenderApp()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def _json(self, obj: dict, status: int = 200):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(APP.html_bytes)))
            self.end_headers()
            self.wfile.write(APP.html_bytes)
        elif path == "/healthz":
            self._json({"status": "ok"})
        elif path == "/api/matches":
            self._json({"matches": APP.bundle["matches"]})
        elif path.startswith("/api/match/"):
            mid = path.split("/api/match/", 1)[1].strip("/")
            det = APP.bundle["match_details"].get(mid) or next(iter(APP.bundle["match_details"].values()))
            self._json(det)
        elif path == "/api/overview":
            self._json(APP.bundle["overview"])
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
        elif path == "/api/sportoto_optimize":
            self._json(APP.sportoto_optimize(body))
        else:
            self._json({"error": "not found"}, 404)


def main():
    port = int(os.environ.get("PORT", "8765"))
    srv = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(f"Futbol Simulatoru v6.0 listening on 0.0.0.0:{port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
