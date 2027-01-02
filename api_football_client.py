"""Official Licensed API-Football (api-sports.io v3) Adapter for ICTUS Football.

Covers all 10 ICTUS leagues in 1 centralized cached request per date window so even the
Free tier (100 req/day) or Pro tier (7,500 req/day) serves thousands of concurrent visitors
without per-user API calls.

Environment variables (set in Render Dashboard):
  APIFOOTBALL_KEY   - Official x-apisports-key from dashboard.api-football.com
  APIFOOTBALL_TIER  - 'free' (default, 10-min live cache, <60 req/day) or 'pro' (25s live cache)
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
import urllib.request

TRT_TZ = timezone(timedelta(hours=3))

# Exact API-Football v3 league IDs for all 10 ICTUS European & Turkish leagues
APIFOOTBALL_LEAGUE_MAP: dict[int, str] = {
    203: "tur.1",  # Süper Lig
    39:  "eng.1",  # Premier League
    40:  "eng.2",  # Championship
    140: "esp.1",  # La Liga
    135: "ita.1",  # Serie A
    78:  "ger.1",  # Bundesliga
    61:  "fra.1",  # Ligue 1
    88:  "ned.1",  # Eredivisie
    94:  "por.1",  # Liga Portugal
    144: "bel.1",  # Belgian Pro League
}
SLUG_TO_AF_ID: dict[str, int] = {v: k for k, v in APIFOOTBALL_LEAGUE_MAP.items()}

_LIVE_SHORT = {"1H", "2H", "HT", "ET", "BT", "P", "LIVE", "INT"}
_POST_SHORT = {"FT", "AET", "PEN"}


def is_configured() -> bool:
    return bool(os.environ.get("APIFOOTBALL_KEY", "").strip())


def get_tier() -> str:
    t = os.environ.get("APIFOOTBALL_TIER", "free").strip().lower()
    return "pro" if t in ("pro", "ultra", "mega", "paid") else "free"


def _af_get(path_qs: str, timeout: int = 10) -> dict | None:
    key = os.environ.get("APIFOOTBALL_KEY", "").strip()
    if not key:
        return None
    url = f"https://v3.football.api-sports.io/{path_qs.lstrip('/')}"
    req = urllib.request.Request(
        url,
        headers={
            "x-apisports-key": key,
            "Accept": "application/json",
            "User-Agent": "ICTUSFootball/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_today_window_events() -> list[dict]:
    """Fetch today + yesterday fixtures across all 10 leagues in just 1-2 API-Football calls."""
    if not is_configured():
        return []
    now_trt = datetime.now(TRT_TZ)
    dates = [now_trt.strftime("%Y-%m-%d")]
    # Include yesterday on Pro tier or early TRT morning so "Biten" stays populated cleanly
    if get_tier() == "pro" or now_trt.hour < 6:
        dates.append((now_trt - timedelta(days=1)).strftime("%Y-%m-%d"))

    out: list[dict] = []
    seen: set[str] = set()
    for d_str in dates:
        try:
            data = _af_get(f"fixtures?date={d_str}&timezone=Europe/Istanbul")
        except Exception:
            continue
        rows = (data or {}).get("response") or []
        for item in rows:
            lg_obj = item.get("league") or {}
            lg_id = int(lg_obj.get("id") or 0)
            slug = APIFOOTBALL_LEAGUE_MAP.get(lg_id)
            if not slug:
                continue
            fix = item.get("fixture") or {}
            fid = str(fix.get("id") or "")
            if not fid or fid in seen:
                continue
            seen.add(fid)

            st_obj = fix.get("status") or {}
            short = str(st_obj.get("short") or "NS").upper()
            elapsed = float(st_obj.get("elapsed") or 0)
            if short in _LIVE_SHORT:
                state = "in"
                clock = "İY" if short == "HT" else f"{int(elapsed)}'"
                period = 1 if short in ("1H", "HT") else 2
            elif short in _POST_SHORT:
                state = "post"
                clock = "MS"
                period = 2
                elapsed = 90.0
            else:
                state = "pre"
                clock = ""
                period = 0
                elapsed = 0.0

            teams = item.get("teams") or {}
            home_nm = str((teams.get("home") or {}).get("name") or "").strip()
            away_nm = str((teams.get("away") or {}).get("name") or "").strip()
            if not (home_nm and away_nm):
                continue

            goals = item.get("goals") or {}
            sh = int(goals.get("home") or 0)
            sa = int(goals.get("away") or 0)

            dt_str = str(fix.get("date") or "")
            ko_dt = None
            if dt_str:
                try:
                    ko_dt = datetime.fromisoformat(dt_str.replace("Z", "+00:00")).astimezone(TRT_TZ)
                except Exception:
                    ko_dt = None

            out.append({
                "espn_id": f"af_{fid}",
                "league": slug,
                "home": home_nm,
                "away": away_nm,
                "state": state,
                "period": period,
                "minute": elapsed,
                "clock": clock,
                "score_h": sh,
                "score_a": sa,
                "red_h": 0,
                "red_a": 0,
                "kickoff_dt": ko_dt,
                "events": [],
                "live_stats": {},
                "source": "api-football",
            })
    return out
