#!/usr/bin/env python3
"""
Football 1X2 value predictor -> Telegram   (v4)

What changed compared with v3
-----------------------------
* Fixtures/results now come from PitchAPI (free, no daily cap worth worrying about);
  football-data.org is still available with DATA_PROVIDER=footballdata.
* v6: head-to-head history (last 10 years) is part of the validity rules, and the message only
  posts winning picks: draw-prone matches are never listed.
* v5: stricter 'valid bet' rules (win probability, odds range, model-market agreement,
  edge cap), team-form analysis, draw-risk detection (draw-prone matches are kept out of
  the value picks and listed in a 'Draw watch'), daily GitHub Actions workflow.
* No secrets in the code. Everything comes from environment variables or a
  local .env file (see .env.example).
* Model: one Dixon-Coles style Poisson model PER LEAGUE (own goal level and
  home advantage), time-decayed, fitted on ~3 seasons of results from
  football-data.co.uk plus the last few weeks from football-data.org.
* Market anchoring: bookmaker margin removed (power method), consensus (sharp
  book first) fair probabilities blended with the model (default 70% market,
  30% model). Edge is measured against the BEST obtainable price, not the
  average one. Picks where model and market disagree wildly are rejected.
* All three outcomes are considered for every match (not only the model's
  favourite). Singles only, fractional-Kelly stake suggestion.
* SQLite history (football_bot.db): every prediction and every bet is stored,
  settled per match (correct date window), with RPS / log-loss tracking of the
  model vs the market and closing-line value (CLV) of every bet.
* Team-name resolver (aliases + fuzzy) with explicit logging of what could not
  be matched, instead of silently dropping fixtures.
* Odds API credit guard + cache, one request per sport per run.
* Walk-forward backtester:  python football_predictor.py backtest

Install:   pip install requests tzdata      (optional MLE engine: pip install numpy scipy)
Commands:  run | settle | snapshot | backtest | names | leagues | telegram | check     (see --help)

Predictions are estimates, not guaranteed outcomes. Never commit your .env.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import datetime as dt
import difflib
import html
import io
import json
import logging
import math
import os
import re
import sqlite3
import sys
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import requests

try:  # optional: only needed for MODEL_ENGINE=mle (pip install numpy scipy)
    import numpy as np
    from scipy.optimize import minimize as _scipy_minimize
except ImportError:  # pragma: no cover
    np = None  # type: ignore
    _scipy_minimize = None  # type: ignore

try:
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover
    ZoneInfo = None  # type: ignore

log = logging.getLogger("footbot")

BASE_DIR = Path(__file__).resolve().parent
UTC = dt.timezone.utc


# =========================================================
# CONFIGURATION (environment variables / .env file)
# =========================================================

LOADED_ENV_FILES: List[Path] = []


def load_dotenv(path: Path) -> bool:
    """Tiny .env reader (KEY=VALUE per line). Real environment variables win.
    Handles the UTF-8 BOM that Windows Notepad adds, 'export ' prefixes and quotes."""
    if not path.exists() or not path.is_file():
        return False
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        text = path.read_text(encoding="latin-1")
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.lower().startswith("export "):
            line = line[7:].strip()
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value
    LOADED_ENV_FILES.append(path)
    return True


def _env(name: str, default: str = "") -> str:
    value = os.environ.get(name)
    return default if value is None or not value.strip() else value.strip()


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env(name, str(default)))
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(float(_env(name, str(default))))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    return _env(name, "1" if default else "0").lower() in {"1", "true", "yes", "y", "on"}


def clean_token(raw: str) -> str:
    """Removes quotes/spaces and an accidental 'bot' prefix from a pasted Telegram token."""
    token = raw.strip().strip('"').strip("'").strip()
    if token.lower().startswith("bot") and ":" in token:
        token = token[3:]
    return token


TOKEN_FORMAT = re.compile(r"^\d{6,12}:[A-Za-z0-9_-]{30,}$")


@dataclass
class Config:
    telegram_token: str = ""
    chat_ids: List[str] = field(default_factory=list)
    football_data_key: str = ""
    pitchapi_key: str = ""
    provider: str = "pitchapi"             # pitchapi | footballdata
    odds_api_key: str = ""
    odds_regions: str = "eu,uk"            # costs 1 credit per region per sport per call
    sharp_books: Tuple[str, ...] = ("pinnacle",)
    min_ev: float = 0.02                   # minimum edge vs the best price
    max_picks: int = 3
    model_weight: float = 0.20             # share of the model in the blend (the market is usually the better forecaster)
    max_model_gap: float = 0.08            # reject picks where |model - market| on the picked outcome > this
    min_odds: float = 1.50
    max_odds: float = 3.20
    min_win_prob: float = 0.42             # blended probability the pick must have
    max_ev: float = 0.12                   # an edge above this is treated as a data/model error
    min_mkt_edge: float = 0.0              # best price must not be below the market's own fair price
    min_books: int = 3                     # bookmakers that must quote the match
    max_draw_score: float = 0.28           # matches with a higher draw score are not used for value picks
    draw_alert: float = 0.29               # draw score that puts a match on the Draw watch list
    max_draw_listed: int = 4
    form_games: int = 6
    min_form_ppg: float = 1.0              # backed team needs at least this many points per game recently
    form_tol: float = 0.50                 # ...and must not trail the opponent's form by more than this
    require_form: bool = True
    favourite_only: bool = True            # only back the team that both model and market rate higher
    allow_draw_picks: bool = False
    show_draw_watch: bool = False          # draw-prone matches are NOT posted unless this is switched on
    lean_min_prob: float = 0.45            # 'predicted winners' list: minimum win probability
    h2h_mode: str = "unbeaten"             # off | avoid (reject if the backed side has lost more than it won)
                                           # | unbeaten (backed side must not have lost any recent meeting)
    h2h_years: int = 10                    # head-to-head window
    min_h2h: int = 3                       # meetings needed before head-to-head is judged
    h2h_bonus: float = 0.04                # ranking bonus for an unbeaten head-to-head record
    require_h2h_data: bool = False         # True = skip pairs with no meetings in the window
    kelly_fraction: float = 0.25
    max_stake_pct: float = 2.0
    half_life_days: float = 300.0
    train_seasons: int = 3
    prior_games: float = 4.0
    horizon_hours: int = 48
    use_recent_api: bool = True
    recent_days: int = 20
    odds_cache_minutes: int = 180
    odds_max_age_hours: float = 12.0
    odds_min_credits: int = 15
    odds_outlier_mult: float = 1.15
    max_listed: int = 8
    engine: str = "iterative"             # iterative (no extra packages) | mle (numpy + scipy)
    ridge_sigma: float = 0.35              # mle engine: prior sd of team log-strengths
    db_path: Path = BASE_DIR / "football_bot.db"
    data_dir: Path = BASE_DIR / "data_cache"
    timezone: str = "Africa/Nairobi"

    @classmethod
    def from_env(cls) -> "Config":
        chat = _env("TELEGRAM_CHAT_IDS") or _env("TELEGRAM_CHAT_ID")
        return cls(
            telegram_token=clean_token(_env("TELEGRAM_BOT_TOKEN")),
            chat_ids=[c.strip() for c in chat.split(",") if c.strip()],
            football_data_key=_env("FOOTBALL_DATA_KEY"),
            pitchapi_key=_env("PITCHAPI_API_KEY") or _env("PITCHAPI_KEY"),
            provider=_env("DATA_PROVIDER", "pitchapi").lower(),
            odds_api_key=_env("ODDS_API_KEY"),
            odds_regions=_env("ODDS_REGIONS", "eu,uk"),
            sharp_books=tuple(b.strip() for b in _env("SHARP_BOOKS", "pinnacle").split(",") if b.strip()),
            min_ev=_env_float("MIN_EV", 0.02),
            max_picks=_env_int("MAX_PICKS", 3),
            model_weight=_env_float("MODEL_WEIGHT", 0.20),
            max_model_gap=_env_float("MAX_MODEL_GAP", 0.08),
            min_odds=_env_float("MIN_ODDS", 1.50),
            max_odds=_env_float("MAX_ODDS", 3.20),
            min_win_prob=_env_float("MIN_WIN_PROB", 0.42),
            max_ev=_env_float("MAX_EV", 0.12),
            min_mkt_edge=_env_float("MIN_MKT_EDGE", 0.0),
            min_books=_env_int("MIN_BOOKS", 3),
            max_draw_score=_env_float("MAX_DRAW_SCORE", 0.28),
            draw_alert=_env_float("DRAW_ALERT", 0.29),
            max_draw_listed=_env_int("MAX_DRAW_LISTED", 4),
            form_games=_env_int("FORM_GAMES", 6),
            min_form_ppg=_env_float("MIN_FORM_PPG", 1.0),
            form_tol=_env_float("FORM_TOL", 0.50),
            require_form=_env_bool("REQUIRE_FORM", True),
            favourite_only=_env_bool("FAVOURITE_ONLY", True),
            allow_draw_picks=_env_bool("ALLOW_DRAW_PICKS", False),
            show_draw_watch=_env_bool("SHOW_DRAW_WATCH", False),
            lean_min_prob=_env_float("LEAN_MIN_PROB", 0.45),
            h2h_mode=_env("H2H_MODE", "unbeaten").lower(),
            h2h_years=_env_int("H2H_YEARS", 10),
            min_h2h=_env_int("MIN_H2H", 3),
            h2h_bonus=_env_float("H2H_BONUS", 0.04),
            require_h2h_data=_env_bool("REQUIRE_H2H_DATA", False),
            kelly_fraction=_env_float("KELLY_FRACTION", 0.25),
            max_stake_pct=_env_float("MAX_STAKE_PCT", 2.0),
            half_life_days=_env_float("HALF_LIFE_DAYS", 300.0),
            train_seasons=_env_int("TRAIN_SEASONS", 3),
            prior_games=_env_float("PRIOR_GAMES", 4.0),
            horizon_hours=_env_int("HORIZON_HOURS", 48),
            use_recent_api=_env_bool("USE_RECENT_API", True),
            recent_days=_env_int("RECENT_DAYS", 20),
            odds_cache_minutes=_env_int("ODDS_CACHE_MINUTES", 180),
            odds_max_age_hours=_env_float("ODDS_MAX_AGE_HOURS", 12.0),
            odds_min_credits=_env_int("ODDS_MIN_CREDITS", 15),
            odds_outlier_mult=_env_float("ODDS_OUTLIER_MULT", 1.15),
            max_listed=_env_int("MAX_LISTED", 8),
            engine=_env("MODEL_ENGINE", "iterative").lower(),
            ridge_sigma=_env_float("RIDGE_SIGMA", 0.35),
            db_path=Path(_env("DB_PATH", str(BASE_DIR / "football_bot.db"))),
            data_dir=Path(_env("DATA_DIR", str(BASE_DIR / "data_cache"))),
            timezone=_env("TIMEZONE", "Africa/Nairobi"),
        )


CFG = Config()   # replaced in main() after the .env file is loaded


# =========================================================
# CONSTANTS
# =========================================================

LEAGUES: Dict[str, Dict[str, str]] = {
    # football-data.org code -> name, football-data.co.uk file code, The Odds API sport key
    "PL":  {"name": "Premier League", "csv": "E0",  "sport": "soccer_epl"},
    "ELC": {"name": "Championship",   "csv": "E1",  "sport": "soccer_efl_champ"},
    "PD":  {"name": "La Liga",        "csv": "SP1", "sport": "soccer_spain_la_liga"},
    "SA":  {"name": "Serie A",        "csv": "I1",  "sport": "soccer_italy_serie_a"},
    "BL1": {"name": "Bundesliga",     "csv": "D1",  "sport": "soccer_germany_bundesliga"},
    "FL1": {"name": "Ligue 1",        "csv": "F1",  "sport": "soccer_france_ligue_one"},
    "DED": {"name": "Eredivisie",     "csv": "N1",  "sport": "soccer_netherlands_eredivisie"},
    "PPL": {"name": "Primeira Liga",  "csv": "P1",  "sport": "soccer_portugal_primeira_liga"},
}

FD_BASE = "https://api.football-data.org/v4"
PITCH_BASE = "https://api.pitchapi.dev/v1"
PITCH_PAUSE = 0.12                  # PitchAPI free plan allows 600 requests / minute
ODDS_BASE = "https://api.the-odds-api.com/v4"
CSV_URL = "https://www.football-data.co.uk/mmz4281/{season}/{code}.csv"
FD_PAUSE = 6.5                       # football-data.org free plan: 10 requests / minute
OUTCOMES = ("H", "D", "A")
OUTCOME_INDEX = {"H": 0, "D": 1, "A": 2}

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "FootballPredictor/4.0"})

_ODDS_STATE: Dict[str, Optional[int]] = {"remaining": None}


# =========================================================
# SMALL HELPERS
# =========================================================

def utcnow() -> dt.datetime:
    return dt.datetime.now(UTC)


def iso(value: dt.datetime) -> str:
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso(value) -> Optional[dt.datetime]:
    if not value:
        return None
    try:
        parsed = dt.datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def get_tz(name: str):
    if ZoneInfo is not None:
        try:
            return ZoneInfo(name)
        except Exception:  # missing tzdata on Windows etc.
            pass
    return dt.timezone(dt.timedelta(hours=3), "EAT")


def safe_text(text: str, secrets: Sequence[str]) -> str:
    for secret in secrets:
        if secret:
            text = text.replace(secret, "***")
    return text


def season_code_for(day: dt.date) -> str:
    start = day.year if day.month >= 7 else day.year - 1
    return f"{start % 100:02d}{(start + 1) % 100:02d}"


def recent_season_codes(count: int, today: dt.date) -> List[str]:
    start = today.year if today.month >= 7 else today.year - 1
    return [f"{(start - i) % 100:02d}{(start - i + 1) % 100:02d}" for i in range(count)]


# =========================================================
# TEAM NAME RESOLVER
# =========================================================

_STOP = {
    "fc", "afc", "cf", "sc", "ac", "as", "ss", "ssc", "us", "fk", "sv", "vfl", "vfb", "tsg",
    "fsv", "rcd", "rc", "cd", "ud", "ca", "bc", "cfc", "acf", "sco", "ogc", "sl", "club",
    "de", "del", "la", "the", "and", "calcio", "football", "futbol", "balompie",
    "olympique", "stade",
}
_TOKEN_MAP = {
    "man": "manchester", "utd": "united", "nottm": "nottingham",
    "wolves": "wolverhampton wanderers", "spurs": "tottenham hotspur",
    "qpr": "queens park rangers", "weds": "wednesday", "st": "saint",
    "mgladbach": "monchengladbach", "gladbach": "monchengladbach",
    "munchen": "munich", "cologne": "koln", "hamburger": "hamburg", "ein": "eintracht",
    "sp": "sporting", "lyonnais": "lyon", "rennais": "rennes", "brestois": "brest",
    "espanyol": "espanol", "internazionale": "inter", "milano": "",
    "psg": "paris saint germain",
}
_ALIASES = {
    "inter milan": "inter",
    "ath madrid": "atletico madrid", "atl madrid": "atletico madrid",
    "ath bilbao": "athletic bilbao", "athletic": "athletic bilbao",
    "paris sg": "paris saint germain",
    "west brom": "west bromwich albion",
    "sporting cp": "sporting lisbon", "sporting clube portugal": "sporting lisbon",
    "sporting": "sporting lisbon",
    "espanol barcelona": "espanol",
    "oxford utd": "oxford united",
}
_GENERIC = {"united", "city", "town", "rovers", "athletic", "wanderers", "albion",
            "county", "rangers", "sporting", "real", "sport", "inter"}


def norm_name(name: str) -> str:
    text = unicodedata.normalize("NFKD", name or "").encode("ascii", "ignore").decode().lower()
    text = text.replace("&", " and ")
    text = re.sub(r"[\u2019'`.]", "", text)
    text = re.sub(r"[^a-z0-9]+", " ", text).strip()
    tokens: List[str] = []
    for token in text.split():
        if token in _STOP or token.isdigit():
            continue
        mapped = _TOKEN_MAP.get(token, token)
        tokens.extend(mapped.split())
    result = " ".join(tokens)
    return _ALIASES.get(result, result)


def _similarity(a: str, b: str) -> float:
    if a == b:
        return 1.0
    ta, tb = set(a.split()), set(b.split())
    if not ta or not tb:
        return 0.0
    small, big = (ta, tb) if len(ta) <= len(tb) else (tb, ta)
    if small <= big:
        return 0.5 if small <= _GENERIC else 0.92
    return difflib.SequenceMatcher(None, a, b).ratio()


class Resolver:
    """Maps any spelling of a team name onto the names used in the model data."""

    def __init__(self, candidates: Iterable[str], accept: float = 0.85,
                 margin: float = 0.04, new_below: float = 0.55):
        self.cands = sorted(set(candidates))
        self.norm = {c: norm_name(c) for c in self.cands}
        self.accept, self.margin, self.new_below = accept, margin, new_below
        self._cache: Dict[str, Tuple[str, Optional[str], float]] = {}

    def resolve(self, name: str) -> Tuple[str, Optional[str], float]:
        """Returns (status, candidate, score); status is ok | new | unsure."""
        if name in self._cache:
            return self._cache[name]
        query = norm_name(name)
        scored = sorted(((_similarity(query, self.norm[c]), c) for c in self.cands), reverse=True)
        if not scored:
            result = ("new", None, 0.0)
        else:
            best, second = scored[0], (scored[1] if len(scored) > 1 else (0.0, ""))
            if best[0] >= self.accept and best[0] - second[0] >= self.margin:
                result = ("ok", best[1], best[0])
            elif best[0] < self.new_below:
                result = ("new", None, best[0])
            else:
                result = ("unsure", best[1], best[0])
        self._cache[name] = result
        return result


# =========================================================
# HISTORICAL DATA (football-data.co.uk CSV files)
# =========================================================

@dataclass
class Row:
    date: dt.date
    home: str
    away: str
    hg: int
    ag: int
    season: str
    close_sharp: Optional[Tuple[float, float, float]] = None
    close_avg: Optional[Tuple[float, float, float]] = None


def _parse_date(text: Optional[str]) -> Optional[dt.date]:
    for fmt in ("%d/%m/%Y", "%d/%m/%y"):
        try:
            return dt.datetime.strptime((text or "").strip(), fmt).date()
        except ValueError:
            continue
    return None


def _triplet(rec: dict, keys: Tuple[str, str, str]) -> Optional[Tuple[float, float, float]]:
    try:
        vals = tuple(float(rec[k]) for k in keys)
    except (KeyError, ValueError, TypeError):
        return None
    return vals if all(v > 1.0 for v in vals) else None  # type: ignore[return-value]


def parse_csv_text(text: str, season: str) -> List[Row]:
    rows: List[Row] = []
    for rec in csv.DictReader(io.StringIO(text)):
        try:
            date = _parse_date(rec.get("Date"))
            home = (rec.get("HomeTeam") or "").strip()
            away = (rec.get("AwayTeam") or "").strip()
            hg = int(float(rec["FTHG"]))
            ag = int(float(rec["FTAG"]))
        except (KeyError, ValueError, TypeError):
            continue
        if not (date and home and away):
            continue
        sharp = _triplet(rec, ("PSCH", "PSCD", "PSCA")) or _triplet(rec, ("PSH", "PSD", "PSA"))
        avg = (_triplet(rec, ("AvgCH", "AvgCD", "AvgCA")) or _triplet(rec, ("B365CH", "B365CD", "B365CA"))
               or _triplet(rec, ("AvgH", "AvgD", "AvgA")) or _triplet(rec, ("B365H", "B365D", "B365A")))
        rows.append(Row(date, home, away, hg, ag, season, sharp, avg))
    return rows


def _decode(raw: bytes) -> str:
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def load_league_rows(lcode: str, cfg: Config, seasons: Sequence[str],
                     current_season: Optional[str] = None, refresh: bool = True) -> List[Row]:
    """Downloads (and caches) the CSV files of a league. The current season is refreshed
    every 12 hours, older seasons are downloaded once."""
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    code = LEAGUES[lcode]["csv"]
    rows: List[Row] = []
    for season in seasons:
        path = cfg.data_dir / f"{season}_{code}.csv"
        stale = (not path.exists()) or (
            refresh and season == current_season and time.time() - path.stat().st_mtime > 12 * 3600)
        if stale:
            try:
                resp = SESSION.get(CSV_URL.format(season=season, code=code), timeout=30)
                resp.raise_for_status()
                path.write_bytes(resp.content)
            except requests.RequestException as exc:
                log.warning("Could not download %s %s: %s", season, code, exc)
        if path.exists():
            rows.extend(parse_csv_text(_decode(path.read_bytes()), season))
    rows.sort(key=lambda r: r.date)
    return rows


# =========================================================
# DIXON-COLES STYLE MODEL (per league, time-decayed)
# =========================================================

def _poisson_pmf_list(mean: float, max_goals: int) -> List[float]:
    out = [math.exp(-mean)]
    for k in range(1, max_goals + 1):
        out.append(out[-1] * mean / k)
    return out


def _tau(x: int, y: int, lam: float, mu: float, rho: float) -> float:
    if x == 0 and y == 0:
        return 1.0 - lam * mu * rho
    if x == 0 and y == 1:
        return 1.0 + lam * rho
    if x == 1 and y == 0:
        return 1.0 + mu * rho
    if x == 1 and y == 1:
        return 1.0 - rho
    return 1.0


def score_probs(lam: float, mu: float, rho: float, max_goals: int = 10) -> Tuple[float, float, float]:
    ph, pa = _poisson_pmf_list(lam, max_goals), _poisson_pmf_list(mu, max_goals)
    home = draw = away = 0.0
    for x in range(max_goals + 1):
        for y in range(max_goals + 1):
            p = ph[x] * pa[y] * max(0.0, _tau(x, y, lam, mu, rho))
            if x > y:
                home += p
            elif x == y:
                draw += p
            else:
                away += p
    total = home + draw + away
    return home / total, draw / total, away / total


@dataclass
class LeagueModel:
    att: Dict[str, float]
    dfc: Dict[str, float]
    games: Dict[str, int]
    level_home: float
    level_away: float
    rho: float
    n_matches: int
    form: Dict[str, List[Tuple[dt.date, int, int]]] = field(default_factory=dict)
    h2h: Dict[Tuple[str, str], List[Tuple[dt.date, str, int, int]]] = field(default_factory=dict)

    DEFAULT_ATT = 0.90      # teams without data (e.g. just promoted) are assumed slightly weak
    DEFAULT_DEF = 1.10

    @property
    def teams(self) -> List[str]:
        return sorted(self.att)

    def lambdas(self, home: Optional[str], away: Optional[str]) -> Tuple[float, float]:
        a_h = self.att.get(home or "", self.DEFAULT_ATT)
        d_h = self.dfc.get(home or "", self.DEFAULT_DEF)
        a_a = self.att.get(away or "", self.DEFAULT_ATT)
        d_a = self.dfc.get(away or "", self.DEFAULT_DEF)
        lam = max(0.15, min(4.5, self.level_home * a_h * d_a))
        mu = max(0.15, min(4.5, self.level_away * a_a * d_h))
        return lam, mu

    def predict(self, home: Optional[str], away: Optional[str]) -> Dict[str, object]:
        lam, mu = self.lambdas(home, away)
        return {
            "p": score_probs(lam, mu, self.rho),
            "lam": lam,
            "mu": mu,
            "low_data": (self.games.get(home or "", 0) < 6 or self.games.get(away or "", 0) < 6),
        }


def fit_league(rows: Sequence[Row], as_of: dt.date, half_life_days: float = 300.0,
               prior_games: float = 4.0, max_iter: int = 300, tol: float = 1e-6,
               init: Optional[LeagueModel] = None) -> LeagueModel:
    """Weighted Poisson attack/defence model fitted with fixed-point iterations.

    home goals ~ Poisson(level_home * att[home] * dfc[away])
    away goals ~ Poisson(level_away * att[away] * dfc[home])
    Matches are weighted by exp(-xi * age); a prior of `prior_games` average games
    shrinks teams with little data towards the league average.
    """
    use = [r for r in rows if r.date < as_of]
    if len(use) < 30:
        raise ValueError("not enough matches to fit a league model")
    xi = math.log(2.0) / max(1.0, half_life_days)
    teams = sorted({r.home for r in use} | {r.away for r in use})
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    H = [idx[r.home] for r in use]
    A = [idx[r.away] for r in use]
    X = [float(r.hg) for r in use]
    Y = [float(r.ag) for r in use]
    W = [math.exp(-xi * (as_of - r.date).days) for r in use]
    count = [0] * n
    for h, a in zip(H, A):
        count[h] += 1
        count[a] += 1

    sw = sum(W)
    lh = sum(w * x for w, x in zip(W, X)) / sw
    la = sum(w * y for w, y in zip(W, Y)) / sw
    att = [1.0] * n
    dfc = [1.0] * n
    if init is not None:
        for t, i in idx.items():
            att[i] = init.att.get(t, 1.0)
            dfc[i] = init.dfc.get(t, 1.0)
        lh, la = init.level_home, init.level_away

    for _ in range(max_iter):
        prior = prior_games * 0.5 * (lh + la)
        num = [prior] * n
        den = [prior] * n
        for h, a, x, y, w in zip(H, A, X, Y, W):
            num[h] += w * x
            den[h] += w * lh * dfc[a]
            num[a] += w * y
            den[a] += w * la * dfc[h]
        new_att = [num[i] / den[i] for i in range(n)]

        num = [prior] * n
        den = [prior] * n
        for h, a, x, y, w in zip(H, A, X, Y, W):
            num[a] += w * x
            den[a] += w * lh * new_att[h]
            num[h] += w * y
            den[h] += w * la * new_att[a]
        new_dfc = [num[i] / den[i] for i in range(n)]

        ma = sum(new_att) / n
        md = sum(new_dfc) / n
        new_att = [v / ma for v in new_att]
        new_dfc = [v / md for v in new_dfc]

        sx = sy = dh = da = 0.0
        for h, a, x, y, w in zip(H, A, X, Y, W):
            sx += w * x
            dh += w * new_att[h] * new_dfc[a]
            sy += w * y
            da += w * new_att[a] * new_dfc[h]
        lh, la = sx / dh, sy / da

        delta = max(max(abs(p - q) for p, q in zip(att, new_att)),
                    max(abs(p - q) for p, q in zip(dfc, new_dfc)))
        att, dfc = new_att, new_dfc
        if delta < tol:
            break

    # Dixon-Coles dependence parameter for the 0-0 / 1-0 / 0-1 / 1-1 scores
    low = [(lh * att[h] * dfc[a], la * att[a] * dfc[h], x, y, w)
           for h, a, x, y, w in zip(H, A, X, Y, W) if x <= 1 and y <= 1]
    best_rho, best_ll = 0.0, 0.0
    for step in range(-60, 21):
        rho = step * 0.005
        ll, ok = 0.0, True
        for lam, mu, x, y, w in low:
            tau = _tau(int(x), int(y), lam, mu, rho)
            if tau <= 1e-6:
                ok = False
                break
            ll += w * math.log(tau)
        if ok and ll > best_ll:
            best_ll, best_rho = ll, rho

    return LeagueModel(
        att={t: att[i] for t, i in idx.items()},
        dfc={t: dfc[i] for t, i in idx.items()},
        games=dict(zip(teams, count)),
        level_home=lh, level_away=la, rho=best_rho, n_matches=len(use),
    )


def fit_league_mle(rows: Sequence[Row], as_of: dt.date, half_life_days: float = 300.0,
                   ridge_sigma: float = 0.35, max_iter: int = 500) -> LeagueModel:
    """Dixon-Coles maximum likelihood, all parameters estimated jointly (needs numpy + scipy).

    log(lambda_home) = c0 + gamma + attack[home] + defence[away]
    log(lambda_away) = c0 + attack[away] + defence[home]
    Likelihood: weighted Poisson x tau(x, y; rho) low-score correction, weights
    exp(-xi * days_ago) with xi = ln2 / half_life_days (xi is PER DAY here).
    A ridge prior (sd = ridge_sigma) keeps teams with few games sensible, and an
    analytic gradient + L-BFGS-B makes a fit take milliseconds instead of minutes.
    """
    if np is None or _scipy_minimize is None:
        raise RuntimeError("MODEL_ENGINE=mle needs numpy and scipy (pip install numpy scipy)")
    use = [r for r in rows if r.date < as_of]
    if len(use) < 30:
        raise ValueError("not enough matches to fit a league model")
    teams = sorted({r.home for r in use} | {r.away for r in use})
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    H = np.array([idx[r.home] for r in use])
    A = np.array([idx[r.away] for r in use])
    X = np.array([r.hg for r in use], dtype=float)
    Y = np.array([r.ag for r in use], dtype=float)
    xi = math.log(2.0) / max(1.0, half_life_days)
    W = np.exp(-xi * np.array([(as_of - r.date).days for r in use], dtype=float))
    m00 = (X == 0) & (Y == 0)
    m01 = (X == 0) & (Y == 1)
    m10 = (X == 1) & (Y == 0)
    m11 = (X == 1) & (Y == 1)
    alpha = 1.0 / (2.0 * ridge_sigma ** 2)

    def fun(p):
        a, d = p[:n], p[n:2 * n]
        gam, c0, rho = p[2 * n], p[2 * n + 1], p[2 * n + 2]
        llam = c0 + gam + a[H] + d[A]
        lmu = c0 + a[A] + d[H]
        lam, mu = np.exp(llam), np.exp(lmu)
        tau = np.ones_like(lam)
        tau[m00] = 1.0 - lam[m00] * mu[m00] * rho
        tau[m01] = 1.0 + lam[m01] * rho
        tau[m10] = 1.0 + mu[m10] * rho
        tau[m11] = 1.0 - rho
        tau = np.maximum(tau, 1e-9)
        ll = W * (np.log(tau) + X * llam - lam + Y * lmu - mu)
        f = -ll.sum() + alpha * (np.sum(a * a) + np.sum(d * d))
        gl, gm = X - lam, Y - mu                         # d loglik / d log(lambda), d log(mu)
        gl[m00] += -lam[m00] * mu[m00] * rho / tau[m00]
        gm[m00] += -lam[m00] * mu[m00] * rho / tau[m00]
        gl[m01] += lam[m01] * rho / tau[m01]
        gm[m10] += mu[m10] * rho / tau[m10]
        gl, gm = gl * W, gm * W
        grho = np.zeros_like(lam)
        grho[m00] = -lam[m00] * mu[m00] / tau[m00]
        grho[m01] = lam[m01] / tau[m01]
        grho[m10] = mu[m10] / tau[m10]
        grho[m11] = -1.0 / tau[m11]
        g = np.zeros_like(p)
        g[:n] = -(np.bincount(H, weights=gl, minlength=n) + np.bincount(A, weights=gm, minlength=n)) + 2 * alpha * a
        g[n:2 * n] = -(np.bincount(A, weights=gl, minlength=n) + np.bincount(H, weights=gm, minlength=n)) + 2 * alpha * d
        g[2 * n] = -gl.sum()
        g[2 * n + 1] = -(gl.sum() + gm.sum())
        g[2 * n + 2] = -(W * grho).sum()
        return f, g

    sw = W.sum()
    mean_h, mean_a = (W * X).sum() / sw, (W * Y).sum() / sw
    p0 = np.zeros(2 * n + 3)
    p0[2 * n] = math.log(mean_h / mean_a)
    p0[2 * n + 1] = math.log(mean_a)
    p0[2 * n + 2] = -0.05
    bounds = [(None, None)] * (2 * n + 2) + [(-0.25, 0.15)]
    res = _scipy_minimize(fun, p0, jac=True, method="L-BFGS-B", bounds=bounds,
                          options={"maxiter": max_iter, "ftol": 1e-10, "gtol": 1e-6})
    if not np.isfinite(res.fun):
        raise ValueError("maximum likelihood fit did not converge")
    a, d = res.x[:n], res.x[n:2 * n]
    gam, c0, rho = res.x[2 * n], res.x[2 * n + 1], res.x[2 * n + 2]
    ma, md = float(a.mean()), float(d.mean())
    counts = np.bincount(H, minlength=n) + np.bincount(A, minlength=n)
    return LeagueModel(
        att={t: float(math.exp(a[i] - ma)) for t, i in idx.items()},
        dfc={t: float(math.exp(d[i] - md)) for t, i in idx.items()},
        games={t: int(counts[i]) for t, i in idx.items()},
        level_home=float(math.exp(c0 + gam + ma + md)), level_away=float(math.exp(c0 + ma + md)),
        rho=float(rho), n_matches=len(use),
    )


_WARNED = {"mle": False}


def fit_model(rows: Sequence[Row], as_of: dt.date, cfg: Config,
              init: Optional[LeagueModel] = None) -> LeagueModel:
    """Chooses the fitting engine (MODEL_ENGINE): built-in iterative fit or Dixon-Coles MLE."""
    if cfg.engine == "mle":
        if np is not None and _scipy_minimize is not None:
            return fit_league_mle(rows, as_of, cfg.half_life_days, cfg.ridge_sigma)
        if not _WARNED["mle"]:
            log.warning("MODEL_ENGINE=mle needs numpy and scipy (pip install numpy scipy) - using the built-in engine")
            _WARNED["mle"] = True
    return fit_league(rows, as_of, cfg.half_life_days, cfg.prior_games, init=init)


# =========================================================
# TEAM FORM AND DRAW RISK
# =========================================================

def build_form(rows: Sequence[Row], keep: int = 12) -> Dict[str, List[Tuple[dt.date, int, int]]]:
    """Last results per team as (date, goals for, goals against); rows must be sorted by date."""
    form: Dict[str, List[Tuple[dt.date, int, int]]] = {}
    for r in rows:
        form.setdefault(r.home, []).append((r.date, r.hg, r.ag))
        form.setdefault(r.away, []).append((r.date, r.ag, r.hg))
    return {team: games[-keep:] for team, games in form.items()}


def form_summary(model: LeagueModel, team: Optional[str], before: dt.date,
                 n: int = 6, decay: float = 0.85) -> Optional[Dict[str, object]]:
    """Recent-form figures for a team: W/D/L string (oldest -> newest), recency-weighted points
    per game, goals for/against per game, share of draws in the last 10, days of rest."""
    games = [g for g in model.form.get(team or "", []) if g[0] < before]
    if len(games) < 3:
        return None
    last = games[-n:]
    pts = [3 if gf > ga else (1 if gf == ga else 0) for _, gf, ga in last]
    weights = [decay ** (len(last) - 1 - i) for i in range(len(last))]
    ten = games[-10:]
    return {
        "string": "".join("W" if p == 3 else ("D" if p == 1 else "L") for p in pts),
        "ppg": sum(w * p for w, p in zip(weights, pts)) / sum(weights),
        "gf": sum(g[1] for g in last) / len(last),
        "ga": sum(g[2] for g in last) / len(last),
        "draw_rate": sum(1 for g in ten if g[1] == g[2]) / len(ten),
        "rest": (before - last[-1][0]).days,
        "n": len(last),
    }


H2H_SISTERS = {"PL": ["ELC"], "ELC": ["PL"]}      # teams that moved between divisions also met there


def merge_rows(base: Sequence[Row], extra: Sequence[Row]) -> List[Row]:
    """base + the rows of `extra` that are not already in base (key: season, home, away)."""
    seen = {(r.season, r.home, r.away) for r in base}
    merged = list(base) + [r for r in extra if (r.season, r.home, r.away) not in seen]
    merged.sort(key=lambda r: r.date)
    return merged


def load_h2h_rows(lcode: str, cfg: Config, today: dt.date) -> List[Row]:
    """About `h2h_years` seasons of league results (the league plus its sister division)."""
    seasons = recent_season_codes(cfg.h2h_years + 1, today)
    rows: List[Row] = []
    for code in [lcode] + H2H_SISTERS.get(lcode, []):
        rows += load_league_rows(code, cfg, seasons, current_season=seasons[0])
    rows.sort(key=lambda r: r.date)
    return rows


def build_h2h(rows: Sequence[Row]) -> Dict[Tuple[str, str], List[Tuple[dt.date, str, int, int]]]:
    index: Dict[Tuple[str, str], List[Tuple[dt.date, str, int, int]]] = {}
    for r in rows:
        index.setdefault(tuple(sorted((r.home, r.away))), []).append((r.date, r.home, r.hg, r.ag))  # type: ignore[arg-type]
    return index


def h2h_from_games(games: Sequence[Tuple[dt.date, str, int, int]], team: str) -> Dict[str, object]:
    """Record of `team` over the given meetings: wins/draws/losses, W/D/L string (oldest -> newest)."""
    w = d = l = 0
    letters = []
    for _date, home, hg, ag in games:
        mine, theirs = (hg, ag) if home == team else (ag, hg)
        if mine > theirs:
            w += 1
            letters.append("W")
        elif mine == theirs:
            d += 1
            letters.append("D")
        else:
            l += 1
            letters.append("L")
    return {"n": len(games), "w": w, "d": d, "l": l, "string": "".join(letters),
            "since": games[0][0].year if games else None}


def h2h_summary(model: LeagueModel, home: Optional[str], away: Optional[str], before: dt.date,
                years: int = 10, max_meetings: int = 10) -> Optional[Dict[str, object]]:
    """League meetings of the two teams in the last `years` years, from the HOME team's point of view."""
    if not home or not away:
        return None
    cutoff = before - dt.timedelta(days=int(365.25 * years))
    games = [g for g in model.h2h.get(tuple(sorted((home, away))), []) if cutoff <= g[0] < before][-max_meetings:]
    return h2h_from_games(games, home) if games else None


def draw_score(p_draw: float, form_h: Optional[dict], form_a: Optional[dict]) -> float:
    """Draw risk: 70% the blended draw probability, 30% how often both teams drew lately."""
    rates = [f["draw_rate"] for f in (form_h, form_a) if f]
    if not rates:
        return p_draw
    return 0.7 * p_draw + 0.3 * (sum(rates) / len(rates))


# =========================================================
# MARKET ODDS: margin removal, consensus, best price
# =========================================================

def devig_power(odds: Sequence[float]) -> Tuple[float, float, float]:
    """Removes the bookmaker margin with the power method (sum q_i^k = 1)."""
    q = [1.0 / o for o in odds]
    total = sum(q)
    if total <= 1.0000001:
        return tuple(v / total for v in q)  # type: ignore[return-value]
    lo, hi = 1.0, 12.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if sum(v ** mid for v in q) > 1.0:
            lo = mid
        else:
            hi = mid
    p = [v ** ((lo + hi) / 2.0) for v in q]
    s = sum(p)
    return tuple(v / s for v in p)  # type: ignore[return-value]


@dataclass
class MarketView:
    event_id: str
    fair: Tuple[float, float, float]
    best: Tuple[float, float, float]
    best_book: Tuple[str, str, str]
    n_books: int
    sharp_used: bool


def build_market_view(event: dict, cfg: Config, now: Optional[dt.datetime] = None) -> Optional[MarketView]:
    now = now or utcnow()
    home, away = event.get("home_team"), event.get("away_team")
    books: List[Tuple[str, str, Tuple[float, float, float]]] = []
    for bm in event.get("bookmakers", []) or []:
        updated = parse_iso(bm.get("last_update"))
        if updated and (now - updated).total_seconds() > cfg.odds_max_age_hours * 3600:
            continue
        for market in bm.get("markets", []) or []:
            if market.get("key") != "h2h":
                continue
            prices: Dict[str, float] = {}
            for item in market.get("outcomes", []) or []:
                name, price = item.get("name"), item.get("price")
                if not isinstance(price, (int, float)) or price <= 1.0:
                    continue
                if name == home:
                    prices["H"] = float(price)
                elif name == away:
                    prices["A"] = float(price)
                elif str(name).lower() == "draw":
                    prices["D"] = float(price)
            if len(prices) == 3:
                books.append((bm.get("key", ""), bm.get("title", bm.get("key", "")),
                              (prices["H"], prices["D"], prices["A"])))
    if not books:
        return None

    sharp = [b for b in books if b[0] in cfg.sharp_books]
    pool = sharp or books
    fairs = [devig_power(b[2]) for b in pool]
    fair = tuple(sum(f[i] for f in fairs) / len(fairs) for i in range(3))
    total = sum(fair)
    fair = tuple(v / total for v in fair)  # type: ignore[assignment]

    best, best_book = [], []
    for i in range(3):
        quotes = [(b[2][i], b[1]) for b in books]
        if len(quotes) >= 3:
            cap = median(p for p, _ in quotes) * cfg.odds_outlier_mult
            filtered = [q for q in quotes if q[0] <= cap] or quotes
        else:
            filtered = quotes
        top = max(filtered, key=lambda q: q[0])
        best.append(top[0])
        best_book.append(top[1])
    return MarketView(str(event.get("id", "")), fair, tuple(best), tuple(best_book),  # type: ignore[arg-type]
                      len(books), bool(sharp))


def blend_probs(model: Sequence[float], market: Optional[Sequence[float]], weight: float) -> Tuple[float, float, float]:
    if market is None:
        return tuple(model)  # type: ignore[return-value]
    mixed = [weight * m + (1.0 - weight) * k for m, k in zip(model, market)]
    s = sum(mixed)
    return tuple(v / s for v in mixed)  # type: ignore[return-value]


def rps(probs: Sequence[float], outcome: int) -> float:
    """Ranked probability score for an ordered H-D-A forecast (lower is better)."""
    obs = [1.0 if i == outcome else 0.0 for i in range(3)]
    c1 = probs[0] - obs[0]
    c2 = (probs[0] + probs[1]) - (obs[0] + obs[1])
    return 0.5 * (c1 * c1 + c2 * c2)


def log_loss(probs: Sequence[float], outcome: int) -> float:
    return -math.log(max(1e-9, probs[outcome]))


def kelly_stake_pct(prob: float, odds: float, cfg: Config) -> float:
    if odds <= 1.0:
        return 0.0
    full = (prob * odds - 1.0) / (odds - 1.0)
    return max(0.0, min(cfg.max_stake_pct, cfg.kelly_fraction * full * 100.0))


# =========================================================
# DATABASE
# =========================================================

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions(
  match_id TEXT PRIMARY KEY, league TEXT, kickoff TEXT,
  home TEXT, away TEXT, home_csv TEXT, away_csv TEXT, sport_key TEXT, event_id TEXT,
  pm_h REAL, pm_d REAL, pm_a REAL,
  pk_h REAL, pk_d REAL, pk_a REAL,
  pb_h REAL, pb_d REAL, pb_a REAL,
  created_at TEXT, updated_at TEXT,
  result TEXT, home_goals INTEGER, away_goals INTEGER, settled_at TEXT,
  rps_model REAL, rps_market REAL, rps_blend REAL,
  ll_model REAL, ll_market REAL, ll_blend REAL
);
CREATE TABLE IF NOT EXISTS bets(
  id INTEGER PRIMARY KEY AUTOINCREMENT, match_id TEXT UNIQUE,
  league TEXT, kickoff TEXT, home TEXT, away TEXT,
  outcome TEXT, selection TEXT, odds REAL, bookmaker TEXT,
  p_model REAL, p_market REAL, p_blend REAL, ev REAL, stake_pct REAL,
  sport_key TEXT, event_id TEXT, created_at TEXT,
  status TEXT DEFAULT 'PENDING', profit REAL, clv REAL, settled_at TEXT, notified INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS odds_cache(sport_key TEXT PRIMARY KEY, fetched_at TEXT, payload TEXT);
CREATE TABLE IF NOT EXISTS odds_snapshots(
  event_id TEXT, ts TEXT, fair_h REAL, fair_d REAL, fair_a REAL, PRIMARY KEY(event_id, ts)
);
"""


def _migrate_integer_ids(db: sqlite3.Connection) -> None:
    """Older versions stored football-data.org's numeric match ids. PitchAPI ids are text
    (m_xxxxxx), so tables with an INTEGER match_id are renamed out of the way (data is kept)."""
    for table in ("predictions", "bets"):
        cols = db.execute(f"PRAGMA table_info({table})").fetchall()
        if any(c["name"] == "match_id" and "INT" in (c["type"] or "").upper() for c in cols):
            db.execute(f"ALTER TABLE {table} RENAME TO {table}_old_{int(time.time())}")
            log.info("Old %s table kept under a new name (numeric match ids)", table)
    db.commit()


def connect_db(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(str(path))
    db.row_factory = sqlite3.Row
    _migrate_integer_ids(db)
    db.executescript(SCHEMA)
    if "notified" not in {c["name"] for c in db.execute("PRAGMA table_info(bets)").fetchall()}:
        db.execute("ALTER TABLE bets ADD COLUMN notified INTEGER DEFAULT 0")
    db.commit()
    return db


def upsert_prediction(db: sqlite3.Connection, p: dict) -> None:
    pk = p["market"].fair if p.get("market") else (None, None, None)
    now = iso(utcnow())
    db.execute(
        """INSERT INTO predictions(match_id, league, kickoff, home, away, home_csv, away_csv, sport_key,
             event_id, pm_h, pm_d, pm_a, pk_h, pk_d, pk_a, pb_h, pb_d, pb_a, created_at, updated_at)
           VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(match_id) DO UPDATE SET
             event_id=excluded.event_id, pm_h=excluded.pm_h, pm_d=excluded.pm_d, pm_a=excluded.pm_a,
             pk_h=excluded.pk_h, pk_d=excluded.pk_d, pk_a=excluded.pk_a,
             pb_h=excluded.pb_h, pb_d=excluded.pb_d, pb_a=excluded.pb_a, updated_at=excluded.updated_at
           WHERE predictions.result IS NULL""",
        (p["match_id"], p["league"], iso(p["kickoff"]), p["home_raw"], p["away_raw"], p.get("home"), p.get("away"),
         LEAGUES[p["league"]]["sport"], p.get("event_id"), *p["pm"], *pk, *p["blend"], now, now))
    db.commit()


def bet_stats(db: sqlite3.Connection) -> Dict[str, float]:
    rows = db.execute("SELECT status, odds, profit, stake_pct, clv FROM bets WHERE status IN ('WON','LOST')").fetchall()
    n = len(rows)
    wins = sum(1 for r in rows if r["status"] == "WON")
    profit = sum(r["profit"] or 0.0 for r in rows)
    kelly = sum((r["profit"] or 0.0) * (r["stake_pct"] or 0.0) for r in rows)
    clvs = [r["clv"] for r in rows if r["clv"] is not None]
    pending = db.execute("SELECT COUNT(*) c FROM bets WHERE status='PENDING'").fetchone()["c"]
    return {"n": n, "wins": wins, "profit": profit, "roi": (profit / n * 100.0) if n else 0.0,
            "kelly_pct": kelly, "clv": (sum(clvs) / len(clvs) * 100.0) if clvs else float("nan"),
            "clv_n": len(clvs), "pending": pending}


def model_stats(db: sqlite3.Connection) -> Optional[Dict[str, float]]:
    row = db.execute(
        """SELECT COUNT(*) n, AVG(rps_model) rm, AVG(rps_market) rk, AVG(rps_blend) rb,
                  AVG(ll_model) lm, AVG(ll_market) lk, AVG(ll_blend) lb
           FROM predictions WHERE rps_market IS NOT NULL""").fetchone()
    if not row or not row["n"]:
        return None
    return {k: row[k] for k in row.keys()}


# =========================================================
# football-data.org (fixtures / results)
# =========================================================

def fetch_matches_fd(cfg: Config, start: dt.date, end: dt.date,
                     session: Optional[requests.Session] = None) -> Tuple[List[dict], bool]:
    """football-data.org: matches of all configured leagues (chunked: max 10 days per request).
    Returns (matches, complete)."""
    if not cfg.football_data_key:
        raise RuntimeError("FOOTBALL_DATA_KEY is not set")
    session = session or SESSION
    headers = {"X-Auth-Token": cfg.football_data_key}
    out: Dict[int, dict] = {}
    complete = True
    first = True
    chunk_start = start
    while chunk_start <= end:
        chunk_end = min(chunk_start + dt.timedelta(days=9), end)
        params = {"competitions": ",".join(LEAGUES), "dateFrom": chunk_start.isoformat(),
                  "dateTo": (chunk_end + dt.timedelta(days=1)).isoformat()}
        data = None
        for _attempt in range(3):
            if not first:
                time.sleep(FD_PAUSE)
            first = False
            try:
                resp = session.get(f"{FD_BASE}/matches", headers=headers, params=params, timeout=25)
            except requests.RequestException as exc:
                log.warning("football-data.org request failed: %s", safe_text(str(exc), [cfg.football_data_key]))
                continue
            if resp.status_code == 429:
                wait = min(70, int(resp.headers.get("Retry-After", "60") or 60))
                log.warning("football-data.org rate limit, waiting %ss", wait)
                time.sleep(wait)
                continue
            if not resp.ok:
                log.warning("football-data.org error %s: %s", resp.status_code, resp.text[:200])
                break
            data = resp.json()
            break
        if data is None:
            complete = False
        else:
            for m in data.get("matches", []):
                if m.get("status") == "TIMED":
                    m["status"] = "SCHEDULED"
                if (m.get("competition") or {}).get("code") in LEAGUES and m.get("id") is not None:
                    out[m["id"]] = m
        chunk_start = chunk_end + dt.timedelta(days=1)
    return list(out.values()), complete


# ---------- PitchAPI ----------

# (names as PitchAPI may write them, ISO-style country codes that identify the right country)
_ENGLAND = {"GB", "UK", "EN", "ENG", "GB-ENG", "GBR", "ENGLAND"}
LEAGUE_HINTS: Dict[str, Tuple[Tuple[str, ...], set]] = {
    "PL": (("premier league",), _ENGLAND),
    "ELC": (("championship", "efl championship", "sky bet championship"), _ENGLAND),
    "PD": (("la liga", "laliga", "primera division", "laliga ea sports"), {"ES", "ESP", "SPAIN"}),
    "SA": (("serie a",), {"IT", "ITA", "ITALY"}),
    "BL1": (("bundesliga",), {"DE", "GER", "DEU", "GERMANY"}),
    "FL1": (("ligue 1",), {"FR", "FRA", "FRANCE"}),
    "DED": (("eredivisie",), {"NL", "NED", "NLD", "NETHERLANDS"}),
    "PPL": (("primeira liga", "liga portugal", "liga portugal betclic"), {"PT", "POR", "PRT", "PORTUGAL"}),
}
_PITCH_MAP: Dict[str, str] = {}      # PitchAPI league id -> our league code (filled once per run)


def _pitch_get(cfg: Config, path: str, params: Optional[dict] = None,
               session: Optional[requests.Session] = None) -> Optional[dict]:
    """GET against PitchAPI. Returns the 'data' object, or None after repeated failures."""
    if not cfg.pitchapi_key:
        raise RuntimeError("PITCHAPI_API_KEY is not set")
    session = session or SESSION
    for attempt in range(4):
        try:
            resp = session.get(PITCH_BASE + path, params=params, timeout=25,
                               headers={"X-API-KEY": cfg.pitchapi_key})
        except requests.RequestException as exc:
            log.warning("PitchAPI request failed: %s", safe_text(str(exc), [cfg.pitchapi_key]))
            time.sleep(1.5 * (attempt + 1))
            continue
        if resp.status_code == 401:
            raise RuntimeError("PitchAPI rejected the key (401 UNAUTHORIZED). "
                               "Check PITCHAPI_API_KEY in your .env file (new key from pitchapi.dev).")
        if resp.status_code == 429:
            wait = min(60, int(float(resp.headers.get("Retry-After", "2") or 2)) + 1)
            log.warning("PitchAPI rate limit, waiting %ss", wait)
            time.sleep(wait)
            continue
        if resp.status_code >= 500:
            time.sleep(1.5 * (attempt + 1))
            continue
        if not resp.ok:
            log.warning("PitchAPI error %s on %s: %s", resp.status_code, path, resp.text[:200])
            return None
        try:
            body = resp.json()
        except ValueError:
            return None
        return body.get("data") if isinstance(body, dict) else None
    return None


def _plain(text: str) -> str:
    text = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def pitch_league_map(cfg: Config, session: Optional[requests.Session] = None,
                     verbose: bool = False) -> Dict[str, str]:
    """Maps PitchAPI league ids to our league codes (PL, ELC, ...) by name + country.
    Override with PITCHAPI_LEAGUE_IDS=PL=l_xxx,ELC=l_yyy if auto-detection ever picks wrongly."""
    if _PITCH_MAP and not verbose:
        return _PITCH_MAP
    _PITCH_MAP.clear()
    override = _env("PITCHAPI_LEAGUE_IDS")
    for part in override.split(","):
        if "=" in part:
            code, lid = part.split("=", 1)
            if code.strip().upper() in LEAGUES and lid.strip():
                _PITCH_MAP[lid.strip()] = code.strip().upper()
    data = _pitch_get(cfg, "/leagues", session=session)
    leagues = (data or {}).get("leagues", []) if isinstance(data, dict) else []
    taken = set(_PITCH_MAP.values())
    for code, (names, countries) in LEAGUE_HINTS.items():
        if code in taken:
            continue
        cands = [l for l in leagues if _plain(l.get("name", "")) in {_plain(n) for n in names}]
        if len(cands) > 1:
            by_country = [l for l in cands if str(l.get("country_code") or "").upper() in countries]
            cands = by_country or cands
        if verbose:
            print(f"{code:4} {LEAGUES[code]['name']:15} candidates: " +
                  (", ".join(f"{l.get('id')} ({l.get('name')}, {l.get('country_code')})" for l in cands) or "none"))
        if len(cands) == 1:
            _PITCH_MAP[cands[0]["id"]] = code
        elif cands:
            log.warning("%s: %d PitchAPI leagues look the same - set PITCHAPI_LEAGUE_IDS=%s=<league id> "
                        "(run: python football_predictor.py leagues)", code, len(cands), code)
        else:
            log.warning("%s: no matching league found in PitchAPI", code)
    return _PITCH_MAP


_LIVE = {"started", "live", "in_play", "inplay", "halftime", "half_time", "ht", "paused", "playing"}
_OFF = {"postponed", "cancelled", "canceled", "abandoned", "suspended"}


def _pitch_to_internal(m: dict, code: str, now: dt.datetime) -> dict:
    sh, sa = m.get("score_home"), m.get("score_away")
    has_score = isinstance(sh, int) and isinstance(sa, int)
    raw = str(m.get("status") or "").lower()
    when = parse_iso(m.get("time_utc"))
    if raw == "finished" and has_score:
        status = "FINISHED"
    elif raw in _LIVE:
        status = "IN_PLAY"
    elif raw in _OFF:
        status = "POSTPONED"
    elif not has_score:
        status = "SCHEDULED"
    else:
        status = "FINISHED" if (when and now - when > dt.timedelta(hours=3)) else "IN_PLAY"
    return {
        "id": m.get("id"), "utcDate": m.get("time_utc"), "status": status,
        "competition": {"code": code, "name": LEAGUES[code]["name"]},
        "homeTeam": {"name": (m.get("home_team") or {}).get("name")},
        "awayTeam": {"name": (m.get("away_team") or {}).get("name")},
        "score": {"fullTime": {"home": sh if has_score else None, "away": sa if has_score else None}},
    }


def fetch_matches_pitch(cfg: Config, start: dt.date, end: dt.date,
                        session: Optional[requests.Session] = None) -> Tuple[List[dict], bool]:
    """All matches of the configured leagues between two dates, one request per day."""
    mapping = pitch_league_map(cfg, session)
    if not mapping:
        raise RuntimeError("No PitchAPI leagues could be matched - run: python football_predictor.py leagues")
    now = utcnow()
    out: Dict[str, dict] = {}
    complete = True
    day = start
    while day <= end:
        data = _pitch_get(cfg, f"/date/{day.isoformat()}", {"status": "all"}, session)
        if data is None:
            complete = False
        else:
            for m in data.get("matches", []) if isinstance(data, dict) else []:
                code = mapping.get((m.get("league") or {}).get("id"))
                if code and m.get("id"):
                    out[m["id"]] = _pitch_to_internal(m, code, now)
        day += dt.timedelta(days=1)
        time.sleep(PITCH_PAUSE)
    return list(out.values()), complete


def fetch_matches(cfg: Config, start: dt.date, end: dt.date,
                  session: Optional[requests.Session] = None) -> Tuple[List[dict], bool]:
    """Fixtures/results from the configured provider (DATA_PROVIDER)."""
    if cfg.provider == "footballdata":
        return fetch_matches_fd(cfg, start, end, session)
    return fetch_matches_pitch(cfg, start, end, session)


def full_time_score(match: dict) -> Optional[Tuple[int, int]]:
    score = (match.get("score") or {}).get("fullTime") or {}
    home, away = score.get("home"), score.get("away")
    if isinstance(home, int) and isinstance(away, int):
        return home, away
    return None


def team_of(match: dict, side: str) -> str:
    return ((match.get(f"{side}Team") or {}).get("name")) or "Unknown"


# =========================================================
# The Odds API
# =========================================================

def fetch_odds(db: sqlite3.Connection, cfg: Config, sport: str, force: bool = False) -> List[dict]:
    if not cfg.odds_api_key:
        return []
    cached = db.execute("SELECT fetched_at, payload FROM odds_cache WHERE sport_key=?", (sport,)).fetchone()
    if cached and not force:
        age = (utcnow() - parse_iso(cached["fetched_at"])).total_seconds() / 60.0  # type: ignore[operator]
        if age < cfg.odds_cache_minutes:
            return json.loads(cached["payload"])
    remaining = _ODDS_STATE["remaining"]
    if remaining is not None and remaining < cfg.odds_min_credits:
        log.warning("Odds API credits low (%s left) - using cached odds only", remaining)
        return json.loads(cached["payload"]) if cached else []
    try:
        resp = SESSION.get(f"{ODDS_BASE}/sports/{sport}/odds", timeout=25, params={
            "apiKey": cfg.odds_api_key, "regions": cfg.odds_regions, "markets": "h2h", "oddsFormat": "decimal"})
    except requests.RequestException as exc:
        log.warning("Odds fetch failed for %s: %s", sport, safe_text(str(exc), [cfg.odds_api_key]))
        return json.loads(cached["payload"]) if cached else []
    left = resp.headers.get("x-requests-remaining")
    if left is not None:
        try:
            _ODDS_STATE["remaining"] = int(float(left))
            log.info("Odds API credits remaining: %s", left)
        except ValueError:
            pass
    if not resp.ok:
        log.warning("Odds API error %s for %s: %s", resp.status_code, sport, resp.text[:150])
        return json.loads(cached["payload"]) if cached else []
    data = resp.json()
    data = data if isinstance(data, list) else []
    db.execute("INSERT OR REPLACE INTO odds_cache(sport_key, fetched_at, payload) VALUES(?,?,?)",
               (sport, iso(utcnow()), json.dumps(data)))
    db.commit()
    return data


def resolve_events(events: List[dict], resolver: Resolver) -> List[Tuple[dict, str, str, dt.datetime]]:
    out = []
    for ev in events:
        home = resolver.resolve(ev.get("home_team", ""))
        away = resolver.resolve(ev.get("away_team", ""))
        when = parse_iso(ev.get("commence_time"))
        if home[0] == "ok" and away[0] == "ok" and when:
            out.append((ev, home[1], away[1], when))  # type: ignore[arg-type]
    return out


def find_event(home: str, away: str, kickoff: dt.datetime,
               resolved: List[Tuple[dict, str, str, dt.datetime]], tol_hours: float = 6.0) -> Optional[dict]:
    for ev, eh, ea, when in resolved:
        if eh == home and ea == away and abs((when - kickoff).total_seconds()) <= tol_hours * 3600:
            return ev
    return None


def store_snapshot(db: sqlite3.Connection, view: MarketView) -> None:
    db.execute("INSERT OR REPLACE INTO odds_snapshots(event_id, ts, fair_h, fair_d, fair_a) VALUES(?,?,?,?,?)",
               (view.event_id, iso(utcnow()), *view.fair))
    db.commit()


# =========================================================
# MODEL BUILDING FOR THE UPCOMING FIXTURES
# =========================================================

def build_league_model(lcode: str, cfg: Config, today: dt.date,
                       recent: Sequence[dict]) -> Optional[Tuple[LeagueModel, Resolver]]:
    seasons = recent_season_codes(cfg.train_seasons, today)
    rows = load_league_rows(lcode, cfg, seasons, current_season=seasons[0])
    if len(rows) < 100:
        log.warning("%s: only %d historical matches available - skipped", lcode, len(rows))
        return None
    resolver = Resolver({r.home for r in rows} | {r.away for r in rows})
    seen = {(r.season, r.home, r.away) for r in rows}
    added = 0
    for m in recent:
        if (m.get("competition") or {}).get("code") != lcode or m.get("status") not in {"FINISHED", "AWARDED"}:
            continue
        score = full_time_score(m)
        when = parse_iso(m.get("utcDate"))
        if not score or not when:
            continue
        h, a = resolver.resolve(team_of(m, "home")), resolver.resolve(team_of(m, "away"))
        if h[0] != "ok" or a[0] != "ok":
            continue
        season = season_code_for(when.date())
        key = (season, h[1], a[1])
        if key in seen:
            continue
        seen.add(key)
        rows.append(Row(when.date(), h[1], a[1], score[0], score[1], season))  # type: ignore[arg-type]
        added += 1
    rows.sort(key=lambda r: r.date)
    model = fit_model(rows, today + dt.timedelta(days=1), cfg)
    model.form = build_form([r for r in rows if r.date < today])
    if cfg.h2h_mode != "off":
        try:
            model.h2h = build_h2h(merge_rows(load_h2h_rows(lcode, cfg, today), [r for r in rows if r.date < today]))
        except Exception:
            log.exception("%s: head-to-head history could not be loaded", lcode)
    log.info("%s: model fitted on %d matches (+%d from API), home level %.2f, away level %.2f, rho %.3f",
             lcode, model.n_matches, added, model.level_home, model.level_away, model.rho)
    return model, Resolver(model.teams)


def collect_predictions(db: sqlite3.Connection, cfg: Config, fixtures: List[dict], now: dt.datetime,
                        recent: Sequence[dict], odds_force: bool = False) -> List[dict]:
    by_league: Dict[str, List[dict]] = {}
    for f in fixtures:
        by_league.setdefault(f["competition"]["code"], []).append(f)

    preds: List[dict] = []
    for lcode, items in by_league.items():
        try:
            built = build_league_model(lcode, cfg, now.date(), recent)
        except Exception:
            log.exception("%s: model build failed", lcode)
            continue
        if not built:
            continue
        model, resolver = built
        events = fetch_odds(db, cfg, LEAGUES[lcode]["sport"], force=odds_force)
        resolved_events = resolve_events(events, resolver)
        for f in items:
            kickoff = parse_iso(f.get("utcDate"))
            raw_h, raw_a = team_of(f, "home"), team_of(f, "away")
            rh, ra = resolver.resolve(raw_h), resolver.resolve(raw_a)
            if "unsure" in (rh[0], ra[0]):
                log.warning("%s vs %s: team name not matched safely (%s -> %s %.2f, %s -> %s %.2f); add an alias",
                            raw_h, raw_a, raw_h, rh[1], rh[2], raw_a, ra[1], ra[2])
                continue
            home, away = rh[1], ra[1]          # None = team without data (new to the league)
            pred = model.predict(home, away)
            market = None
            event = None
            if home and away and kickoff:
                event = find_event(home, away, kickoff, resolved_events)
                if event:
                    market = build_market_view(event, cfg, now)
                    if market:
                        store_snapshot(db, market)
            elif kickoff and events:
                log.info("%s vs %s: team without history, odds not matched", raw_h, raw_a)
            pm = pred["p"]
            blend = blend_probs(pm, market.fair if market else None, cfg.model_weight)
            preds.append({
                "match_id": f["id"], "league": lcode, "kickoff": kickoff, "home_raw": raw_h, "away_raw": raw_a,
                "home": home, "away": away, "pm": pm, "lam": pred["lam"], "mu": pred["mu"],
                "low_data": pred["low_data"] or home is None or away is None,
                "market": market, "blend": blend, "event_id": market.event_id if market else None,
            })
            kdate = kickoff.date() if kickoff else now.date()
            fh = form_summary(model, home, kdate, cfg.form_games)
            fa = form_summary(model, away, kdate, cfg.form_games)
            preds[-1].update({"form_h": fh, "form_a": fa, "draw_score": draw_score(blend[1], fh, fa),
                              "exp_goals": pred["lam"] + pred["mu"],
                              "h2h": h2h_summary(model, home, away, kdate, cfg.h2h_years)})
            upsert_prediction(db, preds[-1])
    return preds


# =========================================================
# PICK SELECTION
# =========================================================

def _reason_category(reason: str) -> str:
    for key, label in (("head-to-head", "head-to-head record"), ("win probability", "win probability too low"), ("draw risk", "draw risk"),
                       ("form", "poor form"), ("disagree", "model/market disagree"),
                       ("odds", "odds out of range"), ("too good", "edge too good to be true"),
                       ("favourite", "not the favourite"), ("bookmakers", "too few bookmakers"),
                       ("fair price", "no real price edge"), ("data", "limited data")):
        if key in reason:
            return label
    return "other"


def check_candidate(p: dict, i: int, price: float, ev: float, cfg: Config) -> str:
    """Returns '' if the candidate is a valid bet, otherwise the reason it is rejected."""
    mk: MarketView = p["market"]
    if ev > cfg.max_ev:
        return f"edge {ev:.0%} is too good to be true (limit {cfg.max_ev:.0%})"
    if not (cfg.min_odds <= price <= cfg.max_odds):
        return f"odds {price:.2f} outside {cfg.min_odds:.2f}-{cfg.max_odds:.2f}"
    if p["blend"][i] < cfg.min_win_prob:
        return f"win probability {p['blend'][i]:.0%} below {cfg.min_win_prob:.0%}"
    if mk.n_books < cfg.min_books:
        return f"only {mk.n_books} bookmakers quote it"
    if mk.fair[i] * price - 1.0 < cfg.min_mkt_edge:
        return "best price is not above the market's own fair price"
    gap = abs(p["pm"][i] - mk.fair[i])
    if gap > cfg.max_model_gap:
        return f"model and market disagree by {gap * 100:.0f} points"
    if i == 1:                                  # draw picks skip the team-based checks
        return ""
    if p["low_data"]:
        return "limited data for one of the teams"
    if p["draw_score"] > cfg.max_draw_score:
        return f"draw risk {p['draw_score']:.0%} above {cfg.max_draw_score:.0%}"
    other = 2 if i == 0 else 0
    if cfg.favourite_only and (p["blend"][i] < p["blend"][other] or mk.fair[i] < mk.fair[other]):
        return "backed team is not the favourite for both model and market"
    h = p.get("h2h")
    if cfg.h2h_mode != "off":
        if h and h["n"] >= cfg.min_h2h:
            wins, draws, losses = (h["w"], h["d"], h["l"]) if i == 0 else (h["l"], h["d"], h["w"])
            if cfg.h2h_mode == "unbeaten" and losses > 0:
                return f"head-to-head: backed team lost {losses} of the last {h['n']} meetings"
            if cfg.h2h_mode == "avoid" and losses > wins:
                return "head-to-head record is against the backed team"
        elif cfg.require_h2h_data:
            return "no head-to-head history"
    if cfg.require_form:
        backed, opp = (p["form_h"], p["form_a"]) if i == 0 else (p["form_a"], p["form_h"])
        if backed is None or opp is None:
            return "no recent form data"
        if backed["ppg"] < cfg.min_form_ppg:
            return f"backed team in poor form ({backed['ppg']:.1f} points per game)"
        if backed["ppg"] < opp["ppg"] - cfg.form_tol:
            return "opponent is in clearly better form"
    return ""


def select_picks(preds: List[dict], cfg: Config, already: Iterable[str],
                 rejected: Optional[List[dict]] = None) -> List[dict]:
    """Value bets that pass every validity check. A positive edge alone is not enough: the pick
    needs a decent win probability, a sane price, model and market in agreement, good recent form,
    and a match that is not draw-prone. Rejected candidates are appended to `rejected`."""
    already = set(already)
    picks: List[dict] = []
    for p in preds:
        mk: Optional[MarketView] = p["market"]
        if not mk or p["match_id"] in already:
            continue
        valid, first_reason = [], None
        for i, key in enumerate(OUTCOMES):
            if i == 1 and not cfg.allow_draw_picks:
                continue
            price = mk.best[i]
            ev = p["blend"][i] * price - 1.0
            if ev < cfg.min_ev:
                continue
            why = check_candidate(p, i, price, ev, cfg)
            if why:
                first_reason = first_reason or (why, ev)
                continue
            valid.append({"i": i, "outcome": key, "odds": price, "book": mk.best_book[i], "ev": ev})
        if not valid:
            if first_reason and rejected is not None:
                rejected.append({"pred": p, "reason": first_reason[0], "ev": first_reason[1]})
            continue
        best = max(valid, key=lambda c: (p["blend"][c["i"]], c["ev"]))     # most likely winner first
        i = best["i"]
        h = p.get("h2h")
        backed_h2h = None
        if h and h["n"]:
            backed_h2h = (h["n"], h["w"], h["d"], h["l"]) if i == 0 else (h["n"], h["l"], h["d"], h["w"])
        dominant = bool(backed_h2h and backed_h2h[0] >= cfg.min_h2h and backed_h2h[3] == 0 and backed_h2h[1] >= 2)
        picks.append({**best, "pred": p, "p_model": p["pm"][i], "p_market": mk.fair[i], "p_blend": p["blend"][i],
                      "h2h": backed_h2h, "h2h_dominant": dominant,
                      "edge_mkt": mk.fair[i] * best["odds"] - 1.0,
                      "stake_pct": kelly_stake_pct(p["blend"][i], best["odds"], cfg)})
    picks.sort(key=lambda x: (x["p_blend"] + (cfg.h2h_bonus if x["h2h_dominant"] else 0.0), x["ev"]), reverse=True)
    return picks[:cfg.max_picks]


def mark_notified(db: sqlite3.Connection, match_ids: Iterable[str]) -> None:
    for mid in match_ids:
        db.execute("UPDATE bets SET notified=1 WHERE match_id=?", (mid,))
    db.commit()


def selection_name(pred: dict, outcome: str) -> str:
    return {"H": pred["home_raw"], "D": "Draw", "A": pred["away_raw"]}[outcome]


def save_bet(db: sqlite3.Connection, pick: dict) -> None:
    """Stores a pick. A bet counts as real only after the Telegram message was delivered
    (notified=1); an undelivered earlier row for the same match is replaced."""
    p = pick["pred"]
    db.execute("DELETE FROM bets WHERE match_id=? AND notified=0", (p["match_id"],))
    db.execute(
        """INSERT OR IGNORE INTO bets(match_id, league, kickoff, home, away, outcome, selection, odds, bookmaker,
             p_model, p_market, p_blend, ev, stake_pct, sport_key, event_id, created_at)
           VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (p["match_id"], p["league"], iso(p["kickoff"]), p["home_raw"], p["away_raw"], pick["outcome"],
         selection_name(p, pick["outcome"]), pick["odds"], pick["book"], pick["p_model"], pick["p_market"],
         pick["p_blend"], pick["ev"], pick["stake_pct"], LEAGUES[p["league"]]["sport"], p.get("event_id"),
         iso(utcnow())))
    db.commit()


# =========================================================
# SETTLEMENT
# =========================================================

def settle(db: sqlite3.Connection, cfg: Config) -> Optional[str]:
    now = utcnow()
    pending = db.execute("SELECT * FROM predictions WHERE result IS NULL AND kickoff < ?",
                         (iso(now - dt.timedelta(hours=2)),)).fetchall()
    if not pending:
        return None
    kicks = [parse_iso(r["kickoff"]) for r in pending]
    start = min(kicks).date() - dt.timedelta(days=1)       # type: ignore[union-attr]
    end = max(kicks).date() + dt.timedelta(days=1)         # type: ignore[union-attr]
    try:
        matches, complete = fetch_matches(cfg, start, end)
    except Exception:
        log.exception("Could not fetch results for settlement")
        return None
    by_id = {m["id"]: m for m in matches}
    lines: List[str] = []
    for r in pending:
        m = by_id.get(r["match_id"])
        kick = parse_iso(r["kickoff"])
        score = full_time_score(m) if m and m.get("status") in {"FINISHED", "AWARDED"} else None
        if not score:
            if complete and kick and now - kick > dt.timedelta(days=10):
                db.execute("UPDATE predictions SET result='VOID', settled_at=? WHERE match_id=?", (iso(now), r["match_id"]))
                db.execute("UPDATE bets SET status='VOID', profit=0, settled_at=? WHERE match_id=? AND status='PENDING'",
                           (iso(now), r["match_id"]))
            continue
        hg, ag = score
        outcome = "H" if hg > ag else ("A" if ag > hg else "D")
        oi = OUTCOME_INDEX[outcome]
        pm = (r["pm_h"], r["pm_d"], r["pm_a"])
        pb = (r["pb_h"], r["pb_d"], r["pb_a"])
        pk = (r["pk_h"], r["pk_d"], r["pk_a"]) if r["pk_h"] is not None else None
        db.execute(
            """UPDATE predictions SET result=?, home_goals=?, away_goals=?, settled_at=?,
                 rps_model=?, rps_market=?, rps_blend=?, ll_model=?, ll_market=?, ll_blend=? WHERE match_id=?""",
            (outcome, hg, ag, iso(now), rps(pm, oi), rps(pk, oi) if pk else None, rps(pb, oi),
             log_loss(pm, oi), log_loss(pk, oi) if pk else None, log_loss(pb, oi), r["match_id"]))
        db.execute("DELETE FROM bets WHERE match_id=? AND notified=0", (r["match_id"],))
        bet = db.execute("SELECT * FROM bets WHERE match_id=? AND status='PENDING' AND notified=1", (r["match_id"],)).fetchone()
        if bet:
            won = bet["outcome"] == outcome
            profit = (bet["odds"] - 1.0) if won else -1.0
            clv = None
            snap = db.execute("SELECT fair_h, fair_d, fair_a FROM odds_snapshots WHERE event_id=? AND ts<? "
                              "ORDER BY ts DESC LIMIT 1", (bet["event_id"], r["kickoff"])).fetchone()
            if snap:
                close = (snap["fair_h"], snap["fair_d"], snap["fair_a"])[OUTCOME_INDEX[bet["outcome"]]]
                clv = bet["odds"] * close - 1.0
            db.execute("UPDATE bets SET status=?, profit=?, clv=?, settled_at=? WHERE id=?",
                       ("WON" if won else "LOST", profit, clv, iso(now), bet["id"]))
            lines.append(f"{'✅' if won else '❌'} {html.escape(bet['home'])} {hg}-{ag} {html.escape(bet['away'])}"
                         f" — {html.escape(bet['selection'])} @ {bet['odds']:.2f}")
    db.commit()
    if not lines:
        return None
    return "📊 <b>SETTLED BETS</b>\n" + "\n".join(lines) + "\n\n" + record_text(db)


def record_text(db: sqlite3.Connection) -> str:
    s = bet_stats(db)
    parts = [f"Record: {s['wins']}/{s['n']} won · {s['profit']:+.2f} units flat · ROI {s['roi']:+.1f}%"
             f" · open bets {s['pending']}"]
    if s["clv_n"]:
        parts.append(f"Avg closing-line value: {s['clv']:+.1f}% over {s['clv_n']} bets")
    m = model_stats(db)
    if m and m["n"] >= 5:
        parts.append(f"RPS over {m['n']} matches (lower = better): model {m['rm']:.4f} · market {m['rk']:.4f}"
                     f" · blend {m['rb']:.4f}")
    return "\n".join(parts)


# =========================================================
# MESSAGE FORMATTING / TELEGRAM
# =========================================================

def _form_text(name: str, f: Optional[dict]) -> str:
    if not f:
        return f"{name} n/a"
    return f"{name} {f['string']} ({f['ppg']:.1f} ppg)"


def _h2h_text(h: Optional[tuple], years: int) -> str:
    if not h:
        return "no league meetings on record"
    n, w, d, l = h
    tag = " — unbeaten" if l == 0 and w >= 1 else ""
    return f"last {years}y: {n} meetings, W{w} D{d} L{l}{tag}"


def format_message(preds: List[dict], picks: List[dict], db: sqlite3.Connection, cfg: Config,
                   notices: Sequence[str] = (), rejected: Sequence[dict] = ()) -> str:
    """Only winning picks are posted. Draw-prone matches are left out completely
    (unless SHOW_DRAW_WATCH=1)."""
    tz = get_tz(cfg.timezone)
    today = utcnow().astimezone(tz).date().isoformat()
    lines = [f"🤖 <b>FOOTBALL WINNING PICKS — {today}</b>",
             f"<i>Next {cfg.horizon_hours}h · times in {cfg.timezone}</i>", ""]
    picked_ids = {x["pred"]["match_id"] for x in picks}
    if picks:
        lines.append("💰 <b>Value picks</b> (to win only · all validity checks passed)")
        for n, pick in enumerate(picks, 1):
            p = pick["pred"]
            ko = p["kickoff"].astimezone(tz).strftime("%d %b %H:%M")
            star = " ⭐" if pick.get("h2h_dominant") else ""
            lines += [
                f"{n}. <b>{html.escape(selection_name(p, pick['outcome']))}</b> to win{star} — "
                f"{html.escape(p['home_raw'])} vs {html.escape(p['away_raw'])}",
                f"   {LEAGUES[p['league']]['name']} · {ko}",
                f"   Win probability <b>{pick['p_blend'] * 100:.0f}%</b> (model {pick['p_model'] * 100:.0f}% · "
                f"market {pick['p_market'] * 100:.0f}%)",
                f"   Odds <code>{pick['odds']:.2f}</code> ({html.escape(pick['book'])}) · "
                f"edge <code>{pick['ev'] * 100:+.1f}%</code> · stake <code>{pick['stake_pct']:.2f}%</code> (¼ Kelly)",
                f"   Form: {html.escape(_form_text(p['home_raw'], p.get('form_h')))} · "
                f"{html.escape(_form_text(p['away_raw'], p.get('form_a')))}",
                f"   Head-to-head ({html.escape(selection_name(p, pick['outcome']))}): "
                f"{_h2h_text(pick.get('h2h'), cfg.h2h_years)}",
                f"   Draw risk {p['draw_score'] * 100:.0f}% · expected goals {p['exp_goals']:.1f}",
            ]
        lines.append("")
    else:
        lines += ["No valid winning pick today. A bet needs a positive edge AND a decent win probability, "
                  "agreement between model and market, good recent form, a head-to-head record without "
                  "defeats and low draw risk. Skipping is a valid result.", ""]

    if rejected:
        counts: Dict[str, int] = {}
        for r in rejected:
            label = _reason_category(r["reason"])
            counts[label] = counts.get(label, 0) + 1
        detail = ", ".join(f"{label} ×{n}" for label, n in sorted(counts.items(), key=lambda kv: -kv[1]))
        lines.append(f"🛡️ <i>{len(rejected)} high-edge candidate(s) rejected: {html.escape(detail)}</i>")
        lines.append("")

    draw_prone = [p for p in preds if p.get("draw_score", 0) >= cfg.draw_alert and p["match_id"] not in picked_ids]
    if cfg.show_draw_watch and draw_prone:
        lines.append("⚖️ <b>Draw watch</b> (kept out of the value picks)")
        for p in sorted(draw_prone, key=lambda q: q["draw_score"], reverse=True)[:cfg.max_draw_listed]:
            ko = p["kickoff"].astimezone(tz).strftime("%d %b %H:%M")
            lines.append(f"• {html.escape(p['home_raw'])} v {html.escape(p['away_raw'])} ({ko}): "
                         f"draw {p['blend'][1] * 100:.0f}%")
        lines.append("")

    # predicted winners without a bet: clear favourites only, never draw-prone matches
    skip = picked_ids | {p["match_id"] for p in draw_prone}
    leans = []
    for p in preds:
        if p["match_id"] in skip:
            continue
        i = 0 if p["blend"][0] >= p["blend"][2] else 2
        if p["blend"][i] >= cfg.lean_min_prob and p["blend"][i] > p["blend"][1]:
            leans.append((p["blend"][i], i, p))
    leans.sort(key=lambda t: t[0], reverse=True)
    if leans:
        lines.append("📊 <b>Predicted winners</b> (no bet — no valid price or check failed)")
        for prob, i, p in leans[:cfg.max_listed]:
            ko = p["kickoff"].astimezone(tz).strftime("%d %b %H:%M")
            winner = p["home_raw"] if i == 0 else p["away_raw"]
            lines.append(f"• {html.escape(winner)} to win — {html.escape(p['home_raw'])} v "
                         f"{html.escape(p['away_raw'])} ({ko}): {prob * 100:.0f}%")
        lines.append("")
    for notice in notices:
        lines.append(f"ℹ️ {html.escape(notice)}")
    lines += [record_text(db), "", "<i>Estimates only — no outcome is guaranteed. Bet only what you can afford to lose.</i>"]
    return "\n".join(lines)


def split_message(text: str, limit: int = 3900) -> List[str]:
    chunks, current = [], ""
    for line in text.split("\n"):
        if len(current) + len(line) + 1 > limit and current:
            chunks.append(current)
            current = ""
        current += line + "\n"
    if current.strip():
        chunks.append(current)
    return chunks


def telegram_hint(status: int, description: str) -> str:
    low = (description or "").lower()
    if status in (401, 404):
        return ("Telegram does not recognise the bot token. Copy it again from @BotFather "
                "(/mybots -> your bot -> API Token, or /revoke for a fresh one). Paste ONLY the token "
                "(like 123456789:AAH...), with no 'bot' prefix, quotes or spaces, into TELEGRAM_BOT_TOKEN.")
    if status == 400 and "chat not found" in low:
        return ("Chat not found: TELEGRAM_CHAT_IDS is wrong, or you have not opened your bot and pressed Start "
                "(for a group: add the bot to the group first; group ids start with a minus sign).")
    if status == 403:
        return "The bot may not write to that chat: press Start in the bot's chat, or add it to the group."
    if status == 429:
        return "Telegram rate limit: wait a minute and run again."
    return ""


def send_telegram(cfg: Config, text: str, dry_run: bool = False) -> bool:
    if dry_run:
        print(re.sub(r"<[^>]+>", "", html.unescape(text)))
        return True
    if not cfg.telegram_token or not cfg.chat_ids:
        log.error("TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_IDS are not set")
        return False
    ok = True
    for chunk in split_message(text):
        for chat in cfg.chat_ids:
            try:
                resp = SESSION.post(f"https://api.telegram.org/bot{cfg.telegram_token}/sendMessage", timeout=20,
                                    json={"chat_id": chat, "text": chunk, "parse_mode": "HTML",
                                          "disable_web_page_preview": True})
                if not resp.ok:
                    log.error("Telegram error %s: %s", resp.status_code, resp.text[:200])
                    hint = telegram_hint(resp.status_code, resp.text)
                    if hint:
                        log.error("HINT: %s", hint)
                    ok = False
            except requests.RequestException as exc:
                log.error("Telegram request failed: %s", safe_text(str(exc), [cfg.telegram_token]))
                ok = False
    return ok


# =========================================================
# COMMANDS
# =========================================================

def fetch_upcoming(cfg: Config, now: dt.datetime) -> Tuple[List[dict], bool]:
    days = cfg.horizon_hours // 24 + 1
    matches, complete = fetch_matches(cfg, now.date(), now.date() + dt.timedelta(days=days))
    horizon = now + dt.timedelta(hours=cfg.horizon_hours)
    fixtures = []
    for m in matches:
        kickoff = parse_iso(m.get("utcDate"))
        if m.get("status") == "SCHEDULED" and kickoff and now + dt.timedelta(minutes=30) < kickoff <= horizon:
            fixtures.append(m)
    return fixtures, complete


def fetch_recent(cfg: Config, now: dt.datetime) -> List[dict]:
    if not cfg.use_recent_api:
        return []
    try:
        matches, _ = fetch_matches(cfg, now.date() - dt.timedelta(days=cfg.recent_days), now.date())
        return matches
    except Exception:
        log.exception("Could not fetch recent results (continuing with CSV data only)")
        return []


def run_daily(cfg: Config, dry_run: bool = False) -> bool:
    """Returns True if everything worked (message delivered), False otherwise (used as exit code)."""
    db = connect_db(cfg.db_path)
    now = utcnow()
    report = settle(db, cfg)
    if report:
        send_telegram(cfg, report, dry_run)

    notices: List[str] = []
    try:
        fixtures, complete = fetch_upcoming(cfg, now)
        if not complete:
            notices.append("Fixture list may be incomplete (API request failed).")
    except RuntimeError as exc:
        log.error("%s", exc)
        send_telegram(cfg, "🤖 <b>FOOTBALL PREDICTOR</b>\n⚠️ " + html.escape(str(exc)), dry_run)
        return False
    except Exception:
        log.exception("Could not fetch fixtures")
        send_telegram(cfg, "🤖 <b>FOOTBALL PREDICTOR</b>\n⚠️ Could not load fixtures. Check the logs and API keys.", dry_run)
        return False
    if not fixtures:
        return send_telegram(cfg, "🤖 <b>FOOTBALL PREDICTOR</b>\nNo upcoming fixtures in the window.\n\n" + record_text(db), dry_run)

    recent = fetch_recent(cfg, now)
    preds = collect_predictions(db, cfg, fixtures, now, recent)
    if not cfg.odds_api_key:
        notices.append("ODDS_API_KEY not set: model-only view, no value bets.")
    already = {r["match_id"] for r in db.execute("SELECT match_id FROM bets WHERE notified=1").fetchall()}
    rejected: List[dict] = []
    picks = select_picks(preds, cfg, already, rejected)
    for r in rejected:
        log.info("Rejected %s vs %s (edge %+.0f%%): %s", r["pred"]["home_raw"], r["pred"]["away_raw"],
                 r["ev"] * 100, r["reason"])
    if not dry_run:
        for pick in picks:
            save_bet(db, pick)
    unmatched = len(fixtures) - len(preds)
    if unmatched > 0:
        notices.append(f"{unmatched} fixture(s) skipped (no history or unsafe name match); see log.")
    open_bets = db.execute("SELECT * FROM bets WHERE status='PENDING' AND kickoff > ? ORDER BY kickoff",
                           (iso(now),)).fetchall()
    sent_before = [b for b in open_bets if b["match_id"] in already]
    if sent_before:
        notices.append("Still open from earlier: " + "; ".join(
            f"{b['selection']} @ {b['odds']:.2f}" for b in sent_before[:5]))
    delivered = send_telegram(cfg, format_message(preds, picks, db, cfg, notices, rejected), dry_run)
    if dry_run:
        return True
    if delivered:
        mark_notified(db, [pk["pred"]["match_id"] for pk in picks])
    elif picks:
        log.error("The message was NOT delivered, so %d pick(s) are not recorded as sent and will be "
                  "offered again on the next run. Fix Telegram first: python football_predictor.py telegram", len(picks))
    return delivered


def run_settle(cfg: Config, dry_run: bool = False) -> None:
    db = connect_db(cfg.db_path)
    report = settle(db, cfg)
    send_telegram(cfg, report or "Nothing to settle yet.\n\n" + record_text(db), dry_run)


def run_snapshot(cfg: Config) -> None:
    """Refresh odds for matches that kick off soon and store fair-probability snapshots.
    Run this a few hours before kickoff (cron) to measure closing-line value."""
    db = connect_db(cfg.db_path)
    now = utcnow()
    rows = db.execute("SELECT * FROM predictions WHERE result IS NULL AND kickoff > ? AND kickoff < ? "
                      "AND home_csv IS NOT NULL AND away_csv IS NOT NULL",
                      (iso(now), iso(now + dt.timedelta(hours=36)))).fetchall()
    by_sport: Dict[str, List[sqlite3.Row]] = {}
    for r in rows:
        by_sport.setdefault(r["sport_key"], []).append(r)
    for sport, items in by_sport.items():
        resolver = Resolver({r["home_csv"] for r in items} | {r["away_csv"] for r in items})
        resolved = resolve_events(fetch_odds(db, cfg, sport, force=True), resolver)
        for r in items:
            event = find_event(r["home_csv"], r["away_csv"], parse_iso(r["kickoff"]), resolved)  # type: ignore[arg-type]
            view = build_market_view(event, cfg, now) if event else None
            if view:
                store_snapshot(db, view)
                log.info("Snapshot stored: %s vs %s", r["home"], r["away"])


def run_telegram_test(cfg: Config) -> None:
    """Checks the bot token (getMe) and sends a short test message to every chat id."""
    token = cfg.telegram_token
    print("Token format : " + ("looks right" if TOKEN_FORMAT.match(token or "") else
          "does NOT look like a Telegram token (expected digits:letters, ~46 characters)"
          f" - yours has {len(token)} characters"))
    print(f"Chat ids     : {', '.join(cfg.chat_ids) or 'none'}")
    if not token:
        print("TELEGRAM_BOT_TOKEN is empty.")
        return
    try:
        resp = SESSION.get(f"https://api.telegram.org/bot{token}/getMe", timeout=20)
    except requests.RequestException as exc:
        print("Could not reach Telegram:", safe_text(str(exc), [token]))
        return
    if not resp.ok:
        print(f"getMe failed ({resp.status_code}). " + telegram_hint(resp.status_code, resp.text))
        return
    me = resp.json().get("result", {})
    print(f"Token OK     : bot @{me.get('username')} ({me.get('first_name')})")
    for chat in cfg.chat_ids:
        try:
            r = SESSION.post(f"https://api.telegram.org/bot{token}/sendMessage", timeout=20,
                             json={"chat_id": chat, "text": "✅ Football bot connected - test message."})
        except requests.RequestException as exc:
            print(f"  chat {chat}: request failed:", safe_text(str(exc), [token]))
            continue
        print(f"  chat {chat}: " + ("test message sent" if r.ok else
              f"failed ({r.status_code}). " + telegram_hint(r.status_code, r.text)))


def run_leagues(cfg: Config) -> None:
    """Shows which PitchAPI leagues were matched to PL / ELC / PD / SA / BL1 / FL1 / DED / PPL."""
    mapping = pitch_league_map(cfg, verbose=True)
    print("\nUsing:")
    for lid, code in mapping.items():
        print(f"  {code:4} -> {lid}")
    missing = [c for c in LEAGUES if c not in mapping.values()]
    if missing:
        print("\nNot matched: " + ", ".join(missing) +
              "\nSet them by hand in .env, e.g.  PITCHAPI_LEAGUE_IDS=PL=l_xxxxx,ELC=l_yyyyy")


def run_names(cfg: Config) -> None:
    """Shows how every upcoming team name is resolved - use it to spot missing aliases."""
    now = utcnow()
    fixtures, _ = fetch_upcoming(cfg, now)
    by_league: Dict[str, set] = {}
    for f in fixtures:
        by_league.setdefault(f["competition"]["code"], set()).update([team_of(f, "home"), team_of(f, "away")])
    for lcode, names in by_league.items():
        seasons = recent_season_codes(cfg.train_seasons, now.date())
        rows = load_league_rows(lcode, cfg, seasons, current_season=seasons[0])
        resolver = Resolver({r.home for r in rows} | {r.away for r in rows})
        print(f"\n== {LEAGUES[lcode]['name']} ==")
        for name in sorted(names):
            status, cand, score = resolver.resolve(name)
            print(f"  {status:6} {name:35} -> {cand}  ({score:.2f})")


# =========================================================
# WALK-FORWARD BACKTEST
# =========================================================

def backtest(cfg: Config, leagues: Sequence[str], seasons: Sequence[str], refit_days: int,
             weights: Sequence[float], min_ev: float, refresh: bool = True) -> None:
    """Fits the model only on data BEFORE each test block, then compares the model with the
    bookmaker closing odds (RPS / log loss) and simulates flat-stake value betting."""
    print(f"Backtest [{cfg.engine} engine] seasons {','.join(seasons)} · refit every {refit_days} days · half-life {cfg.half_life_days:.0f}d")
    totals = {"n": 0, "rps_m": 0.0, "rps_k": 0.0, "ll_m": 0.0, "ll_k": 0.0}
    blend_tot = {w: {"rps": 0.0, "ll": 0.0, "bets": 0, "profit": 0.0} for w in weights}
    bins = [[0, 0.0, 0] for _ in range(10)]
    draw_bins = [[0, 0.0, 0] for _ in range(10)]
    draw_tot = {"n": 0, "draws": 0, "flag_n": 0, "flag_draws": 0}
    h2h_check = {"home": [0, 0.0, 0], "away": [0, 0.0, 0]}      # n, sum of model probability, actual wins
    for lcode in leagues:
        rows = load_league_rows(lcode, cfg, list(seasons), refresh=refresh)
        if len(rows) < 400:
            print(f"{lcode}: not enough data ({len(rows)} rows)")
            continue
        pair_idx = build_h2h(rows)
        warm_season = sorted(seasons)[0]
        test_start = min(r.date for r in rows if r.season != warm_season)
        last_day = max(r.date for r in rows)
        n_l, rps_m, rps_k = 0, 0.0, 0.0
        prev: Optional[LeagueModel] = None
        d0 = test_start
        while d0 <= last_day:
            d1 = d0 + dt.timedelta(days=refit_days)
            train = [r for r in rows if r.date < d0 and (d0 - r.date).days <= 365 * cfg.train_seasons]
            try:
                model = fit_model(train, d0, cfg, init=prev)
            except ValueError:
                d0 = d1
                continue
            prev = model
            for r in rows:
                if not (d0 <= r.date < d1):
                    continue
                market_odds = r.close_sharp or r.close_avg
                if not market_odds:
                    continue
                pm = model.predict(r.home, r.away)["p"]
                pk = devig_power(market_odds)
                oi = 0 if r.hg > r.ag else (2 if r.ag > r.hg else 1)
                totals["n"] += 1
                n_l += 1
                totals["rps_m"] += rps(pm, oi)
                totals["rps_k"] += rps(pk, oi)
                totals["ll_m"] += log_loss(pm, oi)
                totals["ll_k"] += log_loss(pk, oi)
                rps_m += rps(pm, oi)
                rps_k += rps(pk, oi)
                b = min(9, int(pm[0] * 10))                              # calibration of the home-win probability
                bins[b][0] += 1
                bins[b][1] += pm[0]
                bins[b][2] += 1 if oi == 0 else 0
                price_src = r.close_avg or market_odds
                for w in weights:
                    pb = blend_probs(pm, pk, w)
                    blend_tot[w]["rps"] += rps(pb, oi)
                    blend_tot[w]["ll"] += log_loss(pb, oi)
                    # same validity rules as the live bot (home/away only; form is not available here)
                    best_i, best_ev = max(((i, pb[i] * price_src[i] - 1.0) for i in (0, 2)), key=lambda t: t[1])
                    other = 2 if best_i == 0 else 0
                    if (min_ev <= best_ev <= cfg.max_ev
                            and cfg.min_odds <= price_src[best_i] <= cfg.max_odds
                            and pb[best_i] >= cfg.min_win_prob
                            and abs(pm[best_i] - pk[best_i]) <= cfg.max_model_gap
                            and pb[best_i] >= pb[other] and pk[best_i] >= pk[other]
                            and pb[1] <= cfg.max_draw_score):
                        blend_tot[w]["bets"] += 1
                        blend_tot[w]["profit"] += (price_src[best_i] - 1.0) if best_i == oi else -1.0
                cutoff = r.date - dt.timedelta(days=int(365.25 * cfg.h2h_years))
                meet = [x for x in pair_idx.get(tuple(sorted((r.home, r.away))), []) if cutoff <= x[0] < r.date][-10:]
                if len(meet) >= cfg.min_h2h:
                    rec = h2h_from_games(meet, r.home)
                    if rec["l"] == 0 and rec["w"] >= 2:                 # home side unbeaten in the meetings
                        h2h_check["home"][0] += 1
                        h2h_check["home"][1] += pm[0]
                        h2h_check["home"][2] += 1 if oi == 0 else 0
                    elif rec["w"] == 0 and rec["l"] >= 2:               # away side unbeaten in the meetings
                        h2h_check["away"][0] += 1
                        h2h_check["away"][1] += pm[2]
                        h2h_check["away"][2] += 1 if oi == 2 else 0
                db = min(9, max(0, int((pm[1] - 0.10) / 0.03)))      # draw calibration: 10%..40% in 3-point bins
                draw_bins[db][0] += 1
                draw_bins[db][1] += pm[1]
                draw_bins[db][2] += 1 if oi == 1 else 0
                draw_tot["n"] += 1
                draw_tot["draws"] += 1 if oi == 1 else 0
                if pm[1] >= cfg.draw_alert:
                    draw_tot["flag_n"] += 1
                    draw_tot["flag_draws"] += 1 if oi == 1 else 0
            d0 = d1
        if n_l:
            print(f"{lcode:4} {n_l:5d} matches   RPS model {rps_m / n_l:.4f}   market {rps_k / n_l:.4f}")
    n = totals["n"]
    if not n:
        print("No test matches with odds were found.")
        return
    print("\n=== ALL LEAGUES ===")
    print(f"matches: {n}")
    print(f"RPS       model {totals['rps_m'] / n:.4f}   market(close) {totals['rps_k'] / n:.4f}")
    print(f"log loss  model {totals['ll_m'] / n:.4f}   market(close) {totals['ll_k'] / n:.4f}")
    print("\nBlend (w = model weight)   RPS      logloss   valid bets   flat ROI   (live validity rules, no form)")
    for w in weights:
        t = blend_tot[w]
        roi = f"{t['profit'] / t['bets'] * 100:+.1f}%" if t["bets"] else "n/a"
        print(f"  w={w:.2f}               {t['rps'] / n:.4f}   {t['ll'] / n:.4f}    {t['bets']:6d}     {roi}")
    print("\nCalibration of the model's HOME-win probability")
    print("  bin        n    predicted   actual")
    for i, (cnt, psum, hits) in enumerate(bins):
        if cnt:
            print(f"  {i * 10:2d}-{i * 10 + 10:3d}%  {cnt:6d}   {psum / cnt * 100:6.1f}%   {hits / cnt * 100:6.1f}%")
    print("\nDraw prediction (model draw probability vs how often the match really ended level)")
    print("  prob bin       n    predicted   actual")
    for i, (cnt, psum, hits) in enumerate(draw_bins):
        if cnt:
            lo = 10 + i * 3
            print(f"  {lo:2d}-{lo + 3:2d}%    {cnt:6d}   {psum / cnt * 100:6.1f}%   {hits / cnt * 100:6.1f}%")
    if draw_tot["n"]:
        base = draw_tot["draws"] / draw_tot["n"] * 100
        flagged = (draw_tot["flag_draws"] / draw_tot["flag_n"] * 100) if draw_tot["flag_n"] else float("nan")
        print(f"  all matches: {base:.1f}% were draws · matches flagged as draw-prone "
              f"(draw prob >= {cfg.draw_alert * 100:.0f}%): {draw_tot['flag_n']} of them, {flagged:.1f}% were draws")
    print(f"\nHead-to-head check: does 'unbeaten in the last {cfg.h2h_years} years of meetings' win more often than the model expects?")
    for side, label in (("home", "home side unbeaten"), ("away", "away side unbeaten")):
        n_, psum, hits = h2h_check[side]
        if n_:
            print(f"  {label:20} {n_:5d} matches   model expected {psum / n_ * 100:5.1f}%   actually won {hits / n_ * 100:5.1f}%")
        else:
            print(f"  {label:20} no matches (load more seasons with --seasons)")
    print("  If 'actually won' is clearly above 'model expected' over hundreds of matches, head-to-head adds real\n"
          "  information; if they are close, it only mirrors team quality that the ratings already contain.")
    print("\nRead it like this: if the model's RPS is not below the market's, it has no edge to sell.\n"
          "Betting ROI is measured at AVERAGE closing prices (conservative) and is only meaningful with 1000+ bets.")


def missing_settings(cfg: Config, cmd: str, dry_run: bool = False) -> List[str]:
    missing = []
    if cmd in ("run", "settle", "names", "leagues"):
        if cfg.provider == "footballdata":
            if not cfg.football_data_key:
                missing.append("FOOTBALL_DATA_KEY")
        elif not cfg.pitchapi_key:
            missing.append("PITCHAPI_API_KEY")
    if cmd in ("run", "settle") and not dry_run:
        if not cfg.telegram_token:
            missing.append("TELEGRAM_BOT_TOKEN")
        if not cfg.chat_ids:
            missing.append("TELEGRAM_CHAT_IDS")
    return missing


def explain_missing(missing: List[str]) -> None:
    print("\nSetup problem: these settings are empty -> " + ", ".join(missing))
    print(f"\nThe script looks for a file called .env in its own folder:\n    {BASE_DIR}")
    if LOADED_ENV_FILES:
        print("Files that were read: " + ", ".join(str(f) for f in LOADED_ENV_FILES)
              + "\n(they were found, but the keys above are missing or blank inside them)")
    else:
        print("No .env file was found there.")
    print("""
How to fix it (Windows):
  1. In that folder, copy .env.example to a new file named exactly  .env
       PowerShell:  copy .env.example .env
  2. Open .env in Notepad and put the keys after the = signs, no spaces or quotes needed:
       TELEGRAM_BOT_TOKEN=123456:ABC...
       TELEGRAM_CHAT_IDS=123456789
       PITCHAPI_API_KEY=pk_live_...      (free key: pitchapi.dev -> sign in -> dashboard)
       ODDS_API_KEY=your_odds_api_key
  3. Save it. Make sure Windows did not save it as .env.txt (turn on View > File name
     extensions in File Explorer). Run  python football_predictor.py check  to verify.
Alternative for one session (PowerShell):
       $env:PITCHAPI_API_KEY="your_key"; python football_predictor.py run --dry-run
""")


def run_check(cfg: Config) -> None:
    def show(name: str, value: str, required: bool) -> None:
        state = f"set ({len(value)} characters)" if value else ("MISSING" if required else "not set (optional)")
        print(f"  {name:20} {state}")
    print(f"Script folder : {BASE_DIR}")
    print("Config files  : " + (", ".join(str(f) for f in LOADED_ENV_FILES) or "none found"))
    show("TELEGRAM_BOT_TOKEN", cfg.telegram_token, True)
    if cfg.telegram_token and not TOKEN_FORMAT.match(cfg.telegram_token):
        print("                       ^ does not look like a Telegram token (expected 123456789:AAH..., "
              "about 46 characters). Run: python football_predictor.py telegram")
    show("TELEGRAM_CHAT_IDS", ",".join(cfg.chat_ids), True)
    print(f"  {'DATA_PROVIDER':20} {cfg.provider}")
    show("PITCHAPI_API_KEY", cfg.pitchapi_key, cfg.provider != "footballdata")
    show("FOOTBALL_DATA_KEY", cfg.football_data_key, cfg.provider == "footballdata")
    show("ODDS_API_KEY", cfg.odds_api_key, False)
    engine_ok = cfg.engine != "mle" or (np is not None and _scipy_minimize is not None)
    print(f"  {'MODEL_ENGINE':20} {cfg.engine}" + ("" if engine_ok else "  (numpy/scipy not installed: pip install numpy scipy)"))
    print(f"  {'timezone':20} {get_tz(cfg.timezone)}")


# =========================================================
# ENTRY POINT
# =========================================================

def main(argv: Optional[Sequence[str]] = None) -> int:
    global CFG
    for candidate in (BASE_DIR / ".env", BASE_DIR / ".env.txt", Path.cwd() / ".env"):
        load_dotenv(candidate)
    CFG = Config.from_env()
    parser = argparse.ArgumentParser(description="Football 1X2 value predictor")
    sub = parser.add_subparsers(dest="cmd")
    for name in ("run", "settle"):
        p = sub.add_parser(name)
        p.add_argument("--dry-run", action="store_true", help="print instead of sending to Telegram")
    sub.add_parser("snapshot")
    sub.add_parser("names")
    sub.add_parser("leagues", help="show how PitchAPI leagues were matched")
    sub.add_parser("telegram", help="test the Telegram token and chat ids by sending a test message")
    sub.add_parser("check", help="show which settings were found (values are not printed)")
    bt = sub.add_parser("backtest")
    bt.add_argument("--leagues", default="PL,ELC,PD,SA,BL1,FL1,DED,PPL")
    bt.add_argument("--seasons", default="", help="comma list like 2122,2223,2324,2425,2526 (default: last 5)")
    bt.add_argument("--refit-days", type=int, default=14)
    bt.add_argument("--weights", default="0,0.2,0.3,0.5,1")
    bt.add_argument("--min-ev", type=float, default=0.03)
    bt.add_argument("--engine", default="", choices=["", "iterative", "mle", "both"],
                    help="model engine to test (default: MODEL_ENGINE); both = compare the two")
    bt.add_argument("--no-refresh", action="store_true", help="use cached CSV files only")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cmd = args.cmd or "run"
    if cmd == "check":
        run_check(CFG)
        return 0
    if cmd == "telegram":
        run_telegram_test(CFG)
        return 0
    missing = missing_settings(CFG, cmd, getattr(args, "dry_run", False))
    if missing:
        explain_missing(missing)
        return 2
    if cmd == "run":
        return 0 if run_daily(CFG, dry_run=getattr(args, "dry_run", False)) else 1
    elif cmd == "settle":
        run_settle(CFG, dry_run=args.dry_run)
    elif cmd == "snapshot":
        run_snapshot(CFG)
    elif cmd == "names":
        run_names(CFG)
    elif cmd == "leagues":
        run_leagues(CFG)
    elif cmd == "telegram":
        run_telegram_test(CFG)
    elif cmd == "backtest":
        today = utcnow().date()
        seasons = [s for s in args.seasons.split(",") if s] or list(reversed(recent_season_codes(5, today)))
        engines = ["iterative", "mle"] if args.engine == "both" else [args.engine or CFG.engine]
        for engine in engines:
            print(f"\n################ engine: {engine} ################")
            backtest(dataclasses.replace(CFG, engine=engine),
                     [l.strip() for l in args.leagues.split(",") if l.strip() in LEAGUES], seasons,
                     args.refit_days, [float(w) for w in args.weights.split(",")], args.min_ev,
                     refresh=not args.no_refresh)
    return 0


if __name__ == "__main__":
    sys.exit(main())
