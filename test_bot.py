"""Offline tests (no network, no API keys). Run:  python tests/test_bot.py"""
import datetime as dt
import math
import random
import statistics
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import football_predictor as fp  # noqa: E402


def _pois(lam, rnd):
    limit, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rnd.random()
        if p <= limit:
            return k
        k += 1


def test_model_recovers_strengths():
    rnd = random.Random(5)
    teams = [f"T{i:02d}" for i in range(20)]
    att = {t: math.exp(rnd.gauss(0, 0.3)) for t in teams}
    dfc = {t: math.exp(rnd.gauss(0, 0.3)) for t in teams}
    rows = []
    for season, year in (("2324", 2023), ("2425", 2024), ("2526", 2025)):
        for h in teams:
            for a in teams:
                if h != a:
                    day = dt.date(year, 8, 12) + dt.timedelta(days=rnd.randint(0, 270))
                    rows.append(fp.Row(day, h, a, _pois(1.55 * att[h] * dfc[a], rnd),
                                       _pois(1.2 * att[a] * dfc[h], rnd), season))
    rows.sort(key=lambda r: r.date)
    as_of = rows[-1].date + dt.timedelta(days=1)
    truth = [math.log(att[t]) for t in teams]
    engines = [fp.fit_league(rows, as_of, 3000)]
    if fp.np is not None:
        engines.append(fp.fit_league_mle(rows, as_of, 3000))
    for model in engines:
        assert statistics.correlation(truth, [math.log(model.att[t]) for t in teams]) > 0.9
        probs = model.predict("T00", "T01")["p"]
        assert abs(sum(probs) - 1) < 1e-9
        form = fp.build_form(rows)
        model.form = form
        assert fp.form_summary(model, "T00", as_of) is not None


def test_market_maths():
    fair = fp.devig_power((2.0, 3.4, 4.2))
    assert abs(sum(fair) - 1) < 1e-9 and fair[0] > fair[1] > fair[2]
    assert fp.rps((1, 0, 0), 0) == 0
    assert abs(fp.rps((1 / 3, 1 / 3, 1 / 3), 1) - 1 / 9) < 1e-9
    assert fp.kelly_stake_pct(0.5, 2.2, fp.Config()) > 0
    assert fp.kelly_stake_pct(0.4, 2.0, fp.Config()) == 0


def test_name_resolver():
    resolver = fp.Resolver(["Man United", "Man City", "Wolves", "Nott'm Forest", "Brighton", "QPR",
                            "West Brom", "Sheffield United", "Sheffield Weds", "Leeds"])
    expected = {"Manchester United FC": "Man United", "Wolverhampton Wanderers FC": "Wolves",
                "Nottingham Forest FC": "Nott'm Forest", "Brighton & Hove Albion FC": "Brighton",
                "Queens Park Rangers FC": "QPR", "West Bromwich Albion FC": "West Brom",
                "Sheffield Wednesday FC": "Sheffield Weds", "Leeds United FC": "Leeds"}
    for raw, wanted in expected.items():
        assert resolver.resolve(raw)[1] == wanted, raw


def _market(fair, best, books=5):
    return fp.MarketView("e", tuple(fair), tuple(best), ("A", "B", "C"), books, True)


def _form(ppg, draw_rate=0.25):
    return {"string": "WWDLW", "ppg": ppg, "gf": 1.6, "ga": 1.0, "draw_rate": draw_rate, "rest": 6, "n": 6}


def _pred(mid, home, away, pm, pk, blend, best, fh=1.9, fa=1.0, low=False, books=5, dscore=None):
    p = {"match_id": mid, "league": "PL", "kickoff": dt.datetime(2026, 12, 13, 15, tzinfo=dt.timezone.utc),
         "home_raw": home, "away_raw": away, "home": home, "away": away, "pm": tuple(pm), "blend": tuple(blend),
         "market": _market(pk, best, books), "low_data": low, "event_id": "e",
         "form_h": _form(fh), "form_a": _form(fa), "exp_goals": 2.6}
    p["draw_score"] = dscore if dscore is not None else fp.draw_score(blend[1], p["form_h"], p["form_a"])
    return p


def test_validity_rules():
    cfg = fp.Config()
    good = _pred("m1", "Good", "Vis", (.55, .24, .21), (.52, .26, .22), (.53, .25, .22), (2.06, 3.8, 4.5))
    longshot = _pred("m2", "Fio", "Cag", (.50, .21, .29), (.60, .21, .19), (.58, .20, .22), (1.5, 4.5, 5.4))
    drawy = _pred("m3", "Draw", "Lvl", (.45, .30, .25), (.43, .30, .27), (.44, .30, .26), (2.4, 3.3, 3.5), dscore=.31)
    poor = _pred("m4", "Bad", "Opp", (.50, .26, .24), (.49, .26, .25), (.49, .26, .25), (2.2, 3.5, 3.4), fh=0.6)
    gap = _pred("m5", "Gap", "City", (.58, .24, .18), (.47, .27, .26), (.49, .26, .25), (2.2, 3.5, 3.4))
    few = _pred("m6", "Few", "Bk", (.53, .25, .22), (.52, .26, .22), (.53, .25, .22), (2.06, 3.8, 4.5), books=2)
    rejected = []
    picks = fp.select_picks([good, longshot, drawy, poor, gap, few], cfg, set(), rejected)
    assert [p["pred"]["match_id"] for p in picks] == ["m1"]
    why = {r["pred"]["match_id"]: r["reason"] for r in rejected}
    assert "too good" in why["m2"] and "draw risk" in why["m3"] and "form" in why["m4"]
    assert "disagree" in why["m5"] and "bookmakers" in why["m6"]
    assert fp.select_picks([good], cfg, {"m1"}) == []          # already sent


def _h2h(w, d, l, n=None):
    return {"n": n or (w + d + l), "w": w, "d": d, "l": l, "string": "W" * w + "D" * d + "L" * l, "since": 2018}


def test_head_to_head_summary_and_rules():
    # City (home) vs Ipswich: 5 league meetings, City never lost
    day = dt.date(2020, 9, 1)
    games = [(day + dt.timedelta(days=365 * i), "City" if i % 2 == 0 else "Ipswich", hg, ag)
             for i, (hg, ag) in enumerate([(3, 0), (0, 2), (2, 2), (1, 4), (4, 1)])]
    model = fp.LeagueModel(att={}, dfc={}, games={}, level_home=1.5, level_away=1.2, rho=-0.05, n_matches=0)
    model.h2h = {("City", "Ipswich"): games}
    h = fp.h2h_summary(model, "City", "Ipswich", dt.date(2026, 12, 12), 10)
    assert (h["n"], h["w"], h["d"], h["l"]) == (5, 4, 1, 0), h
    assert fp.h2h_summary(model, "City", "Ipswich", dt.date(2026, 12, 12), 5)["n"] < 5      # shorter window, fewer meetings
    assert fp.h2h_summary(model, None, "Ipswich", dt.date(2026, 12, 12)) is None
    cfg = fp.Config()                                   # default mode = unbeaten
    base = dict(pm=(.55, .24, .21), pk=(.52, .26, .22), blend=(.53, .25, .22), best=(2.06, 3.8, 4.5))
    clean = _pred("h1", "City", "Ipswich", **base)
    clean["h2h"] = _h2h(4, 1, 0)
    lost = _pred("h2", "Home2", "Away2", **base)
    lost["h2h"] = _h2h(3, 0, 1)
    nodata = _pred("h3", "Home3", "Away3", **base)
    nodata["h2h"] = None
    rejected = []
    picks = fp.select_picks([clean, lost, nodata], cfg, set(), rejected)
    ids = [p["pred"]["match_id"] for p in picks]
    assert ids[0] == "h1" and "h3" in ids and "h2" not in ids          # unbeaten ranked first, a defeat is rejected
    assert picks[0]["h2h_dominant"] and "head-to-head" in rejected[0]["reason"]
    cfg.require_h2h_data = True
    assert "h3" not in [p["pred"]["match_id"] for p in fp.select_picks([nodata], cfg, set())]
    cfg2 = fp.Config(h2h_mode="avoid")                                  # one defeat is fine if wins outnumber losses
    assert fp.select_picks([lost], cfg2, set())
    cfg3 = fp.Config(h2h_mode="off")
    assert fp.select_picks([lost], cfg3, set())


def test_message_has_all_sections():
    cfg = fp.Config()
    db = fp.connect_db(Path(tempfile.mkdtemp()) / "sub" / "t.db")
    fp.utcnow = lambda: dt.datetime(2026, 12, 12, 5, tzinfo=dt.timezone.utc)
    good = _pred("m1", "Good", "Vis", (.55, .24, .21), (.52, .26, .22), (.53, .25, .22), (2.06, 3.8, 4.5))
    drawy = _pred("m3", "Draw", "Lvl", (.45, .30, .25), (.43, .30, .27), (.44, .30, .26), (2.4, 3.3, 3.5), dscore=.31)
    rejected = []
    picks = fp.select_picks([good, drawy], cfg, set(), rejected)
    text = fp.format_message([good, drawy], picks, db, cfg, [], rejected)
    assert "Value picks" in text and "to win" in text and "Form:" in text and "Head-to-head" in text
    assert "rejected" in text
    assert "Draw watch" not in text and "Draw v Lvl" not in text
    cfg.show_draw_watch = True
    assert "Draw watch" in fp.format_message([good, drawy], picks, db, cfg, [], rejected)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("ALL TESTS PASSED")
