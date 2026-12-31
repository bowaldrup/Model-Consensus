"""Live pulls that only work on GitHub (or any computer with open internet): ESPN's BPI/FPI game projections and Kalshi NBA prop prices.
Optional: sportsbook props from The Odds API when an ODDS_API_KEY secret is set. Anything that fails is skipped and named in data/live.json."""
import json, os, re, time, datetime as dt, urllib.request, urllib.parse
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from props import nm
PATH = dict(nba='basketball/leagues/nba', cbb='basketball/leagues/mens-college-basketball', nfl='football/leagues/nfl', cfb='football/leagues/college-football')
K = 'https://external-api.kalshi.com/trade-api/v2/markets'
SER = {'nba': dict(pts='KXNBAPTS', reb='KXNBAREB', ast='KXNBAAST', tpm='KXNBA3PT')}
ODDS = {'nba': ('basketball_nba', dict(player_points='pts', player_rebounds='reb', player_assists='ast', player_threes='tpm', player_points_rebounds_assists='pra')),
        'nfl': ('americanfootball_nfl', dict(player_pass_yds='pyd', player_rush_yds='ryd', player_reception_yds='recyd', player_receptions='rec', player_pass_tds='ptd'))}
def get(u, **q):
    if q: u += '?'+urllib.parse.urlencode(q)
    for i in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'model-consensus'}), timeout=25) as r: return json.load(r)
        except Exception as e:
            if i == 2 or getattr(e, 'code', 0) in (401, 403, 404): raise
            time.sleep(2**i)
def espn(s, eid):
    """(home margin, total) from ESPN's own model, or None."""
    try: j = get(f'https://sports.core.api.espn.com/v2/sports/{PATH[s]}/events/{eid}/competitions/{eid}/predictor')
    except Exception: return None
    for k, sign in (('homeTeam', 1), ('awayTeam', -1)):
        v = {x['name']: x.get('value') for x in (j.get(k) or {}).get('statistics', [])}
        if v.get('teamPredPtDiff') is not None:
            t = (v.get('teamExpectedPts') or 0)+(v.get('oppExpectedPts') or 0); return round(sign*v['teamPredPtDiff'], 2), round(t, 1) if t else None
def kalshi(series):
    out, cur = [], ''
    while True:
        r = get(K, series_ticker=series, status='open', limit=1000, **({'cursor': cur} if cur else {})); out += r.get('markets', []); cur = r.get('cursor')
        if not cur: return out
def main():
    L = dict(at=dt.datetime.now(dt.timezone.utc).isoformat(timespec='minutes'), espn={}, props=[], notes=[])
    ids = {s: pd.read_csv(f'data/{s}_next.csv').id.astype(str).tolist() for s in ('nba', 'cbb', 'cfb')}
    g = pd.read_csv('data/games.csv', low_memory=False); g = g[g.home_score.isna() & g.spread_line.notna()]; ids['nfl'] = g.espn.astype(int).astype(str).tolist(); nid = dict(zip(ids['nfl'], g.game_id))
    for s, e in ids.items():
        with ThreadPoolExecutor(5) as ex: r = list(ex.map(lambda i: espn(s, i), e))
        L['espn'].update({nid.get(i, i): v for i, v in zip(e, r) if v}); L['notes'].append(f"ESPN {s.upper()}: {sum(v is not None for v in r)} of {len(e)} games")
    for sp, m in SER.items():
        for st, ser in m.items():
            try: ms = kalshi(ser)
            except Exception as e: L['notes'].append(f'Kalshi {st}: failed ({e})'); continue
            n = 0
            for x in ms:
                b, a, k = x.get('yes_bid_dollars'), x.get('yes_ask_dollars'), x.get('floor_strike'); d = re.search(r'-(\d\d)([A-Z]{3})(\d\d)', x['event_ticker'])
                if not (b and a and k is not None and d and 0 < float(b) < float(a) < 1 and float(a)-float(b) <= .06): continue
                b, a = float(b), float(a); fee = lambda p: .07*p*(1-p); n += 1
                L['props'].append(dict(sport=sp, date=dt.datetime.strptime(''.join(d.groups()).title(), '%y%b%d').date().isoformat(), k=nm(re.split(r':| \d+\+', x.get('yes_sub_title') or x['title'])[0]), stat=st, line=float(k), oc=round(a+fee(a), 4), uc=round(1-b+fee(b), 4), book='Kalshi'))
            L['notes'].append(f'Kalshi NBA {st}: {n} priced lines')
    key = os.environ.get('ODDS_API_KEY')
    if not key: L['notes'].append('No ODDS_API_KEY secret, so sportsbook prop prices were skipped')
    else:
        B = 'https://api.the-odds-api.com/v4/sports/'; dc = lambda o: 1/(1+o/100) if o > 0 else 1/(1+100/-o)
        for sp, (sk, mk) in ODDS.items():
            try:
                now = dt.datetime.now(dt.timezone.utc)
                for ev in get(B+sk+'/events', apiKey=key):
                    t = dt.datetime.fromisoformat(ev['commence_time'].replace('Z', '+00:00'))
                    if not now < t < now+dt.timedelta(hours=30 if sp == 'nba' else 96): continue
                    best = {}
                    for bk in get(f"{B}{sk}/events/{ev['id']}/odds", apiKey=key, regions='us', markets=','.join(mk), oddsFormat='american').get('bookmakers', []):
                        for m in bk['markets']:
                            pr = {}
                            for o in m['outcomes']: pr.setdefault((nm(o['description']), o.get('point')), {})[o['name']] = dc(o['price'])
                            for (who, ln), v in pr.items():
                                if ln is None or len(v) < 2: continue
                                q = best.setdefault((who, mk[m['key']], ln), dict(oc=9, uc=9, n=0)); q['n'] += 1; q['oc'] = min(q['oc'], v['Over']); q['uc'] = min(q['uc'], v['Under'])
                    day = (t-dt.timedelta(hours=6)).date().isoformat()
                    L['props'] += [dict(sport=sp, date=day, k=w, stat=st, line=ln, oc=round(q['oc'], 4), uc=round(q['uc'], 4), book=f"best of {q['n']} books") for (w, st, ln), q in best.items()]
                L['notes'].append(f'Odds API {sp.upper()} props loaded')
            except Exception as e: L['notes'].append(f'Odds API {sp}: failed ({type(e).__name__} {getattr(e, "code", "")})')
    json.dump(L, open('data/live.json', 'w')); print('\n'.join(L['notes']))
if __name__ == '__main__': main()
