"""Builds data/odds.csv (Kalshi price just before tip) and data/stats.csv (ESPN box scores).
Only fetches days it doesn't have yet, so it is safe to run daily. No API key needed.
  python collect_nba.py 2026-10-20"""
from concurrent.futures import ThreadPoolExecutor
import threading, sys, os, re, csv, time, json, unicodedata, datetime as dt, urllib.request, urllib.parse, urllib.error
K = 'https://external-api.kalshi.com/trade-api/v2'
E = 'https://site.api.espn.com/apis/site/v2/sports/basketball/nba'
SERIES = dict(PTS='KXNBAPTS', REB='KXNBAREB', AST='KXNBAAST', FG3='KXNBA3PT')   # check names at kalshi.com if a stat returns 0
OC = ['date','event','name','stat','line','over_cost','under_cost','width','price_time','result']
SC = ['date','game','tip','player_id','name','team','home','spread','total','MIN','PTS','REB','AST','FG3']

RATE, LOCK, NEXT = 10, threading.Lock(), [0.]      # Kalshi calls per second, shared by every thread
def pace():
    with LOCK: t = max(NEXT[0], time.monotonic()); NEXT[0] = t+1/RATE
    time.sleep(max(0, t-time.monotonic()))
def get(url, **q):
    if q: url += '?' + urllib.parse.urlencode(q)
    for n in range(9):
        if url.startswith(K): pace()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent':'edge-finder'}), timeout=30) as r: return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code not in (429,500,502,503) or n == 8: raise
        except (urllib.error.URLError, TimeoutError):
            if n == 8: raise
        time.sleep(min(2**n, 30))
def norm(s):
    s = unicodedata.normalize('NFKD', s).encode('ascii','ignore').decode().lower()
    s = re.sub(r"[^a-z ]", '', s.replace('-', ' ')); return re.sub(r'\s+(jr|sr|ii|iii|iv)$', '', s.strip())
def fee(p): return .07*p*(1-p)          # Kalshi's general taker fee; confirm on their fee schedule
def ts(s): return int(dt.datetime.fromisoformat(s.replace('Z','+00:00')).timestamp())
def load(p):
    return list(csv.DictReader(open(p, encoding='utf8'))) if os.path.exists(p) else []
def save(p, cols, rows):
    with open(p, 'w', newline='', encoding='utf8') as f: w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(rows)

def espn_day(day):
    out = []
    for ev in get(E+'/scoreboard', dates=day.strftime('%Y%m%d'), limit=50).get('events', []):
        c = ev['competitions'][0]
        if not c['status']['type'].get('completed') or ev.get('season',{}).get('type') == 1: continue
        s = get(E+'/summary', event=ev['id']); pc = (s.get('pickcenter') or [{}])[0]
        home = next(t['team']['id'] for t in c['competitors'] if t['homeAway']=='home')
        for tm in s.get('boxscore',{}).get('players', []):
            for st in tm['statistics'][:1]:
                nm = st['names']
                for a in st['athletes']:
                    if a.get('didNotPlay') or not a.get('stats'): continue
                    v = dict(zip(nm, a['stats'])); h = int(tm['team']['id']==home); sp = pc.get('spread')
                    if v.get('MIN') in (None,'--','0'): continue
                    out.append(dict(date=day.isoformat(), game=ev['id'], tip=ev['date'], player_id=a['athlete']['id'], name=a['athlete']['displayName'], team=tm['team']['abbreviation'], home=h,
                        spread='' if sp is None else (-sp if h else sp),   # positive = this player's team is favored
                        total=pc.get('overUnder') or '', MIN=v['MIN'], PTS=v['PTS'], REB=v['REB'], AST=v['AST'], FG3=v['3PT'].split('-')[0]))
    return out

ARCH = {}
def markets(series, days):
    """Settled markets, live tier then archive, for the wanted days."""
    out = {}; t0, t1 = (int(dt.datetime.combine(d, dt.time(), dt.timezone.utc).timestamp()) for d in (min(days), max(days)+dt.timedelta(4)))
    tiers = [('/markets', dict(status='settled', min_settled_ts=t0, max_settled_ts=t1))]
    if t0 < ts(get(K+'/historical/cutoff')['market_settled_ts']): tiers.append(('/historical/markets', {}))   # archive only when needed
    for path, q in tiers:
        old = path != '/markets'; cur = ''; ms = ARCH.get(series, []) if old else []
        while not (old and series in ARCH):                # the archive can't be filtered by date, so read it once per run
            r = get(K+path, series_ticker=series, limit=1000, **q, **({'cursor':cur} if cur else {}))
            ms += r.get('markets', []); cur = r.get('cursor')
            if not cur: break
        if old: ARCH[series] = ms
        print(path, series, len(ms), flush=True)
        if True:
            for m in ms:
                x = re.search(r'-(\d\d)([A-Z]{3})(\d\d)', m['event_ticker'])
                if not x or m.get('floor_strike') is None or m.get('result') not in ('yes','no'): continue
                d = dt.datetime.strptime(''.join(x.groups()).title(), '%y%b%d').date()
                if d in days: m['_d'] = d; m['_old'] = path != '/markets'; out.setdefault(m['ticker'], m)
    return list(out.values())
def quote(cs, tip):
    """Last two-sided quote strictly before tip."""
    for c in sorted(cs, key=lambda c: -c['end_period_ts']):
        if c['end_period_ts'] >= tip: continue
        b, a = (c[k].get('close_dollars', c[k].get('close')) for k in ('yes_bid','yes_ask'))
        if b and a and 0 < float(b) < float(a) < 1: return float(b), float(a), c['end_period_ts']

def main(start):
    os.makedirs('data', exist_ok=True)
    seen = set(open('data/days.txt').read().split()) if os.path.exists('data/days.txt') else set()
    end = dt.datetime.now(dt.timezone.utc).date() - dt.timedelta(days=2)     # let box scores and settlements finish
    days = [d for d in (start+dt.timedelta(n) for n in range((end-start).days+1)) if d.isoformat() not in seen]
    if not days: print('Nothing new.')
    for i in range(0, len(days), 7): chunk(days[i:i+7])     # saved weekly, so a timeout loses little
def chunk(days):
    stats, odds = load('data/stats.csv'), load('data/odds.csv')
    print(days[0], 'to', days[-1], flush=True)
    new = [r for d in days for r in espn_day(d)]
    tips = {(r['date'], norm(r['name'])): ts(r['tip']) for r in new}; miss = {}
    for stat, ser in SERIES.items():
        want = []
        for m in markets(ser, set(days)):
            name = re.split(r':| \d+\+', m.get('yes_sub_title') or m.get('title',''))[0].strip(); key = (m['_d'].isoformat(), norm(name))
            if key in tips: want.append((m, name, tips[key]))
            else: miss[key] = name
        cs = {}
        for tip in sorted({w[2] for w in want}):
            live = [w[0]['ticker'] for w in want if w[2]==tip and not w[0]['_old']]
            for i in range(0, len(live), 80):
                for x in get(K+'/markets/candlesticks', market_tickers=','.join(live[i:i+80]), start_ts=tip-7200, end_ts=tip, period_interval=1).get('markets', []): cs[x['market_ticker']] = x['candlesticks']
        def one(w): return w[0]['ticker'], get(f"{K}/historical/markets/{w[0]['ticker']}/candlesticks", start_ts=w[2]-1800, end_ts=w[2], period_interval=1).get('candlesticks', [])
        print(stat, sum(w[0]['_old'] for w in want), 'archive price histories to fetch', flush=True)
        with ThreadPoolExecutor(6) as ex: cs.update(ex.map(one, [w for w in want if w[0]['_old']]))
        best = {}
        for m, name, tip in want:                          # several strikes per player: keep the one closest to a coin flip
            q = quote(cs.get(m['ticker'], []), tip)
            if not q: continue
            b, a, t = q; k = (m['_d'], norm(name)); d = abs((a+b)/2-.5)
            if k not in best or d < best[k][0]:
                ln = float(m['floor_strike']); ln = ln-.5 if ln == int(ln) and 'equal' in (m.get('strike_type') or '') else ln
                best[k] = (d, dict(date=m['_d'].isoformat(), event=m['event_ticker'], name=name, stat=stat, line=ln, over_cost=round(a+fee(a),4), under_cost=round(1-b+fee(b),4), width=round(a-b,4), price_time=t, result=m['result']))
        odds += [v[1] for v in best.values()]; print(stat, len(best), 'priced props')
    save('data/stats.csv', SC, stats+new); save('data/odds.csv', OC, odds)
    # a player listed but absent from the box score usually did not play
    save('data/unmatched.csv', ['date','name'], load('data/unmatched.csv')+[dict(date=k[0], name=v) for k, v in sorted(miss.items())])
    open('data/days.txt','a').write('\n'.join(d.isoformat() for d in days)+'\n')
    print(len(new), 'player-games;', len(miss), 'names with props but no box score (see data/unmatched.csv)')
if __name__ == '__main__': main(dt.date.fromisoformat(sys.argv[1] if len(sys.argv) > 1 else '2026-10-20'))
