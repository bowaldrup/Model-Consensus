"""Scores plus pre-game odds from ESPN's public feed, one file per sport: data/<sport>.csv.
Fetches only days it doesn't have. ESPN has no manual for this feed, so everything pulled is saved.
  python collect_espn.py nhl"""
import sys, os, datetime as dt, urllib.error
from concurrent.futures import ThreadPoolExecutor
from collect_nba import get, load, save
SPORTS = dict(nba=('basketball','nba','2023-10-20',{}), nhl=('hockey','nhl','2023-10-08',{}), mlb=('baseball','mlb','2023-03-30',{}),
              cfb=('football','college-football','2023-08-24',{'groups':80}), cbb=('basketball','mens-college-basketball','2023-11-04',{'groups':50}))
COLS = ['id','date','start','season','post','neutral','home','away','hs','as','book','line','h_sp','a_sp','h_ml','a_ml','tl','ov','un']
BOOKS = ['100','40','58','1004']      # DraftKings, DraftKings (old), ESPN BET, consensus; then any other book

def num(x):
    try: v = float(str(x).replace('EVEN','100').replace('+','')); return v if abs(v) >= 100 else None
    except (TypeError, ValueError): return None
def imp(a): return 100/(a+100) if a > 0 else -a/(100-a)
def fair(a, b):
    """Both sides priced, and the book's cut looks like a real pre-game market."""
    return a is not None and b is not None and .005 < imp(a)+imp(b)-1 < .12
def side(o, k, top):
    for w in ('close','current'):
        v = num(((o.get(w) or {}).get(k) or {}).get('american'))
        if v is not None and (w == 'close' or o.get(top) in (None, 0)): return v
    return num(o.get(top))
def total(o, k):
    v = num(((o.get('close') or {}).get(k) or {}).get('american')); return v if v is not None else num(o.get(k+'Odds'))
def parse(items):
    """The book with the most bet types properly priced; ties go in BOOKS order. Live prices never count.
    (Some NHL feeds carry a regulation-time price as the moneyline. fair() rejects it, and another book is used.)"""
    ok = [o for o in items if 'live' not in o['provider']['name'].lower()]
    ok.sort(key=lambda o: BOOKS.index(str(o['provider']['id'])) if str(o['provider']['id']) in BOOKS else 9)
    best = {}
    for o in ok:
        h, a = o.get('homeTeamOdds') or {}, o.get('awayTeamOdds') or {}; r = dict(book=o['provider']['name'])
        x, y = side(h,'moneyLine','moneyLine'), side(a,'moneyLine','moneyLine')
        if fair(x, y): r.update(h_ml=x, a_ml=y)
        x, y = side(h,'spread','spreadOdds'), side(a,'spread','spreadOdds')
        if fair(x, y) and o.get('spread') is not None: r.update(line=-o['spread'], h_sp=x, a_sp=y)     # positive = home favored
        x, y = total(o,'over'), total(o,'under')
        if fair(x, y) and o.get('overUnder'): r.update(tl=o['overUnder'], ov=x, un=y)
        if len(r) > max(len(best), 1): best = r
    return best
def day(sp, lg, extra, d):
    out = []
    for e in get(f'https://site.api.espn.com/apis/site/v2/sports/{sp}/{lg}/scoreboard', dates=d.strftime('%Y%m%d'), limit=500, **extra).get('events', []):
        c = e['competitions'][0]; st = c['status']['type']; T = {t['homeAway']: t for t in c['competitors']}
        if e['season'].get('type') == 1 or 'ALL' in (c.get('type') or {}).get('abbreviation','').upper() or set(T) != {'home','away'}: continue
        if not (st.get('completed') or st.get('state') == 'pre') or st.get('name') in ('STATUS_POSTPONED','STATUS_CANCELED','STATUS_FORFEIT'): continue
        done = bool(st.get('completed'))
        out.append(dict(id=e['id'], date=d.isoformat(), start=e['date'], season=e['season']['year'], post=int(e['season'].get('type') == 3), neutral=int(bool(c.get('neutralSite'))),
            home=T['home']['team'].get('abbreviation') or T['home']['team']['displayName'], away=T['away']['team'].get('abbreviation') or T['away']['team']['displayName'], hs=T['home']['score'] if done else '', **{'as': T['away']['score'] if done else ''}))
    return out
def odds(sp, lg, r):
    try: return {**r, **parse(get(f"https://sports.core.api.espn.com/v2/sports/{sp}/leagues/{lg}/events/{r['id']}/competitions/{r['id']}/odds").get('items', []))}
    except urllib.error.HTTPError as e:
        if e.code == 404: return r
        raise
def main(s):
    sp, lg, start, extra = SPORTS[s]; os.makedirs('data', exist_ok=True); f = f'data/{s}.csv'; dl = f'data/{s}_days.txt'
    rows = load(f); seen = set(open(dl).read().split()) if os.path.exists(dl) else set()
    today = (dt.datetime.now(dt.timezone.utc)-dt.timedelta(hours=5)).date(); d0 = dt.date.fromisoformat(start)
    days = [d for d in (d0+dt.timedelta(n) for n in range((today-d0).days)) if d.isoformat() not in seen]
    with ThreadPoolExecutor(6) as ex:
        for i in range(0, len(days), 30):                     # save every month so a timeout loses little
            ch = days[i:i+30]; g = [r for x in ex.map(lambda d: day(sp, lg, extra, d), ch) for r in x if r['hs'] != '']
            g = list(ex.map(lambda r: odds(sp, lg, r), g)); have = {r['id'] for r in rows}; rows += [r for r in g if r['id'] not in have]
            save(f, COLS, rows); open(dl,'a').write('\n'.join(d.isoformat() for d in ch)+'\n')
            print(ch[0], len(g), 'games,', sum('book' in r for r in g), 'with odds', flush=True)
        nx = [r for d in (today, today+dt.timedelta(1)) for r in day(sp, lg, extra, d) if r['hs'] == '']
        nx = [r for r in ex.map(lambda r: odds(sp, lg, r), nx) if 'book' in r]
    save(f'data/{s}_next.csv', COLS, nx)
if __name__ == '__main__': main(sys.argv[1])
