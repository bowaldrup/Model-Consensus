"""Builds board.json (what the page shows) and grades past leans. Run after the data is in data/."""
import json, os, sys, datetime as dt, numpy as np, pandas as pd, warnings
from scipy.stats import norm
from engine import project, bets, trust, lg, sg, dec
import props as PR
warnings.filterwarnings('ignore')
NOW = pd.Timestamp(os.environ.get('NOW') or dt.datetime.now(dt.timezone.utc).isoformat()).tz_convert('UTC')
NAMES = dict(nfl='NFL', nba='NBA', nhl='NHL', mlb='MLB', cfb='College football', cbb='College basketball', soccer='Soccer')
LIVE = json.load(open('data/live.json')) if os.path.exists('data/live.json') else dict(espn={}, props=[], notes=[], at=None)
ESPN_W = .3        # share given to ESPN's BPI/FPI when it loads. Not backtested: ESPN doesn't publish an archive we have.
CUSH = []
r2 = lambda x, n=2: None if x is None or not np.isfinite(x) else round(float(x), n)

def start(s, r):
    if s == 'nfl': return pd.Timestamp(r.start.strip()).tz_localize('America/New_York').tz_convert('UTC')
    return pd.Timestamp(r.start) if pd.Timestamp(r.start).tzinfo else pd.Timestamp(r.start).tz_localize('UTC')

def sport(s, T):
    d, names, W = project(s); up = d.hs.isna() & d.cm.notna() & d.mm.notna() & d.mt.notna(); y0 = 2015 if s == 'nfl' else sorted(d.season.unique())[1]
    if 'gid' not in d: d['gid'] = d.id.astype('Int64').astype(str) if 'id' in d else d.date.dt.strftime('%Y%m%d')+d.home+d.away
    own = d.copy(); mc = [c for c in d if c.startswith('cm_')]; tc = [c for c in d if c.startswith('ct_')]
    q = d[(d.season >= y0) & (d.seen >= 5) & d.hs.notna() & d.cm.notna() & d.mm.notna() & d.mt.notna()]; mar, tot = q.hs-q['as'], q.hs+q['as']; f = lambda x: r2(x.abs().mean())
    k = pd.qcut(q.sdm, 3, labels=['low', 'mid', 'high']); miss = (mar-q.cm).abs().groupby(k, observed=True).mean()
    b = bets(own, s); b = b[(b.seen >= 5) & b.win.notna() & (b.season >= y0)]; st = b[(b.agree == 1) & (b.gap >= b.sd)]
    T.append(dict(sport=s, games=len(q), close=f(mar-q.mm), blend=f(mar-q.cm), dist=f(q.cm-q.mm), tclose=f(tot-q.mt), tblend=f(tot-q.ct), low=r2(miss['low']), high=r2(miss['high']),
        models={c[3:]: f(q[c]-q.mm) for c in mc}, mk={m: dict(n=len(g), win=r2(g.win.mean(), 4), fair=r2(g.fair.mean(), 4), roi=r2(g.ret.mean(), 4)) for m, g in st.groupby('market')}, n=len(st), ret=float(st.ret.sum()), wins=float(st.win.sum()), fair=float(st.fair.sum())))
    B = {m: max(0., trust(g)) for m, g in b.groupby('market')}      # models that made the market's number worse get no credit
    CUSH.append(b[b.agree == 1].assign(cush=lambda x: x.gap-x.sd)[['cush', 'win', 'fair', 'ret']])
    d = d[up].copy()
    if not len(d): return [], []
    d['t0'] = [start(s, r) for r in d.itertuples()]; d = d[(d.t0 > NOW) & (d.t0 < NOW+pd.Timedelta(days=7 if s in ('nfl', 'cfb') else 3))]
    if not len(d): return [], []
    d['espn'] = [LIVE['espn'].get(str(g)) for g in d.gid]
    for i, e in d.espn.items():
        if e:
            for c, sd, v, cs, tag in (('cm', 'sdm', e[0], mc, 'cm_ESPN'), ('ct', 'sdt', e[1], tc, 'ct_ESPN')):
                if v is None: continue
                d.loc[i, tag] = v; d.loc[i, c] = (1-ESPN_W)*d.at[i, c]+ESPN_W*v; d.loc[i, sd] = np.nanstd([d.at[i, x] for x in cs]+[v], ddof=1)
    z = bets(d, s); z['p'] = [sg(lg(a)+B.get(m, 0)*g) for a, m, g in zip(z.fair, z.market, z.gap)]; z['cush'] = z.gap-z.sd; G, X = [], []
    hist = {m: v['roi'] for m, v in T[-1]['mk'].items()}
    for i, r in d.iterrows():
        gid = f"{s}:{r.gid}"; lab = lambda t: t.split(' ', 1)[1] if s == 'soccer' else t; H, A = lab(r.home), lab(r.away)
        G.append(dict(id=gid, s=s, lg=r.league if s == 'soccer' else NAMES[s], t=r.t0.isoformat(), h=H, a=A, m=r2(r.cm), tt=r2(r.ct), sm=r2(r.sdm), st=r2(r.sdt), mm=r2(r.mm), mt=r2(r.mt), om=r2(r.om), ot=r2(r.ot), line=r2(r.get('line', np.nan)), tl=r2(r.tl),
            models=[[c[3:], r2(r[c]), r2(r.get('ct_'+c[3:], np.nan))] for c in d if c.startswith('cm_') and np.isfinite(r[c] if r[c] is not None else np.nan)], early=int(r.seen < 5)))
        for m, g in z[z.i == i].groupby('market'):
            x = g.sort_values('cush').iloc[-1]; nmod = int(d.loc[i, mc if m != 'Total' else tc].notna().sum())+bool(np.isfinite(d.at[i, 'cm_ESPN'] if 'cm_ESPN' in d and m != 'Total' else d.at[i, 'ct_ESPN'] if 'ct_ESPN' in d and m == 'Total' else np.nan))
            side = {'home': H, 'away': A}.get(x.side, x.side.title())+('' if m == 'Moneyline' else f" {x.line:+g}" if m == 'Spread' else f" {x.line:g}")
            X.append(dict(id=gid, s=s, mk=m, side=side, sd_=x.side, line=r2(x.line), price=r2(x.price, 3), fair=r2(x.fair, 4), model=r2(x.model, 4), p=r2(x.p, 4), gap=r2(x.gap*(r.om if m != 'Total' else r.ot)), sd=r2(r.sdm if m != 'Total' else r.sdt), cush=r2(x.cush, 3), ag=int(round(x.agree*nmod)), nm=nmod, roi=hist.get(m), early=int(r.seen < 5)))
    return G, X

# ---------- props ----------
NBA = {'pts': 'Points', 'reb': 'Rebounds', 'ast': 'Assists', 'tpm': 'Threes', 'pra': 'Pts+Reb+Ast', 'stl': 'Steals', 'blk': 'Blocks'}
NFLP = {'pyd': ('Passing yards', 'patt'), 'ptd': ('Passing TDs', 'patt'), 'ryd': ('Rushing yards', 'ratt'), 'recyd': ('Receiving yards', 'tgt'), 'rec': ('Receptions', 'tgt'), 'td': ('Rush+rec TDs', 'touch')}
YARDS = {'pyd', 'ryd', 'recyd'}
def frame(sp):
    j = json.load(open(f'data/{sp}.json')); R = []
    for p in j['players']:
        for g in p['g']: R.append((p['id'], p['tid'], *g))
    f = pd.DataFrame(R, columns=['pid', 'tid']+j['keys']).sort_values('d').reset_index(drop=True)
    if sp == 'nba': f['pra'] = f.pts+f.reb+f.ast; f['vol'] = f['min']; f = f[f['min'] > 0]
    else: f['td'] = f.rtd+f.rectd; f['touch'] = f.ratt+f.tgt
    return j, f
def prop_board(sp):
    j, f = frame(sp); fresh = (NOW-pd.Timedelta(days=10 if sp == 'nba' else 18)).isoformat()[:10]; stats = {k: (v, 'min') for k, v in NBA.items()} if sp == 'nba' else NFLP; ab = {t['id']: t['ab'] for t in j['teams']}; by = dict(tuple(f.groupby('pid'))); mn = 8 if sp == 'nba' else 5
    slates = [(d, x) for d, x in j['slates'].items()] if sp == 'nba' else [(None, j['slate']['games'])]; opp, when = {}, {}
    for d, gs in slates:
        for g in gs:
            if 'Final' in g['t'] or 'EST' not in g['t'] and 'EDT' not in g['t']: continue
            t = pd.to_datetime(f"{NOW.year if int(g['t'].split('/')[0]) >= NOW.month else NOW.year+1}/"+g['t'].split(' E')[0].replace(' - ', ' ')).tz_localize('America/New_York').tz_convert('UTC')
            if t < NOW or t > NOW+pd.Timedelta(hours=30 if sp == 'nba' else 168): continue
            for x, y in ((g['h'], g['a']), (g['a'], g['h'])):
                if x not in opp: opp[x] = y; when[x] = (t, x == g['h'])
    out, acc = [], []
    for st, (label, vol) in stats.items():
        r0 = f[st].sum()/f[vol].sum(); al = f.groupby(['oid', f.d.str[:10]])[st].sum().groupby('oid').agg(['sum', 'size']); lgm = al['sum'].sum()/al['size'].sum(); allow = ((al['sum']+6*lgm)/(al['size']+6)/lgm).to_dict()
        # learn the usual miss from the player's own past: project each game from the games before it
        Z = []
        for pid, g in by.items():
            v, m = g[st].to_numpy(float), g[vol].to_numpy(float)
            if len(v) < mn+1 or v.mean() < .15 or m.mean() < (12 if sp == 'nba' else 2.5): continue
            for n in range(max(mn, len(v)-(25 if sp == 'nba' else 8)), len(v)): Z.append((*PR.project(v[:n], np.maximum(m[:n], .01), r0), v[n], v[:n].mean()))
        Z = np.array(Z); mu = Z[:, :4].mean(1); act = Z[:, 4]; ok = mu > .1; res = (act-mu)**2
        if st in YARDS: c = np.polyfit(mu[ok], res[ok], 1); mid = float(np.median(act[ok]/mu[ok])); c = np.polyfit(mu[ok], (act[ok]-mid*mu[ok])**2, 1); disp = [float(c[0]), float(max(c[1], 20))]; print(sp, st, 'median/mean', round(mid, 3), 'over rate at median line', round(float((act[ok] > mid*mu[ok]).mean()), 3))
        else: disp = float(max(res[ok].sum()/mu[ok].sum(), 1.03))
        acc.append(dict(sport=sp, stat=label, n=int(ok.sum()), miss=r2(np.abs(act-mu)[ok].mean()), avg=r2(np.abs(act-Z[:, 5])[ok].mean())))
        for p in j['players']:
            g = by.get(p['id'])
            if p['tid'] not in opp or g is None or len(g) < mn or g.d.iloc[-1][:10] < fresh or p['inj'].lower() in ('out', 'injured reserve', 'suspended'): continue
            v, m = g[st].to_numpy(float), g[vol].to_numpy(float)
            if v[-10:].mean() < dict(stl=.8, blk=.8, tpm=1, ast=2, reb=3, pts=7, pra=12, pyd=80, ptd=.6, ryd=12, recyd=12, rec=1.2, td=.15)[st] or (sp == 'nba' and m[-10:].mean() < 18): continue
            o = opp[p['tid']]; x = PR.project(v, np.maximum(m, .01), r0, allow.get(o, 1)); u = float(x.mean())
            if st in YARDS: spread = float(np.sqrt(disp[0]*u+disp[1])); fairl = np.floor(u*mid)+.5
            else: spread = float(np.sqrt(u*disp)); ls = np.arange(0, 80)+.5; fairl = ls[np.argmin(np.abs(PR.over(np.full(80, u), ls, disp)-.5))]
            t, home = when[p['tid']]
            out.append(dict(s=sp, n=p['n'], k=PR.nm(p['n']), tm=ab[p['tid']], op=('vs ' if home else 'at ')+ab[o], t=t.isoformat(), inj=p['inj'], st=st, lab=label, mu=r2(u), sd=r2(x.std(ddof=1)), out=r2(spread), mid=r2(u*mid) if st in YARDS else None, fl=float(fairl), m=[r2(q) for q in x], disp=r2(disp, 3) if st not in YARDS else None, l5=[r2(q, 0) for q in v[-5:]]))
    return out, acc
def price_props(P):
    """Attach live prices. The line kept is the one closest to a coin flip."""
    ix = {(p['s'], p['k'], p['st']): p for p in P}; best = {}
    for q in LIVE['props']:
        p = ix.get((q['sport'], q['k'], q['stat']))
        if not p or q['date'] != pd.Timestamp(p['t']).tz_convert('America/New_York').date().isoformat(): continue
        f = (q['oc']+1-q['uc'])/2; k = id(p)
        if k not in best or abs(f-.5) < best[k][0]: best[k] = (abs(f-.5), p, q, f)
    for _, p, q, f in best.values():
        po = float(PR.over(np.array([p['mu']]), np.array([q['line']]), p['disp'])[0]) if p['disp'] else float(PR.over_yards(p['mid'], q['line'], p['out']))
        ov = po > f; p['q'] = dict(line=q['line'], book=q['book'], side='Over' if ov else 'Under', price=r2(1/(q['oc'] if ov else q['uc']), 3), fair=r2(f if ov else 1-f, 4), model=r2(po if ov else 1-po, 4), ag=sum((x > q['line']) == ov for x in p['m']))

# ---------- forward log ----------
LOG = 'data/log.csv'; LC = ['logged', 'id', 'sport', 'game', 'start', 'market', 'side', 'pick', 'line', 'price', 'fair', 'model', 'p', 'cush', 'result', 'ret', 'close_fair', 'clv']
def log(G, X):
    L = pd.read_csv(LOG, dtype={'id': str}) if os.path.exists(LOG) else pd.DataFrame(columns=LC); g = {x['id']: x for x in G}; have = set(zip(L.id, L.market))
    new = [dict(logged=NOW.isoformat(), id=x['id'], sport=x['s'], game=f"{g[x['id']]['a']} at {g[x['id']]['h']}", start=g[x['id']]['t'], market=x['mk'], side=x['sd_'], pick=x['side'], line=x['line'], price=x['price'], fair=x['fair'], model=x['model'], p=x['p'], cush=x['cush']) for x in X if x['cush'] > 0 and x['ag'] == x['nm'] and not x['early'] and (x['id'], x['mk']) not in have]
    L = (pd.concat([L, pd.DataFrame(new)], ignore_index=True)[LC] if new else L).copy(); L['result'] = L.result.astype(object)
    for c in ('ret', 'close_fair', 'clv', 'price', 'line'): L[c] = L[c].astype(float)
    for s, o in L[L.result.isna()].groupby('sport'):
        from engine import load, novig
        d = load(s); d['gid'] = d.gid if 'gid' in d else d.id.astype('Int64').astype(str) if 'id' in d else d.date.dt.strftime('%Y%m%d')+d.home+d.away; d = d[d.hs.notna()].drop_duplicates('gid').set_index('gid')
        for i, r in o.iterrows():
            k = r.id.split(':', 1)[1]
            if k not in d.index: continue
            e = d.loc[k]; mar, tot = e.hs-e['as'], e.hs+e['as']; v = dict(home=mar, away=-mar, over=tot, under=-tot)[r.side]; ln = 0 if r.market == 'Moneyline' else -r.line if r.market == 'Spread' else (r.line if r.side == 'over' else -r.line)
            won = v > ln; push = v == ln and not (s == 'soccer' and r.market == 'Moneyline'); L.loc[i, 'result'] = 'push' if push else 'win' if won else 'loss'; L.loc[i, 'ret'] = 0 if push else r.price-1 if won else -1
            if r.market == 'Moneyline':
                q = 1/np.array([e.h_ml, e.a_ml]+([e.o_d] if s == 'soccer' else [])); c = q[0 if r.side == 'home' else 1]/q.sum()
            elif r.market == 'Spread': c = novig(e.h_sp, e.a_sp) if r.side == 'home' else novig(e.a_sp, e.h_sp); same = abs((-e.line if r.side == 'home' else e.line)-r.line) < .01; c = c if same else np.nan
            else: c = novig(e.ov, e.un) if r.side == 'over' else novig(e.un, e.ov); c = c if abs(e.tl-r.line) < .01 else np.nan
            L.loc[i, 'close_fair'] = c; L.loc[i, 'clv'] = c*r.price-1
    L.to_csv(LOG, index=False); z = L[L.result.notna()]
    return dict(open=int(L.result.isna().sum()), graded=len(z), wins=int((z.result == 'win').sum()), losses=int((z.result == 'loss').sum()), roi=r2(z.ret.astype(float).mean(), 4) if len(z) else None, clv=r2(z.clv.astype(float).mean(), 4) if len(z) else None)

def main():
    T, G, X = [], [], []; notes = list(LIVE['notes'])
    for s in NAMES:
        try: g, x = sport(s, T); G += g; X += x; print(s, len(g), 'games')
        except Exception as e: notes.append(f'{NAMES[s]} failed: {type(e).__name__}: {e}'); print(notes[-1])
    P, A = [], []
    for sp in ('nba', 'nfl'):
        try: p, a = prop_board(sp); P += p; A += a; print(sp, len(p), 'props')
        except Exception as e: notes.append(f'{sp.upper()} props failed: {type(e).__name__}: {e}'); print(notes[-1])
    price_props(P); n = sum(t['n'] for t in T)
    allt = dict(n=n, win=r2(sum(t['wins'] for t in T)/n, 4), fair=r2(sum(t['fair'] for t in T)/n, 4), roi=r2(sum(t['ret'] for t in T)/n, 4))
    c = pd.concat(CUSH); cuts = [-9, 0, .1, .2, .3, .5, 9]; cb = [dict(lo=a, n=len(g), win=r2(g.win.mean(), 4), fair=r2(g.fair.mean(), 4), roi=r2(g.ret.mean(), 4)) for a, z in zip(cuts, cuts[1:]) for g in [c[(c.cush >= a) & (c.cush < z)]]]
    for t in T: [t.pop(k) for k in ('ret', 'wins', 'fair')]
    json.dump(dict(at=NOW.isoformat(), live=LIVE['at'], names=NAMES, games=G, bets=X, props=P, test=T, cush=cb, all=allt, propacc=A, proptest=json.load(open('proptest.json')), log=log(G, X), notes=notes), open('board.json', 'w'), separators=(',', ':'), allow_nan=False)
if __name__ == '__main__': main()
