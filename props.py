"""Player props. Four projection methods per player-stat, their average, their SD, and an over chance."""
import numpy as np, pandas as pd, re, unicodedata
from scipy.stats import nbinom, norm
def nm(s):
    s = unicodedata.normalize('NFKD', str(s)).encode('ascii', 'ignore').decode().lower(); s = re.sub(r"[^a-z ]", '', s.replace('-', ' ')); return re.sub(r'\s+(jr|sr|ii|iii|iv)$', '', s.strip())
METHODS = ['Season rate', 'Last 10', 'Hot form', 'Matchup']

def project(v, vol, prior, opp=1.):
    """v = past values oldest first, vol = minutes (or chances) in the same games, prior = typical per-volume rate, opp = opponent allowance ratio."""
    n = len(v); w = .5**(np.arange(n)[::-1]/6); mn = .5*vol[-10:].mean()+.5*(vol*w).sum()/w.sum(); pad = 4*vol.mean()
    rate = (v.sum()+prior*pad)/(vol.sum()+pad); r10 = (v[-10:].sum()+prior*pad*.5)/(vol[-10:].sum()+pad*.5); hot = ((v*w).sum()+prior*pad*.25)/((vol*w).sum()+pad*.25)
    return np.array([rate*mn, r10*vol[-10:].mean(), hot*(vol*w).sum()/w.sum(), rate*mn*(1+(opp-1)*.6)])
def over(mu, line, disp):
    """Chance of finishing above the line. Counting stats use a negative binomial: variance = mean * disp."""
    mu = np.maximum(mu, .05); d = np.maximum(disp, 1.02); r = mu/(d-1); return nbinom.sf(np.floor(line), r, 1/d)
def over_yards(mu, line, sd): return norm.sf((line-mu)/sd)

def nba_backtest():
    s = pd.read_csv('data/stats.csv'); o = pd.read_csv('data/odds.csv'); s['k'] = s.name.map(nm); o['k'] = o.name.map(nm)
    s = s.sort_values('date'); opp = s.groupby('game').team.unique(); s['opp'] = [next((t for t in opp[g] if t != x), None) for g, x in zip(s.game, s.team)]
    st = ['PTS', 'REB', 'AST', 'FG3']; tg = s.groupby(['date', 'opp', 'team'])[st+['MIN']].sum().reset_index()
    rate = {c: s[c].sum()/s.MIN.sum() for c in st}; by = {k: g for k, g in s.groupby('k')}; R = []; cache = {}
    def allow(t, d, c):
        if (t, d) not in cache:
            a = tg[tg.date < d]; x = a[a.opp == t]; cache[t, d] = {q: ((x[q].sum()+8*a[q].mean())/(len(x)+8))/a[q].mean() if len(a) else 1 for q in st}
        return cache[t, d][c]
    for r in o.itertuples():
        g = by.get(r.k)
        if g is None: continue
        now = g[g.date == r.date]; p = g[g.date < r.date]
        if not len(now) or len(p) < 8: continue
        now = now.iloc[0]; act = now[r.stat]
        if (act > r.line) != (r.result == 'yes'): continue
        x = project(p[r.stat].to_numpy(float), p.MIN.to_numpy(float), rate[r.stat], allow(now.opp, r.date, r.stat)); R.append((r.date, r.k, r.stat, r.line, r.over_cost, r.under_cost, r.width, act, *x))
    return pd.DataFrame(R, columns=['date', 'k', 'stat', 'line', 'oc', 'uc', 'width', 'act']+METHODS)
if __name__ == '__main__':
    d = nba_backtest(); d['mu'] = d[METHODS].mean(axis=1); d['sd'] = d[METHODS].std(axis=1); d.to_pickle('props.pkl')
    cut = '2026-11-25'; tr = d[d.date < cut]; te = d[d.date >= cut].copy(); print(len(d), len(tr), len(te))
    disp = {c: float(((g.act-g.mu)**2).mean()/g.mu.mean()) for c, g in tr.groupby('stat')}; print('dispersion', disp)
    from engine import lg, sg, trust
    for z in (tr, te): z['fair'] = (z.oc+1-z.uc)/2; z['po'] = over(z.mu.to_numpy(), z.line.to_numpy(), z.stat.map(disp).to_numpy())
    for c, g in te.groupby('stat'):
        # the line where the market's own chance is 50/50 is close to the line itself
        print(c, len(g), 'MAE', {m: round((g.act-g[m]).abs().mean(), 3) for m in METHODS+['mu', 'line']}, 'dist to line', {m: round((g[m]-g.line).abs().mean(), 2) for m in METHODS+['mu']})
    def sides(z):
        A = z.assign(side='over', cost=z.oc, f=z.fair, p=z.po, w=(z.act > z.line), ag=(z[METHODS].gt(z.line, axis=0)).all(axis=1)); B = z.assign(side='under', cost=z.uc, f=1-z.fair, p=1-z.po, w=(z.act < z.line), ag=(z[METHODS].lt(z.line, axis=0)).all(axis=1)); b = pd.concat([A, B]); b['ret'] = np.where(b.w, 1/b.cost-1, -1); b['gapsd'] = (b.mu-b.line).abs()/b.sd; return b
    r = lambda x: f"{len(x)}: win {x.w.mean():.3f} fair {x.f.mean():.3f} cost {x.cost.mean():.3f} roi {x.ret.mean()*100:+.1f}%"
    a, b = sides(tr), sides(te); print('all', r(b))
    for k in (0, 1, 2, 3, 5): print('all agree, gap/sd>=', k, r(b[b.ag & (b.gapsd >= k)]))
    for k in (.03, .06, .1, .15): print('model edge>', k, r(b[b.p-b.cost > k]), '| train', r(a[a.p-a.cost > k]))
    for c in disp: q = b[(b.stat == c) & b.ag & (b.gapsd >= 1)]; print(c, r(q), {s: r(x) for s, x in q.groupby('side')})
    t = a.assign(win=a.w.astype(float), fair=a.f, gap=lg(a.p)-lg(a.f)); B = {c: trust(t[t.stat == c]) for c in disp}; print('trust (1=models fully right)', B)
    b['pc'] = sg(lg(b.f)+b.stat.map(B)*(lg(b.p)-lg(b.f)))
    for k in (0, .01, .02, .04): print('calibrated edge>', k, r(b[b.pc/b.cost-1 > k]))
    te['q'] = pd.qcut(te.sd/te.mu, 3, labels=['low', 'mid', 'high']); print('relative miss by SD', ((te.act-te.mu).abs()/te.mu).groupby(te.q, observed=True).mean().to_dict())
