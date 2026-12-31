"""Consensus engine: blends the models, measures how much they disagree (SD), and prices every side."""
import numpy as np, pandas as pd
from scipy.stats import norm, poisson
from scipy.optimize import nnls, brentq
from models import walk

def dec(o):
    o = np.asarray(o, float); return np.where(o > 0, 1+o/100, 1+100/np.abs(np.where(o == 0, np.nan, o)))
def novig(a, b): x, y = 1/a, 1/b; return x/(x+y)
def lg(p): p = np.clip(p, .001, .999); return np.log(p/(1-p))
def sg(x): return 1/(1+np.exp(-x))

def load(s):
    if s == 'nfl':
        g = pd.read_csv('data/games.csv', low_memory=False); g = g[g.season >= 2009]
        d = pd.DataFrame(dict(gid=g.game_id, date=g.gameday, start=g.gameday+' '+g.gametime.fillna(''), season=g.season, neutral=(g.location == 'Neutral').astype(int), home=g.home_team, away=g.away_team,
            hs=g.home_score, **{'as': g.away_score}, line=g.spread_line, h_sp=g.home_spread_odds, a_sp=g.away_spread_odds, h_ml=g.home_moneyline, a_ml=g.away_moneyline, tl=g.total_line, ov=g.over_odds, un=g.under_odds))
        for c in ('h_sp', 'a_sp', 'ov', 'un'): d[c] = d[c].fillna(-110)
    else:
        d = pd.read_csv(f'data/{s}.csv', low_memory=False); n = pd.read_csv(f'data/{s}_next.csv')
        if len(n): d = pd.concat([d, n], ignore_index=True)
        if 'neutral' not in d: d['neutral'] = 0
        if 'id' in d: d = d.sort_values('hs', na_position='last').drop_duplicates('id')
    d['date'] = pd.to_datetime(d.date)
    for c in d.columns.intersection(['hs','as','o_h','o_d','o_a','ov','un','h_ml','a_ml','h_sp','a_sp','line','tl']): d[c] = pd.to_numeric(d[c], errors='coerce')
    if s == 'soccer': d = d[(d[['o_h','o_d','o_a','ov','un']] > 1).all(axis=1)].copy()
    if 'league' not in d: d['league'] = s
    d = d.sort_values(['date'], kind='stable').reset_index(drop=True)
    ids = {t: i for i, t in enumerate(sorted(set(d.home) | set(d.away)))}; d['hi'] = d.home.map(ids); d['ai'] = d.away.map(ids)
    for c in ('h_sp', 'a_sp', 'h_ml', 'a_ml', 'ov', 'un'):
        if c in d and s != 'soccer': d[c] = dec(d[c])
    if s == 'soccer': d = d.rename(columns=dict(o_h='h_ml', o_a='a_ml')); d['tl'] = 2.5
    return d

K = np.arange(13)
def grid(lh, la): return np.outer(poisson.pmf(K, lh), poisson.pmf(K, la))
def wdl(m, t):
    t = max(t, .6); m = np.clip(m, -t+.3, t-.3); g = grid((t+m)/2, (t-m)/2); return np.tril(g, -1).sum(), np.trace(g), np.triu(g, 1).sum(), 1-g[np.add.outer(K, K) <= 2].sum(), g[1:, 1:].sum()

def market(d, s, sm, st):
    """The market's own margin and total, with the price folded in."""
    if s == 'soccer':
        po = novig(d.ov, d.un).clip(.12, .92); ts = np.linspace(.8, 6, 400); t = np.interp(po, 1-poisson.cdf(2, ts), ts)
        q = 1/d[['h_ml', 'o_d', 'a_ml']]; q = q.div(q.sum(axis=1), axis=0); m = norm.ppf(np.clip((q.h_ml+q.o_d/2), .01, .99))*np.sqrt(t); return pd.Series(m, d.index), pd.Series(t, d.index)
    ph = novig(d.h_ml, d.a_ml); t = d.tl+st*norm.ppf(novig(d.ov, d.un).clip(.2, .8))
    m = sm*norm.ppf(ph.clip(.03, .97)) if s in ('nhl', 'mlb') else d.line+sm*norm.ppf(novig(d.h_sp, d.a_sp).clip(.2, .8))
    return pd.Series(m, d.index), pd.Series(t, d.index)

def project(s):
    d = load(s); names, out, seen = walk(d, s); M, T = out[:, :, 0], out[:, :, 1]
    if s == 'nfl':      # the real nfelo rating gap (before it is blended with the market), 25 Elo points = 1 point
        e = pd.read_csv('data/nfelo.csv').drop_duplicates('game_id').set_index('game_id').nfelo_dif_base/25
        x = d.gid.map(e).to_numpy(float); M = np.c_[M, x]; T = np.c_[T, np.full(len(d), np.nan)]; names = names+['nfelo']
    d['seen'] = seen; mar, tot = d.hs-d['as'], d.hs+d['as']; sm, st = mar.std(), tot.std()
    mm, mt = market(d, s, sm, st)
    for _ in range(2):      # market margin needs the outcome spread around it
        sm, st = (mar-mm).std(), (tot-mt).std(); mm, mt = market(d, s, sm, st)
    d['mm'], d['mt'] = mm, mt; seas = sorted(d.season.unique()); W = {}
    for c in ('cm', 'ct', 'sdm', 'sdt', 'om', 'ot'): d[c] = np.nan
    for i, y in enumerate(seas):
        if i == 0: continue
        tr = ((d.season < y) & (d.season >= y-6) & (d.seen >= 5)).to_numpy(); te = (d.season == y).to_numpy()
        for X, mk, act, c, sd, om in ((M, mm, mar, 'cm', 'sdm', 'om'), (T, mt, tot, 'ct', 'sdt', 'ot')):
            col = [j for j in range(X.shape[1]) if np.isfinite(X[tr & mk.notna().to_numpy(), j]).mean() > .5]
            ok = tr & mk.notna().to_numpy() & np.isfinite(X[:, col]).all(1)
            # weights: whichever mix of models lands closest to the closing line, learned from earlier seasons only
            base = X[ok][:, col]; cen = 0 if c == 'cm' else mk[ok].mean(); sc = [np.polyfit(base[:, j]-cen, mk[ok]-cen, 1) for j in range(len(col))]
            Z = np.stack([sc[k][0]*(X[:, j]-cen)+sc[k][1]+cen for k, j in enumerate(col)], 1)      # each model put on the market's scale
            w, _ = nnls(Z[ok]-cen, (mk[ok]-cen).to_numpy()); w = .5*w/w.sum()+.5/len(w); W[y, c] = {names[j]: round(float(v), 3) for j, v in zip(col, w)}
            Zt = np.where(np.isfinite(Z[te]), Z[te], np.nan); ww = np.where(np.isfinite(Zt), w, 0); mu = np.nansum(Zt*ww, 1)/ww.sum(1)
            d.loc[te, c] = mu; d.loc[te, sd] = np.sqrt(np.nansum(ww*(Zt-mu[:, None])**2, 1)/ww.sum(1)*len(w)/(len(w)-1)); d.loc[te, om] = (act[tr]-mk[tr]).std()
            for k, j in enumerate(col): d.loc[te, f'{c}_{names[j]}'] = Zt[:, k]
    return d, names, W

def bets(d, s):
    """One row per side of every market: price, market fair chance, models-only chance, gap in outcome SDs, result."""
    R = []; mar, tot = d.hs-d['as'], d.hs+d['as']; done = d.hs.notna()
    mc = [c for c in d if c.startswith('cm_')]; tc = [c for c in d if c.startswith('ct_')]
    def add(mkt, side, price, fair, model, gap, sd, agree, win, push, line):
        r = pd.DataFrame(dict(i=d.index, season=d.season, date=d.date, market=mkt, side=side, line=line, price=price, fair=fair, model=model, gap=gap, sd=sd, agree=agree, seen=d.seen))
        r['ret'] = np.where(~done, np.nan, np.where(push, 0, np.where(win, r.price-1, -1.))); r['win'] = np.where(~done | push, np.nan, win); R.append(r[r.price.notna() & r.fair.notna() & r.gap.notna()])
    gm, gt = d.cm-d.mm, d.ct-d.mt; am = np.sign(d[mc].sub(d.mm, axis=0)); at = np.sign(d[tc].sub(d.mt, axis=0))
    ph, po = (novig(d.h_ml, d.a_ml), novig(d.ov, d.un)); up = (am > 0).sum(axis=1)/am.notna().sum(axis=1); ov = (at > 0).sum(axis=1)/at.notna().sum(axis=1)
    if s == 'soccer':
        z = d.cm.notna() & d.ct.notna(); G = np.full((len(d), 5), np.nan); G[z.to_numpy()] = [wdl(m, t) for m, t in zip(d.cm[z], d.ct[z])]
        q = 1/d[['h_ml', 'o_d', 'a_ml']]; q = q.div(q.sum(axis=1), axis=0)
        add('Moneyline', 'home', d.h_ml, q.h_ml, G[:, 0], gm/d.om, d.sdm/d.om, up, mar > 0, False, np.nan); add('Moneyline', 'away', d.a_ml, q.a_ml, G[:, 2], -gm/d.om, d.sdm/d.om, 1-up, mar < 0, False, np.nan)
        add('Total', 'over', d.ov, po, G[:, 3], gt/d.ot, d.sdt/d.ot, ov, tot > 2.5, False, 2.5); add('Total', 'under', d.un, 1-po, 1-G[:, 3], -gt/d.ot, d.sdt/d.ot, 1-ov, tot < 2.5, False, 2.5)
        return pd.concat(R, ignore_index=True)
    w = norm.cdf(d.cm/d.om)
    add('Moneyline', 'home', d.h_ml, ph, w, gm/d.om, d.sdm/d.om, up, mar > 0, mar == 0, np.nan); add('Moneyline', 'away', d.a_ml, 1-ph, 1-w, -gm/d.om, d.sdm/d.om, 1-up, mar < 0, mar == 0, np.nan)
    f = novig(d.h_sp, d.a_sp); c = norm.cdf((d.cm-d.line)/d.om) if s not in ('nhl', 'mlb') else sg(lg(f)+1.7*gm/d.om)
    add('Spread', 'home', d.h_sp, f, c, gm/d.om, d.sdm/d.om, up, mar > d.line, mar == d.line, -d.line); add('Spread', 'away', d.a_sp, 1-f, 1-c, -gm/d.om, d.sdm/d.om, 1-up, mar < d.line, mar == d.line, d.line)
    c = norm.cdf((d.ct-d.tl)/d.ot)
    add('Total', 'over', d.ov, po, c, gt/d.ot, d.sdt/d.ot, ov, tot > d.tl, tot == d.tl, d.tl); add('Total', 'under', d.un, 1-po, 1-c, -gt/d.ot, d.sdt/d.ot, 1-ov, tot < d.tl, tot == d.tl, d.tl)
    return pd.concat(R, ignore_index=True)

def trust(tr):
    """How much of the models' disagreement with the market has turned out to be real: p = sigmoid(logit(market) + b*gap). 1.7 = fully right, 0 = ignore models."""
    z = tr[tr.win.notna()]; o, g, y = lg(z.fair.to_numpy()), z.gap.to_numpy(), z.win.to_numpy(float); b = 0.
    for _ in range(25):
        p = sg(o+b*g); h = (p*(1-p)*g*g).sum()+200*.05; b += ((y-p)*g).sum()/h-200*.05*b/h
    return float(b)
