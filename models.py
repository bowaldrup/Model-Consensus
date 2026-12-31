"""Team models. Every projection for a game uses only games that finished on earlier days.
Each model returns (home margin, total). Add a model by adding a class with predict() and update()."""
import numpy as np

# half = days for a result to lose half its weight, hfa = starting home edge, k = Elo speed, carry = memory kept between seasons
P = dict(nfl=dict(half=160, hfa=1.8, k=.07, carry=.55, ridge=2.5), cfb=dict(half=160, hfa=2.5, k=.12, carry=.6, ridge=1.2),
         nba=dict(half=60, hfa=2.2, k=.05, carry=.5, ridge=3), cbb=dict(half=70, hfa=3.2, k=.09, carry=.5, ridge=1.5),
         nhl=dict(half=110, hfa=.25, k=.025, carry=.6, ridge=12), mlb=dict(half=120, hfa=.2, k=.012, carry=.6, ridge=20),
         soccer=dict(half=240, hfa=.3, k=.03, carry=.8, ridge=6))

class Elo:
    """Online attack/defense ratings nudged after every game (the Elo family: nfelo, FiveThirtyEight style)."""
    name = 'Elo'
    def __init__(s, n, p, mu): s.o = np.zeros(n); s.d = np.zeros(n); s.p, s.mu, s.h = p, mu, p['hfa']
    def season(s): s.o *= s.p['carry']; s.d *= s.p['carry']
    def raw(s, h, a, neu): e = np.where(neu, 0, s.h/2); return s.mu+s.o[h]+s.d[a]+e, s.mu+s.o[a]+s.d[h]-e
    def predict(s, h, a, neu): x, y = s.raw(h, a, neu); return x-y, x+y
    def update(s, h, a, neu, hs, as_):
        x, y = s.raw(h, a, neu); k = s.p['k']; ex, ey = hs-x, as_-y
        np.add.at(s.o, h, k*ex); np.add.at(s.d, a, k*ex); np.add.at(s.o, a, k*ey); np.add.at(s.d, h, k*ey)
        s.mu += .02*np.mean(np.r_[ex, ey])*min(1, len(h)/8)

class Ridge:
    """Opponent-adjusted attack/defense solved from all games at once, recent games weighted more (the Massey / KenPom / SP+ family)."""
    def __init__(s, n, p, mu, half=None, name='Power'):
        s.name, s.n, s.p, s.half = name, n, p, half or p['half']; m = 2*n+2
        s.A = np.zeros((m, m)); s.b = np.zeros(m); s.x = np.zeros(m); s.x[-2] = mu; s.x[-1] = p['hfa']/2; s.mu0 = mu; s.dirty = False
    def season(s): s.A *= s.p['carry']**2; s.b *= s.p['carry']**2; s.dirty = True
    def decay(s, days): f = .5**(days/s.half); s.A *= f; s.b *= f
    def solve(s):
        if not s.dirty: return
        r = np.full(2*s.n+2, s.p['ridge']); r[-2] = .5; r[-1] = 20
        b = s.b.copy(); b[-2] += .5*s.mu0; b[-1] += 20*s.p['hfa']/2
        s.x = np.linalg.solve(s.A+np.diag(r), b); s.dirty = False
    def predict(s, h, a, neu):
        s.solve(); n, x = s.n, s.x; e = np.where(neu, 0, x[-1]); H = x[-2]+x[h]+x[n+a]+e; A = x[-2]+x[a]+x[n+h]-e; return H-A, H+A
    def update(s, h, a, neu, hs, as_):
        n = s.n; m = 2*n
        for i, j, z, x, y in zip(h, a, neu, hs, as_):
            for o, d, e, v in ((i, n+j, 0 if z else 1, x), (j, n+i, 0 if z else -1, y)):
                ix = np.array([o, d, m, m+1]); w = np.array([1., 1, 1, e]); s.A[np.ix_(ix, ix)] += np.outer(w, w); s.b[ix] += w*v
        s.dirty = True

class Season:
    """Season scoring averages, pulled toward the league average early on. No opponent adjustment (the simple power-rating family)."""
    name = 'Averages'
    def __init__(s, n, p, mu): s.p, s.mu = p, mu; s.f = np.zeros(n); s.g = np.zeros(n); s.n = np.zeros(n); s.pad = max(4, p['ridge']*1.5)
    def season(s): s.f *= .25; s.g *= .25; s.n *= .25
    def predict(s, h, a, neu):
        c = s.n+s.pad; o, d = s.f/c, s.g/c; e = np.where(neu, 0, s.p['hfa']/2); H = s.mu+o[h]+d[a]+e; A = s.mu+o[a]+d[h]-e; return H-A, H+A
    def update(s, h, a, neu, hs, as_):
        s.mu += .02*np.mean((hs+as_)/2-s.mu)*min(1, len(h)/8); e = np.where(neu, 0, s.p['hfa']/2)
        for i, x, y in ((h, hs-e, as_+e), (a, as_+e, hs-e)): np.add.at(s.f, i, x-s.mu); np.add.at(s.g, i, y-s.mu); np.add.at(s.n, i, 1)

def walk(d, sport):
    """d sorted by date with integer team ids hi, ai. Rows without a score are upcoming: predicted, never learned from."""
    p = P[sport]; n = int(max(d.hi.max(), d.ai.max()))+1; done = d.hs.notna().to_numpy()
    first = d[done].head(300); mu = float((first.hs.mean()+first['as'].mean())/2)
    M = [Elo(n, p, mu), Ridge(n, p, mu), Ridge(n, p, mu, half=p['half']*.3, name='Hot form'), Season(n, p, mu)]
    out = np.full((len(d), len(M), 2), np.nan); games = np.zeros(n); seen = np.zeros(len(d)); last = season = None
    H, A, N, X, Y, S = d.hi.to_numpy(), d.ai.to_numpy(), d.neutral.to_numpy(bool), d.hs.to_numpy(float), d['as'].to_numpy(float), d.season.to_numpy()
    days = d.date.to_numpy('datetime64[D]')
    for day in np.unique(days):
        ix = np.where(days == day)[0]
        if season is not None and S[ix[0]] != season: [m.season() for m in M]
        season = S[ix[0]]
        if last is not None: [m.decay((day-last).astype(int)) for m in M if isinstance(m, Ridge)]
        last = day; seen[ix] = np.minimum(games[H[ix]], games[A[ix]])
        for j, m in enumerate(M): out[ix, j, 0], out[ix, j, 1] = m.predict(H[ix], A[ix], N[ix])
        k = ix[done[ix]]
        if len(k):
            for m in M: m.update(H[k], A[k], N[k], X[k], Y[k])
            np.add.at(games, H[k], 1); np.add.at(games, A[k], 1)
    return [m.name for m in M], out, seen
