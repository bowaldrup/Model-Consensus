import sys,time,numpy as np,pandas as pd
from engine import *
allb=[]
for s in sys.argv[1:] or ['nfl','nba','nhl','mlb','cfb','soccer','cbb']:
    t=time.time(); d,names,W=project(s); y0=sorted(d.season.unique())[1]
    if s=='nfl': y0=2015
    q=d[(d.season>=y0)&(d.seen>=5)&d.hs.notna()&d.cm.notna()&d.mm.notna()&d.mt.notna()]
    mar=q.hs-q['as'];tot=q.hs+q['as']
    print(f"\n## {s} n={len(q)} {time.time()-t:.0f}s  weights",W[max(W,key=lambda k:k[0])[0],'cm'])
    print(' margin MAE close %.2f blend %.2f |'%((mar-q.mm).abs().mean(),(mar-q.cm).abs().mean()),{c[3:]:round((mar-q[c]).abs().mean(),2) for c in q if c.startswith('cm_')},'| dist to close: blend %.2f'%(q.cm-q.mm).abs().mean(),{c[3:]:round((q[c]-q.mm).abs().mean(),2) for c in q if c.startswith('cm_')})
    print(' total MAE close %.2f blend %.2f'%((tot-q.mt).abs().mean(),(tot-q.ct).abs().mean()),'dist',round((q.ct-q.mt).abs().mean(),2))
    k=pd.qcut(q.sdm,3,labels=['low','mid','high']); print(' final miss by model SD:',(mar-q.cm).abs().groupby(k,observed=True).mean().round(2).to_dict(),' vs close miss',(mar-q.mm).abs().groupby(k,observed=True).mean().round(2).to_dict())
    b=bets(d,s);b=b[(b.seen>=5)];b['sport']=s;b['p']=np.nan
    for (y,m),g in b[b.season>=y0].groupby(['season','market']):
        tr=b[(b.season<y)&(b.market==m)&b.win.notna()]
        bb=trust(tr) if len(tr) else 0; b.loc[g.index,'p']=sg(lg(g.fair)+bb*g.gap); b.loc[g.index,'b']=bb
    b=b[b.season>=y0]; allb.append(b); z=b[b.win.notna()]
    print(' trust now',b[b.season==b.season.max()].groupby('market').b.first().round(2).to_dict())
    for m,g in z.groupby('market'):
        f=g[(g.agree==1)&(g.gap>=g.sd)]; r=lambda x:f"{len(x)}: {x.win.mean():.3f} fair {x.fair.mean():.3f} roi {x.ret.mean()*100:+.1f}%"
        f2=f[f.gap>=.2]; e=g[g.p*g.price-1>0]
        print(f'  {m:10} all-agree&gap>=SD {r(f)} | +gap>=.2 {r(f2)} | calibrated EV>0 {r(e)}')
pd.concat(allb).to_pickle('bt.pkl')
