"""Grades known past bets through the log and compares with the backtest's own results."""
import os; os.environ.setdefault('NOW','2026-12-30T06:00:00Z')
import pandas as pd, numpy as np, generate as g
from engine import project, bets
rows=[]; exp=[]
for s in ('nfl','nhl','nba','soccer'):
    d,_,_=project(s)
    if 'gid' not in d: d['gid']=d.id.astype('Int64').astype(str) if 'id' in d else d.date.dt.strftime('%Y%m%d')+d.home+d.away
    b=bets(d,s); b=b[b.ret.notna()&(b.season==b.season.max())].sample(400,random_state=1)
    for r in b.itertuples(): rows.append(dict(logged='x',id=f'{s}:{d.gid[r.i]}',sport=s,game='',start='',market=r.market,side=r.side,pick='',line=r.line,price=r.price,fair=r.fair)); exp.append(r.ret)
g.LOG='data/_t.csv'; pd.DataFrame(rows,columns=g.LC).to_csv(g.LOG,index=False); print(g.log([],[])); z=pd.read_csv(g.LOG); os.remove(g.LOG)
print('graded',z.ret.notna().sum(),'of',len(z),'max diff',np.nanmax(abs(z.ret-exp)),'clv filled',z.clv.notna().sum())
