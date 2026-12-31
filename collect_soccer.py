"""Bet365 closing odds and results from football-data.co.uk, 2019/20 on -> data/soccer.csv"""
from zoneinfo import ZoneInfo
import csv, io, datetime as dt, os, urllib.request, urllib.error
from collect_nba import save
LG = dict(E0='Premier League', E1='Championship', SP1='La Liga', D1='Bundesliga', I1='Serie A', F1='Ligue 1', N1='Eredivisie', P1='Primeira Liga')
COLS = ['date','season','league','home','away','hs','as','o_h','o_d','o_a','ov','un']
def text(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent':'edge-finder'}), timeout=60) as r: return r.read().decode('utf-8-sig', 'replace')
def main():
    t = dt.date.today(); last = t.year if t.month > 7 else t.year-1; rows = []; os.makedirs('data', exist_ok=True)
    for y in range(2019, last+1):
        for c in LG:
            try: tx = text(f'https://www.football-data.co.uk/mmz4281/{y%100:02d}{(y+1)%100:02d}/{c}.csv')
            except urllib.error.HTTPError as e:
                if e.code == 404: continue
                raise
            for r in csv.DictReader(io.StringIO(tx)):
                if not r.get('FTHG') or not r.get('Date'): continue
                p = r['Date'].split('/'); yy = p[2] if len(p[2]) == 4 else '20'+p[2]
                rows.append(dict(date=f'{yy}-{p[1]}-{p[0]}', season=y+1, league=c, home=c+' '+r['HomeTeam'], away=c+' '+r['AwayTeam'], hs=r['FTHG'], o_h=r.get('B365CH'), o_d=r.get('B365CD'), o_a=r.get('B365CA'), ov=r.get('B365C>2.5'), un=r.get('B365C<2.5'), **{'as': r['FTAG']}))
    try:                                                   # upcoming matches and current odds, for the tracker
        nx = []
        for r in csv.DictReader(io.StringIO(text('https://www.football-data.co.uk/fixtures.csv'))):
            if r.get('Div') not in LG or not r.get('B365H') or not r.get('Time'): continue
            p = r['Date'].split('/'); yy = p[2] if len(p[2]) == 4 else '20'+p[2]; c = r['Div']; dd = f'{yy}-{p[1]}-{p[0]}'
            st = dt.datetime.fromisoformat(f"{dd}T{r['Time']}").replace(tzinfo=ZoneInfo('Europe/London')).astimezone(dt.timezone.utc).isoformat()
            nx.append(dict(date=dd, start=st, season=last+1, league=c, home=c+' '+r['HomeTeam'], away=c+' '+r['AwayTeam'], o_h=r['B365H'], o_d=r['B365D'], o_a=r['B365A'], ov=r.get('B365>2.5'), un=r.get('B365<2.5')))
        save('data/soccer_next.csv', ['date','start']+COLS[1:], nx); print(len(nx), 'upcoming matches')
    except Exception as e: print('No upcoming soccer matches:', repr(e))
    save('data/soccer.csv', COLS, rows); print(len(rows), 'matches,', sum(bool(r['o_h']) for r in rows), 'with closing odds')
if __name__ == '__main__': main()
