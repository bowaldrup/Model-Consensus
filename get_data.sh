#!/bin/bash
# Starts from the history Edge-Finder and Player-Prop-Angle-Scanner already collect, then refreshes today's games and odds.
mkdir -p data; O=https://raw.githubusercontent.com/bowaldrup
for s in nba nhl mlb cfb cbb; do for f in $s.csv ${s}_next.csv ${s}_days.txt; do curl -fsSL "$O/Edge-Finder/main/data/$f" -o data/$f; done; done
for f in soccer.csv soccer_next.csv; do curl -fsSL $O/Edge-Finder/main/data/$f -o data/$f; done
for f in nba nfl; do curl -fsSL $O/Player-Prop-Angle-Scanner/main/data/$f.json -o data/$f.json; done
curl -fsSL https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv -o data/games.csv
curl -fsSL https://raw.githubusercontent.com/greerreNFL/nfelo/main/output_data/nfelo_games.csv -o data/nfelo.csv
[ "$1" = offline ] && exit 0
for s in nba nhl mlb cfb cbb; do timeout 12m python collect_espn.py $s || echo "$s refresh failed, using the morning copy"; done
timeout 10m python collect_soccer.py || echo "soccer refresh failed, using the morning copy"
exit 0
