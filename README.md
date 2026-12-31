# Model consensus

Blends several rating models for every upcoming game, measures how far apart they are (SD), compares the blend with the book's line, and ranks the strongest leans. Also projects NBA and NFL player props.

## Setup
1. Settings > Pages > Source: GitHub Actions.
2. Actions > Build board > Run workflow. It then runs twice a day.
3. Optional: Settings > Secrets and variables > Actions, add `ODDS_API_KEY` (the-odds-api.com) for sportsbook prop prices. Without it, NBA props are priced from Kalshi only.

It needs the public repos Edge-Finder and Player-Prop-Angle-Scanner, which collect the history.

## Files
- `models.py` the team models; `engine.py` blend, SD, pricing; `props.py` player projections (`python props.py` reruns the prop test, needs data/stats.csv and odds.csv)
- `live.py` ESPN BPI/FPI and prop prices; `generate.py` builds board.json and grades `data/log.csv`
- `test1.py` full backtest by sport; `check_log.py` checks the grader; `proptest.json` the saved prop test result

## What the test found
Betting every spot where all models agree and sit one SD from the line lost 7.5% per bet over 86,809 past bets. Model agreement does not mean the book is wrong. Use the board for fair prices and line shopping, and judge it by the forward log.

ESPN's BPI/FPI gets a 30% share when it loads. That share is a choice, not a tested number.

Data: ESPN, football-data.co.uk, nflverse, nfelo (Robby Greer), Kalshi.
