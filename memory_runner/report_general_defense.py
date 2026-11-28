"""Summarize paired, complete-match outcomes without counting the two seats as independent seeds."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median

import numpy as np


def summarize(path):
    games=defaultdict(dict)
    with path.open(encoding='utf8') as stream:
        for line in stream:
            row=json.loads(line)
            key=row['matchup'],row['seed'],row['seat']
            if row['policy'] in games[key] or row['forecast_error']:
                raise ValueError(f'Duplicate or faulty game: {key}')
            games[key][row['policy']]=row
    if not games or any(set(rows)!={'previous','trained'} for rows in games.values()):
        raise ValueError('Incomplete policy pair')
    by_deck=defaultdict(list)
    for (deck,seed,seat),pair in games.items():
        by_deck[deck].append((seed,seat,pair))
    def scores(rows):
        return dict(games=len(rows),wins=sum(r['win'] for r in rows),draws=sum(r['draw'] for r in rows),
                    mean_princess_hp=round(mean(r['princess'] for r in rows),1),
                    princess_towers_lost=sum(r['towers_lost'] for r in rows),
                    median_of_game_plan_medians_ms=round(median(r['median_plan_ms'] for r in rows),3),
                    median_of_game_plan_p95_ms=round(median(r['p95_plan_ms'] for r in rows),3),
                    encountered_opponent_cards=sorted({c for r in rows for c in r['opponent_plays']}))
    summary={name:scores([p[name] for p in games.values()]) for name in ('previous','trained')}
    deltas=[]
    seeds_per_deck={}
    breakdown={}
    rng=np.random.default_rng(351901)
    for deck,entries in by_deck.items():
        breakdown[deck]={name:scores([p[name] for _,_,p in entries]) for name in ('previous','trained')}
        seeds=defaultdict(list)
        for seed,seat,p in entries:
            seeds[seed].append((seat,p['trained']['princess']-p['previous']['princess']))
        if any(sorted(seat for seat,_ in d)!=[0,1] for d in seeds.values()):
            raise ValueError(f'Incomplete seat pair for deck {deck}')
        per_seed=[mean(delta for _,delta in d) for d in seeds.values()]
        seeds_per_deck[deck]=len(per_seed)
        deltas.append(rng.choice(per_seed,(2000,len(per_seed))).mean(1))
    interval=(np.quantile(np.stack(deltas).mean(0),[.025,.975]).round(1).tolist()
              if min(seeds_per_deck.values())>=2 else None)
    return dict(paired_games=len(games),decks=len(by_deck),policies=summary,by_deck=breakdown,
                mean_hp_gain=round(mean(p['trained']['princess']-p['previous']['princess'] for p in games.values()),1),
                seeds_per_deck=seeds_per_deck,paired_hp_interval_within_fixed_decks=interval)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('games',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    result=summarize(args.games)
    args.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(result['paired_games'],result['mean_hp_gain'],result['paired_hp_interval_within_fixed_decks'])
