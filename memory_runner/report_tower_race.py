"""Summarize complete paired tower-race benchmarks without counting missing games as losses."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import statistics


def metrics(rows):
    return dict(games=len(rows), wins=sum(r['win'] for r in rows), draws=sum(r['draw'] for r in rows),
                weakest_princess_hp=round(statistics.mean(r['weakest_princess'] for r in rows), 1),
                princess_towers_lost=sum(r['towers_lost'] for r in rows),
                both_princess_towers_standing=sum(r['weakest_princess']>0 for r in rows),
                both_princess_towers_lost=sum(r['towers_lost']==2 for r in rows),
                scoreless_losses=sum(not r['win'] and not r['draw'] and r['own_crowns']==0 for r in rows),
                fireball_lethal_casts=sum(r['fireball_lethal_casts'] for r in rows),
                fireball_lethal_decisions=sum(r['fireball_lethal_decisions'] for r in rows),
                median_game_plan_ms=round(statistics.median(r['median_plan_ms'] for r in rows), 3),
                median_game_p95_plan_ms=round(statistics.median(r['p95_plan_ms'] for r in rows), 3))


def summarize(files, decks):
    pairs=defaultdict(dict)
    for path in files:
        for line in path.read_text(encoding='utf8').splitlines():
            r=json.loads(line)
            pair=pairs[r['matchup'], r['seed'], r['seat']]
            if r['policy'] in pair or r['forecast_error']:
                raise ValueError('Duplicate game or forecast failure')
            pair[r['policy']]=r
    if not pairs or any(set(pair)!={'trained','previous'} for pair in pairs.values()):
        raise ValueError('Expected a complete previous/trained pair for every game')
    if {deck for deck,_,_ in pairs}!=set(decks):
        raise ValueError('Incomplete matchup suite')
    groups=defaultdict(list)
    deck_seeds=defaultdict(set)
    for (deck,seed,seat),pair in pairs.items():
        if seat not in (0,1) or (deck,seed,1-seat) not in pairs:
            raise ValueError('Missing mirrored seat')
        deck_seeds[deck].add(seed)
        groups[deck,seed].append(int(pair['trained']['win'])-int(pair['previous']['win']))
    if len({len(seeds) for seeds in deck_seeds.values()})!=1:
        raise ValueError('Unequal deck sample sizes')
    def sides(matches):
        return {key:metrics([pair[key] for pair in matches]) for key in ('previous','trained')}
    # Resample paired seeds within each deck; retain both seats together.
    rng=random.Random(9172)
    by_deck=[[sum(groups[deck,seed]) for seed in sorted(seeds)] for deck,seeds in deck_seeds.items()]
    bootstrap=sorted(100*sum(sum(rng.choices(group,k=len(group))) for group in by_deck)/len(pairs)
                     for _ in range(5000))
    return dict(overall=sides(pairs.values()), paired_games=len(pairs), matchup_count=len(decks),
                gained_wins=sum(pair['trained']['win'] and not pair['previous']['win'] for pair in pairs.values()),
                lost_wins=sum(pair['previous']['win'] and not pair['trained']['win'] for pair in pairs.values()),
                win_delta_pp=round(100*sum(sum(diff) for diff in groups.values())/len(pairs),2),
                paired_seed_bootstrap_95_pp=[round(bootstrap[124],2),round(bootstrap[4874],2)],
                decks={d:sides([v for (k,_,_),v in pairs.items() if k==d]) for d in decks},
                seeds_by_deck={d:sorted(seeds) for d,seeds in deck_seeds.items()})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--decks',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('games',type=Path,nargs='+')
    args=p.parse_args()
    report=summarize(args.games,json.loads(args.decks.read_text(encoding='utf8')))
    args.out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
