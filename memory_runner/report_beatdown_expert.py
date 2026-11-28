"""Compare a locked beatdown planner with the tower policy and the original runner."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from statistics import median

from report_tower_race import metrics
from train_beatdown_expert import paired_rows


def comparison(pairs):
    rows = list(pairs.values())
    result = {p:metrics([g[p] for g in rows]) for p in ('previous','incumbent','trained')}
    result['activated_games'] = sum(g['trained']['expert_steps']>0 for g in rows)
    ticks = [g['trained']['first_expert_tick'] for g in rows if g['trained']['first_expert_tick'] is not None]
    result['median_activation_seconds'] = median(ticks)/20 if ticks else None
    outcome_fields = ('win','draw','actions','play_reasons','own_tower_hp','enemy_tower_hp','last_tick')
    result['identical_to_incumbent'] = sum(all(g['trained'][f]==g['incumbent'][f] for f in outcome_fields)
                                           for g in rows)
    result['paired_gained_wins'] = sum(g['trained']['win'] and not g['incumbent']['win'] for g in rows)
    result['paired_lost_wins'] = sum(g['incumbent']['win'] and not g['trained']['win'] for g in rows)
    return result


def interval(pairs):
    by_deck = defaultdict(dict)
    for (deck,seed,_),g in pairs.items():
        seeds = by_deck[deck]
        seeds[seed] = seeds.get(seed,0)+int(g['trained']['win'])-int(g['incumbent']['win'])
    groups = [list(seeds.values()) for seeds in by_deck.values()]
    rng = random.Random(73119)
    delta = sorted(100*sum(sum(rng.choices(values,k=len(values))) for values in groups)/len(pairs)
                   for _ in range(5000))
    return [round(delta[124],2),round(delta[4874],2)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--games',type=Path,nargs='+',required=True)
    p.add_argument('--decks',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--expected-groups',type=int,required=True)
    a = p.parse_args()
    pairs = paired_rows(a.games)
    decks = json.loads(a.decks.read_text())
    if set(next(iter(pairs.values()))) != {'trained','incumbent','previous'}:
        raise ValueError('Expected three frozen policies')
    if {d for d,_,_ in pairs}!=set(decks):
        raise ValueError('Missing matchup')
    per_deck = {}
    for deck in decks:
        games = {k:v for k,v in pairs.items() if k[0]==deck}
        if len(games)!=2*a.expected_groups:
            raise ValueError(f'Incomplete benchmark for {deck}')
        per_deck[deck] = comparison(games)
    target = {'ground-beatdown','air-beatdown'}
    retained = {k:v for k,v in pairs.items() if k[0] not in target}
    result = dict(paired_games=len(pairs), decks=per_deck, overall=comparison(pairs),
                  other_fourteen=comparison(retained), paired_95_delta_pp=interval(pairs),
                  seeds_by_deck={d:sorted({s for name,s,_ in pairs if name==d}) for d in decks},
                  protocol='Level 11 CRForge scripted opponents. All three policies play each seed, deck and seat. '
                           'The interval resamples seeds within deck and keeps both seats together. '
                           'Plan timing excludes observation construction and device input.')
    a.out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')


if __name__ == '__main__':
    main()
