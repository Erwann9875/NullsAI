"""Fit public reveal cues from paired losses and select a bounded planner on complete games."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean


def paired_rows(paths):
    pairs = defaultdict(dict)
    for path in paths:
        for line in path.read_text(encoding='utf8').splitlines():
            row = json.loads(line)
            key = row['matchup'], row['seed'], row['seat']
            if row['policy'] in pairs[key] or row['forecast_error']:
                raise ValueError('Duplicate game or forecast failure')
            pairs[key][row['policy']] = row
    if not pairs or len({frozenset(v) for v in pairs.values()}) != 1:
        raise ValueError('Incomplete policy comparison')
    if any((d,s,1-i) not in pairs for d,s,i in pairs):
        raise ValueError('Missing mirrored seat')
    return pairs


def fit_cues(pairs, decks, targets, catalog):
    # Training knows the benchmark decks. At inference the only features are observed cards.
    for deck in targets:
        games = [p for (d,_,_),p in pairs.items() if d == deck]
        if not games or sum(p['previous']['win']-p['trained']['win'] for p in games) <= 0:
            raise ValueError(f'No demonstrated specialist advantage on {deck}')
    outside = {card for d,cards in decks.items() if d not in targets for card in cards}
    allowed = {r['id'].replace('_','-') for r in catalog if r['kind']=='troop' and
               (r.get('flying') or r.get('target')=='buildings' or
                (r.get('range',0)<2000 and r.get('elixir',0)>=4))}
    examples = [p['trained']['opponent_plays'] for (d,_,_),p in pairs.items() if d in targets]
    candidates = sorted(set().union(*map(set,examples)) & allowed - outside)
    chosen = []
    def delay(cards):
        return mean(next((i for i,c in enumerate(game[:5]) if c in cards),5) for game in examples)
    while set(candidates)-set(chosen):
        best = min((c for c in candidates if c not in chosen), key=lambda c:delay([*chosen,c]))
        if delay(chosen)-delay([*chosen,best]) < .02:
            break
        chosen.append(best)
    if not chosen:
        raise ValueError('No discriminating troop reveals')
    return chosen


def select(pairs, variants, targets):
    policies = next(iter(pairs.values()))
    if set(policies) != {'incumbent','previous',*variants}:
        raise ValueError('Incomplete candidate population')
    scores = {}
    for name,settings in variants.items():
        wins = {}
        gains = []
        for deck in targets:
            rows = [p for (d,_,_),p in pairs.items() if d==deck]
            wins[deck] = sum(p[name]['win'] for p in rows)
            gains.append(mean(p[name]['win']-p['incumbent']['win'] for p in rows))
        protected = [p for (d,_,_),p in pairs.items() if d not in targets]
        if any(p[name]['expert_steps'] or p[name]['own_tower_hp']!=p['incumbent']['own_tower_hp']
               or p[name]['enemy_tower_hp']!=p['incumbent']['enemy_tower_hp'] for p in protected):
            continue
        if min(gains) <= 0:
            continue
        scores[name] = (min(gains),mean(gains),-settings['width']*settings['horizon']/settings['interval'])
        print(name, 'wins', wins, 'paired gains', gains)
    if not scores:
        raise ValueError('No candidate improved both targets while retaining the control decks')
    return max(scores,key=scores.get)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['fit','select'])
    p.add_argument('--games', type=Path, nargs='+', required=True)
    p.add_argument('--targets', nargs='+', default=['ground-beatdown','air-beatdown'])
    p.add_argument('--decks', type=Path)
    p.add_argument('--catalog', type=Path)
    p.add_argument('--variants', type=Path)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    pairs = paired_rows(a.games)
    targets = set(a.targets)
    if a.mode == 'fit':
        cues = fit_cues(pairs,json.loads(a.decks.read_text()),targets,json.loads(a.catalog.read_text(encoding='utf8')))
        budgets = {'distilled':(0,100,20),'short':(5,100,20),'paced':(7,150,30),'full':(7,150,20)}
        result = {n:dict(cards=cues,width=w,horizon=h,interval=i) for n,(w,h,i) in budgets.items()}
    else:
        variants = json.loads(a.variants.read_text())
        name = select(pairs,variants,targets)
        result = {'trained':variants[name]}
        print('Selected',name)
    a.out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')


if __name__ == '__main__':
    main()
