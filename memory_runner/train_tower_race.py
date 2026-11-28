"""Small, single-worker policy search on complete matches. Selection uses terminal wins and the weaker tower."""
import argparse
from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path
import random
import statistics
import subprocess
import sys

from tower_race import TowerRace


FIELDS=('attack_elixir','cycle_elixir','chip_fraction','lane_weight','cover_depth','support_elixir')
BOUNDS=((4,9),(1,8),(.04,.95),(1000,18000),(8500,17000),(4,10))


def fit_score(rows):
    wins=statistics.mean(int(r['win'])+.5*int(r['draw']) for r in rows)
    weakest=statistics.mean(r['weakest_princess']/3052 for r in rows)
    lost=statistics.mean(r['towers_lost'] for r in rows)
    margin=statistics.mean(r['own_crowns']-r['other_crowns'] for r in rows)
    return dict(score=wins+.14*weakest-.10*lost+.035*margin,wins=sum(r['win'] for r in rows),
                games=len(rows),weakest_hp=round(weakest*3052,1),lost=sum(r['towers_lost'] for r in rows))


def rollout(folder,label,population,decks,seed,common):
    def save(name,value):
        p=folder/(label+'-'+name+'.json')
        p.write_text(json.dumps(value,indent=2)+'\n',encoding='utf8')
        return p
    pop=save('population',population)
    suite=save('decks',decks)
    out=folder/(label+'-games.jsonl')
    command=[sys.executable,'-u',str(Path(__file__).with_name('evaluate_defense_matches.py')),*common,
             '--opponent-decks',str(suite),'--race-population',str(pop),'--start',str(seed),'--groups','1','--out',str(out)]
    subprocess.run(command,check=True)
    groups=defaultdict(list)
    for line in out.read_text(encoding='utf8').splitlines():
        r=json.loads(line)
        if r['forecast_error']:
            raise ValueError('Unexpected forecast failure in training')
        groups[r['policy']].append(r)
    expected={(name,seed+i,seat) for i,name in enumerate(decks) for seat in (0,1)}
    if set(groups)!=set(population) or any(len(rows)!=len(expected) or
            {(r['matchup'],r['seed'],r['seat']) for r in rows}!=expected for rows in groups.values()):
        raise ValueError('Incomplete training episodes')
    scores={key:fit_score(rows) for key,rows in groups.items()}
    print(label,scores,flush=True)
    return scores


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,required=True)
    p.add_argument('--decks',type=Path,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--refine-from',type=Path,help='Explore allied coverage and spell value around a fitted strategy.')
    p.add_argument('benchmark_arguments',nargs=argparse.REMAINDER)
    a=p.parse_args()
    common=a.benchmark_arguments
    if common[:1]==['--']:
        common=common[1:]
    rng=random.Random(a.seed)
    decks=json.loads(a.decks.read_text(encoding='utf8'))
    names=list(decks)
    rng.shuffle(names)
    a.directory.mkdir(parents=True,exist_ok=True)
    # Stratified initial exploration of pacing, weak-lane priority and spell cycling.
    fields=list(FIELDS)
    bounds=list(BOUNDS)
    if a.refine_from:
        anchor=asdict(TowerRace.load(a.refine_from))
        bounds=[(max(lo,anchor[k]-.24*(hi-lo)),min(hi,anchor[k]+.24*(hi-lo)))
                for k,(lo,hi) in zip(fields,bounds)]
        fields.append('cover_ratio')
        bounds.append((.35,1.35))
    columns=[]
    for lo,hi in bounds:
        values=[lo+(hi-lo)*(j+rng.random())/6 for j in range(6)]
        rng.shuffle(values)
        columns.append(values)
    population={'initial-'+str(i):asdict(TowerRace(**dict(zip(fields,values)))) for i,values in enumerate(zip(*columns))}
    if a.refine_from:
        population['initial-0']=anchor
    first=rollout(a.directory,'explore',population,{k:decks[k] for k in names[:8]},a.seed,common)
    best=sorted(first,key=lambda k:first[k]['score'],reverse=True)[:2]
    final={k:population[k] for k in best}
    for i,k in enumerate(best):
        vals={f:round(max(lo,min(hi,population[k][f]+rng.gauss(0,(hi-lo)*.13))),4)
              for f,(lo,hi) in zip(fields,bounds)}
        final['refined-'+str(i)]=asdict(TowerRace(**vals))
    second=rollout(a.directory,'select',final,decks,a.seed+2000,common)
    winner=max(second,key=lambda k:second[k]['score'])
    result=dict(parameters=final[winner],training_seed=a.seed,selected=winner,
                training_episodes=sum(v['games'] for v in [*first.values(),*second.values()]),
                explore=first,selection=second)
    (a.directory/'selected.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
