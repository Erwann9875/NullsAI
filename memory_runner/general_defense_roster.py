"""Build seeded eight-card training decks covering every replay family mapped to a simulator card."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import random
import re


def compact(name):
    return ''.join(c for c in name.lower() if c.isalnum())


def generate(cache,reference,tables,firstlight,seed):
    vocab=json.loads((cache/'manifest.json').read_text(encoding='utf8'))['cards']
    families={re.sub(r'-(?:ev\d+|hero)$','',n) for n in vocab if not n.startswith(('_','<'))}
    canonical={compact(n):n for n in families}
    upstream=json.loads((reference/'engine/data/policy_card_aliases.json').read_text(encoding='utf8'))['cards']
    known={r['numeric_id']:r['policy_id'] for r in upstream if r.get('numeric_id') is not None and r['policy_id'] in families}
    spec=importlib.util.spec_from_file_location('local_card_names',firstlight/'native_runner/card_names.py')
    labels=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(labels)
    cards={}
    for file in ('spells_characters','spells_buildings','spells_other'):
        table=json.loads((tables/(file+'.json')).read_text(encoding='utf8'))
        for name,row in table['rows'].items():
            ident=table['id']*1_000_000+row['index']
            label=labels.CARD_NAMES.get(ident,('',name))[1]
            family=known.get(ident) or canonical.get(compact(label)) or canonical.get(compact(name))
            if family is None:
                continue
            if family in cards:
                raise ValueError(f'Ambiguous playable record for {family}: {cards[family]} and {name}')
            cards[family]=dict(native=name,id=ident,kind=file,cost=row['columns'].get('ManaCost') or 0)
    if set(cards)!=families:
        raise ValueError(f'Missing simulator rows for {sorted(families-set(cards))}')
    rng=random.Random(seed)
    decks=[[] for _ in range(math.ceil(len(cards)/8))]
    for kind in ('spells_other','spells_buildings','spells_characters'):
        pool=[n for n,v in cards.items() if v['kind']==kind]
        rng.shuffle(pool)
        for name in pool:
            allowed=[d for d in decks if len(d)<8]
            rng.shuffle(allowed)
            chosen=min(allowed,key=lambda d:(sum(cards[n]['kind']==kind for n in d),len(d),
                                             sum(cards[n]['cost'] for n in d)))
            chosen.append(name)
    for deck in decks:
        while len(deck)<8:
            deck.append(rng.choice([n for n in sorted(cards) if n not in deck and cards[n]['kind']=='spells_characters']))
        rng.shuffle(deck)
    return {f'rotation-{i+1:02d}':[cards[n]['native'] for n in d] for i,d in enumerate(decks)},cards


class CoverageOpponent:
    """Rotate the eight opponent cards through legal plays, then return to the regular bot."""
    def __init__(self,arena,bot,metadata):
        self.arena=arena
        self.bot=bot
        self.rows={v['native']:v for v in metadata.values()}
        self.played=set()

    def __call__(self,obs,mask,rng):
        import numpy as np
        schema=self.arena.schema
        if len(self.played)>=8 or schema.field(obs,'pending_count')>0:
            return self.bot(obs,mask,rng)
        slots=mask[1:2305].reshape(4,32,18)
        hand=[self.arena.vocabulary[i] if i>=0 else '' for i in schema.field(obs,'hand_card')]
        unseen=[i for i,n in enumerate(hand) if n and n not in self.played]
        eligible=[i for i in unseen if slots[i].any()]
        if eligible:
            narrowed=mask.copy()
            choices=narrowed[1:2305].reshape(4,32,18)
            for i in range(4):
                if i not in eligible:
                    choices[i]=0
            action=self.bot(obs,narrowed,rng)
            if not 1<=action<=2304:
                slot=int(rng.choice(eligible))
                target_col=int(rng.choice([3,14]))
                target_row={'spells_other':25,'spells_buildings':12,'spells_characters':14}[self.rows[hand[slot]]['kind']]
                rows,cols=np.nonzero(slots[slot])
                closest=int(np.argmin((cols-target_col)**2+(rows-target_row)**2))
                action=schema.play(slot,int(cols[closest]),int(rows[closest]))
        elif unseen:
            return 0
        else:
            action=self.bot(obs,mask,rng)
        if 1<=action<=2304:
            self.played.add(hand[(action-1)//576])
        return action


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('cache','reference','tables','firstlight','out','mapping'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--seed',type=int,required=True)
    a=p.parse_args()
    decks,cards=generate(a.cache,a.reference,a.tables,a.firstlight,a.seed)
    a.out.write_text(json.dumps(decks,indent=2)+'\n',encoding='utf8')
    a.mapping.write_text(json.dumps(cards,indent=2)+'\n',encoding='utf8')
    print(f'{len(cards)} verified card families across {len(decks)} decks.')
