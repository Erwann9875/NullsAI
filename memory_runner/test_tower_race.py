from dataclasses import asdict, replace
import hashlib
import json
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from defense_responses import Unit
from tower_race import TowerRace
from train_tower_race import fit_score


policy = TowerRace(7, 6, .23, 12000, 13000, 8)


def tower(owner, side, hp):
    return NS(owner=owner, tower_kind='princess_'+side, hitpoints=hp, max_hitpoints=3052,
              active=hp>0, position=(3500 if side=='left' else 14500, 6500 if owner==0 else 25500))


def test_weak_lane_wins_ties_and_irrelevant_threat_stays_excluded():
    obs=NS(towers=[tower(0,'left',2200),tower(0,'right',200)])
    units=[Unit(i,None,'knight',x,14500,False,False,1000) for i,x in enumerate([3500,14500,14500])]
    priorities={0:14500,1:14500,2:math.inf}
    policy.priorities(obs,units,priorities)
    assert priorities[1]<priorities[0]<priorities[2]
    assert math.isinf(priorities[2])


def test_legal_fireball_takes_low_tower_under_pressure():
    legal=np.ones((32,18),dtype=bool)
    obs=NS(towers=[tower(1,'left',3000),tower(1,'right',113)],tick=2600,
           action_mask=NS(placement_masks={'0':{'row_major':legal}}))
    enemy=Unit(1,None,'knight',3500,7000,False,False,1000)
    move=policy.attack(obs,[enemy],[],[enemy],{'fireball':0},4.)
    assert (move.card, move.x, move.y)==('fireball',14500,25500)
    legal[:]=False
    assert policy.attack(obs,[enemy],[],[enemy],{'fireball':0},4.) is None


def test_ground_defender_cannot_cover_air_pressure_or_the_opposite_lane():
    refined=replace(policy,cover_ratio=1.)
    obs=NS(towers=[tower(0,'left',1000),tower(0,'right',3000)])
    balloon=Unit(1,None,'balloon',3500,12500,True,True,700)
    ground=Unit(2,None,'cannon',5000,9500,False,False,800)
    musketeer=replace(ground,name='musketeer')
    assert not refined.covered(obs,[ground],[balloon])
    assert not refined.covered(obs,[replace(musketeer,x=12500)],[balloon])
    assert refined.covered(obs,[musketeer],[balloon])


def test_fitness_prefers_finishing_and_protecting_weaker_tower():
    lost=dict(win=False,draw=False,weakest_princess=0,towers_lost=1,own_crowns=0,other_crowns=1)
    won=dict(lost,win=True,own_crowns=2)
    protected=dict(won,weakest_princess=300,towers_lost=0)
    assert fit_score([protected])['score']>fit_score([won])['score']>fit_score([lost])['score']


def test_bundle_checks_exact_defensive_weights(tmp_path):
    context=tmp_path/'tower-race-context.npz'
    context.write_bytes(b'evaluated')
    manifest=tmp_path/'tower-race.json'
    manifest.write_text(json.dumps(dict(parameters=asdict(policy),
                            context_sha256=hashlib.sha256(context.read_bytes()).hexdigest())))
    assert TowerRace.load_bundle(manifest)==(policy,context)
    context.write_bytes(b'different')
    with pytest.raises(ValueError,match='context'):
        TowerRace.load_bundle(manifest)
