from types import SimpleNamespace as NS

import pytest

from beatdown_expert import BeatdownExpert
from train_beatdown_expert import fit_cues, select


def test_route_needs_observed_evidence_and_persists_from_reveal_history():
    expert = BeatdownExpert(['giant', 'balloon'], 5, 100, 20)
    assert not expert.recognizes([], [NS(name='knight')])
    assert expert.recognizes([], [NS(name='giant')])
    assert expert.recognizes(['balloon'], [])
    assert not expert.recognizes(['royal-giant'], [])


def test_cue_fit_rejects_troops_shared_with_a_protected_deck():
    pairs = {('target',1,0):{'previous':{'win':True},'trained':{'win':False,'opponent_plays':['knight','giant']}}}
    decks = {'target':['knight','giant'],'protected':['knight','archers']}
    catalog = [{'id':name,'kind':'troop','target':'buildings'} for name in ('knight','giant')]
    assert fit_cues(pairs,decks,{'target'},catalog) == ['giant']


def test_pooled_wins_cannot_hide_a_target_loss_or_a_changed_control():
    def row(win, expert=False):
        return {'win':win,'expert_steps':int(expert),'own_tower_hp':[100,200,300],
                'enemy_tower_hp':[300,200,100]}
    settings = {'fast':{'width':0,'horizon':100,'interval':20}}
    pairs = {(deck,1,0):{'incumbent':row(False),'previous':row(False),'fast':row(True,True)}
             for deck in ('air','giant','control')}
    with pytest.raises(ValueError):
        select(pairs,settings,{'air','giant'})
    pairs['control',1,0]['fast']=row(False)
    pairs['air',1,0]['fast']=row(False,True)
    with pytest.raises(ValueError):
        select(pairs,settings,{'air','giant'})
    pairs['air',1,0]['fast']=row(True,True)
    assert select(pairs,settings,{'air','giant'}) == 'fast'
