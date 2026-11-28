"""Paired CRForge matches running the two local memory policies' normal decision methods."""
from collections import Counter
import copy
import importlib.util
import json
import os
from pathlib import Path
import random
import shutil
import statistics
import sys
import time
from types import SimpleNamespace as NS

os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np

from defense_responses import Unit, CARDS, building_name
from defense_trials import TOWERS
from runtime import configure
from support import limit_cpu

opponents={
    'siege':['x-bow','tesla','archers','knight','skeletons','ice-spirit','fireball','the-log'],
    'balloon':['balloon','baby-dragon','lumberjack','bowler','ice-golem','freeze','barbarian-barrel','tornado'],
    'beatdown':['giant','prince','dark-prince','mega-minion','musketeer','fireball','zap','minions'],
    'hog':list(CARDS)}


def load_previous(path):
    spec=importlib.util.spec_from_file_location('bench_legacy',path)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    return mod.MemoryPolicy


def actor(cls, paths):
    from native_runner.live_probe.live_observation import LiveObservationBuilder
    return cls(LiveObservationBuilder(allow_unknown_entities=True), paths, controller=object())


class Player:
    def __init__(self,arena,i,seat,template,new,facts,reverse):
        from live_decision import GreedyPolicy
        self.facts,self.reverse=facts,reverse
        self.p=copy.copy(template)
        if getattr(self.p,'forecast',None):
            self.p.forecast=copy.copy(template.forecast)
            self.p.forecast.reset()
        self.p.builder=NS(pending=[])
        self.p.fast=GreedyPolicy(template.fast.agent)
        self.p.inputs=NS(card=lambda c:c,events=[],seen=[],enemy_elixir=5.)
        self.p.recent=None
        self.p.submitted_focus={}
        self.p.elixir_cap=None
        self.arena,self.i,self.seat,self.new=arena,i,seat,new
        self.last_tick=-1
        self.last_decision=-20
        self.events={}
        self.pending=[]
        self.seen={}
        self.origins={}
        self.names={}
        self.timings=[]
        self.plays=Counter()
        self.uses=Counter()
        self.reasons=Counter()
        self.fireball_windows=0
        self.fireball_targets_hit=0
        self.expert_steps=0
        self.first_expert_tick=None
        self.trace=None
        self.teacher=None
        self.defense_collector=None

    def name(self,idx):
        if idx not in self.names:
            s=self.arena.vocabulary[idx] if idx>=0 else ''
            self.names[idx]=self.reverse.get(s,building_name(s))
        return self.names[idx]

    def action(self):
        s=self.arena.schema
        v=self.arena.observations[self.i,self.seat]
        field=lambda k:s.field(v,k)
        t=int(field('tick'))
        self.p.inputs.enemy_elixir=min(10.,self.p.inputs.enemy_elixir+max(0,t-self.last_tick)*.05/2.8*(2 if t>=2400 else 1))
        self.last_tick=t
        for j in range(min(field('enemy_play_count'),s.enemy_play_rows)):
            idx=int(field('enemy_play_card')[j])
            age=int(field('enemy_play_ticks')[j])
            x,y=int(field('enemy_play_x')[j]),int(field('enemy_play_y')[j])
            if idx<0 or age<=0 or x<0 or y<0:
                continue
            name=self.name(idx)
            key=('opp',t-age,idx,x,y)
            if key not in self.events:
                self.events[key]=dict(side='opponent',event_type='card_play',seconds=(t-age)/20,card=name,x=x,y=y)
                self.p.inputs.enemy_elixir=max(0.,self.p.inputs.enemy_elixir-self.facts.get(name,{}).get('elixir',0))
                if name not in self.p.inputs.seen:
                    self.p.inputs.seen.append(name)
        self.p.inputs.seen=self.p.inputs.seen[:8]
        remaining=[]
        self.p.builder.pending=[]
        for due,submitted,move,focus in self.pending:
            if due>=t:
                remaining.append((due,submitted,move,focus))
                self.p.builder.pending.append(NS(requested_tick=submitted))
            else:
                self.events['own',due,move.card]=dict(side='team',event_type='card_play',seconds=due/20,card=move.card,x=move.x,y=move.y)
                if focus is not None:
                    self.p.recent=(focus.id,t,focus.y)
                self.p.submitted_focus.pop(submitted,None)
        self.pending=remaining
        self.p.inputs.events=sorted(self.events.values(),key=lambda e:e['seconds'])[-128:]
        hand=[self.name(int(k)) for k in field('hand_card')]
        if any(c not in CARDS for c in hand):
            return 0
        features=np.zeros(58,dtype='float32')
        towers=[]
        for i,z in enumerate(TOWERS):
            prefix=('own_' if z.owner==0 else 'enemy_')+z.tower_kind.replace('princess_','')
            hp,maxhp=field(prefix+'_hp'),field(prefix+'_max_hp')
            towers.append(NS(owner=z.owner,tower_kind=z.tower_kind,active=hp>0,position=z.position,
                             hitpoints=hp,max_hitpoints=maxhp))
            features[i]=max(0,hp)/max(1,maxhp)
        balance=max(0,field('elixir')-field('elixir_reserved'))/10000
        features[6:10]=balance/10,self.p.inputs.enemy_elixir/10,min(1.,t/7200),min(1.,len(self.pending)/4)
        bins=features[10:].reshape(2,3,2,4)
        units=[]
        allies=[]
        for e in s.entities(v):
            val=lambda k:int(e[s.entity[k]])
            flags=val('flags')
            if val('kind')!=s.kinds['character'] or val('side') not in (0,1) or not flags&s.flags['alive']:
                continue
            if flags & (s.flags['underground']|s.flags['hidden']|s.flags['invisible']):
                continue
            structure=bool(flags&s.flags['building'])
            x,y=val('x'),val('y')
            if x<0 or y<0:
                continue
            raw_hp=val('hp')
            hp=raw_hp if raw_hp>=0 else None
            air=bool(flags&s.flags['air'])
            if not structure:
                bins[val('side'),min(2,y*3//32000),int(x>=9000)]+=(.2,(hp or 0)/6000,.2 if hp is None else 0.,.2 if air else 0)
            if val('side')==0 and (getattr(self.p,'tower_race',None) or
                    ((self.teacher or getattr(self.p,'match_strategy',None)) and (self.p.forecast or self.name(val('row')) in {'musketeer','cannon','ice-golem','hog-rider'}))):
                allies.append(Unit(val('id'),None,self.name(val('row')),x,y,air,False,hp,structure=structure))
            if val('side')!=1 or (structure and not self.new):
                continue
            eid=val('id')
            name=self.name(val('row'))
            px,py,pt=self.seen.get(eid,(x,y,t-1))
            self.seen[eid]=(x,y,t)
            self.origins.setdefault(eid,y)
            units.append(Unit(eid,None,name,x,y,air,self.facts.get(name,{}).get('target')=='buildings',hp,
                              (x-px)/max(1,t-pt),(y-py)/max(1,t-pt),structure,None,self.origins[eid]))
        np.clip(bins,0,2,out=bins)
        self.p.allies=allies
        if t-self.last_decision<(5 if any(u.y<=21000 for u in units) else 20):
            return 0
        self.last_decision=t
        masks=self.arena.masks[self.i,self.seat,1:2305].reshape(4,32,18)
        obs=NS(tick=t,towers=towers,players=[NS(hand=hand,elixir_exact=balance)],
               action_mask=NS(reasons={'effective_elixir':balance},hand_slots=masks.any(axis=(1,2)),
                              placement_masks={str(i):{'row_major':m} for i,m in enumerate(masks)}))
        start=time.perf_counter()
        if self.teacher:
            move,focus=self.teacher.choose(self,obs,units,allies,hand,balance)
        else:
            move,focus=self.p.plan(obs,units,features)
        self.timings.append((time.perf_counter()-start)*1000)
        if getattr(self.p,'using_expert',False):
            self.expert_steps+=1
            if self.first_expert_tick is None:
                self.first_expert_tick=t
        if not self.pending and 'fireball' in hand:
            spell_mask=masks[hand.index('fireball')]
            targets=[z for z in towers if z.owner==1 and 0<z.hitpoints<=159
                     and spell_mask[int(z.position[1]//1000),int(z.position[0]//1000)]]
            if targets:
                self.fireball_windows+=1
                if move.card=='fireball' and any((move.x-z.position[0])**2+(move.y-z.position[1])**2<=1500**2 for z in targets):
                    self.fireball_targets_hit+=1
        if self.defense_collector:
            self.defense_collector.observe(self,obs,units,hand,move)
        if self.trace is not None:
            self.trace.write(json.dumps(dict(tick=t,seat=self.seat,policy=self.i,elixir=balance,hand=hand,
                                             reason=move.reason,card=move.card,tile=[move.x//1000,move.y//1000],
                                             threats=[(u.name,u.x,u.y) for u in units],hp=[z.hitpoints for z in towers]))+'\n')
        if move.wait:
            return 0
        if not masks[move.slot,move.y//1000,move.x//1000]:
            raise RuntimeError('Illegal placement')
        self.pending.append((t+s.play_delay_ticks,t,move,focus))
        self.p.submitted_focus[t]=focus
        self.plays[move.card]+=1
        self.reasons[move.reason]+=1
        if focus:
            self.uses[focus.name]+=1
        return s.play(move.slot,move.x//1000,move.y//1000)


def main():
    import argparse
    args=argparse.ArgumentParser()
    args.add_argument('--out',type=Path,required=True)
    args.add_argument('--groups',type=int,default=4)
    args.add_argument('--start',type=int,default=827100)
    args.add_argument('--matchups',nargs='+',choices=opponents,default=list(opponents))
    args.add_argument('--opponent-decks',type=Path,help='JSON mapping of matchup names to eight-card decks.')
    args.add_argument('--coverage-roster',type=Path,help='During training rotate novel legal opponent cards using this roster mapping.')
    args.add_argument('--candidate-context',type=Path,help='Evaluate an alternative replay head against the installed head.')
    race_group=args.add_mutually_exclusive_group()
    race_group.add_argument('--race-population',type=Path,help='Train tower strategies with full episode returns on paired seeds.')
    race_group.add_argument('--race-policy',type=Path,help='Evaluate one frozen tower strategy against the original policy.')
    race_group.add_argument('--beatdown-variants',type=Path,help='Benchmark public-card routing settings alongside both controls.')
    args.add_argument('--tower-incumbent-source',type=Path,help='Frozen tower-policy source before the beatdown fix.')
    args.add_argument('--trace',type=Path)
    args.add_argument('--match-strategy',type=Path)
    args.add_argument('--rollout-head',type=Path)
    args.add_argument('--public-classes',type=Path)
    args.add_argument('--fit-strategies',type=Path,help='Evaluate a JSON mapping of named parameter sets on common training games.')
    args.add_argument('--reference-bot',action='store_true',help='Include CRForge scripted control on the player deck for calibration.')
    args.add_argument('--teacher-data',type=Path)
    args.add_argument('--defense-returns',type=Path,help='Sample same-board action rewards during normal policy play.')
    args.add_argument('--collection-without-shadow',action='store_true',
                      help='During return collection use the cheap policy to visit boards. Score actions in the actual simulator.')
    args.add_argument('--horizon',type=int,default=170)
    args.add_argument('--teacher-interval',type=int,default=30)
    args.add_argument('--teacher-objective',choices=('initial','balanced'),default='balanced')
    for name in ('reference','firstlight','simulator','tables','base','checkpoint','tile-prior','defense-responses','baseline-source'):
        args.add_argument('--'+name,type=Path,required=True)
    a=args.parse_args()
    if a.collection_without_shadow and not a.defense_returns:
        raise ValueError('The lower-cost visitation policy is only available for training collection')
    if a.coverage_roster and not a.defense_returns:
        raise ValueError('The forced card rotation is for training collection')
    limit_cpu()
    configure(a.firstlight,a.reference)
    sys.path.insert(0,str(a.simulator.resolve()/'python'))
    java=shutil.which('java')
    if java:
        os.environ.setdefault('JAVA_HOME',str(Path(java).resolve().parents[1]))
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from crforge_env import VectorBattle,LadderConfig,ScriptedBot
    from memory_policy import MemoryPolicy
    catalog=json.loads((a.reference/'engine/data/cards.json').read_text(encoding='utf8'))
    facts={r['id'].replace('_','-'):r for r in catalog}
    native={k:r['sc_name'] for k,r in facts.items()}
    reverse={v:k for k,v in native.items()}
    roster=json.loads(a.coverage_roster.read_text(encoding='utf8')) if a.coverage_roster else None
    if roster:
        reverse.update({record['native']:slug for slug,record in roster.items()})
    variants=None
    if a.race_policy or a.race_population:
        a.beatdown_settings={}
    if a.beatdown_variants:
        variants=json.loads(a.beatdown_variants.read_text(encoding='utf8'))
        if not variants or {'previous','incumbent'} & variants.keys() or not a.tower_incumbent_source:
            raise ValueError('Expected named beatdown settings and a frozen tower-policy reference')
        a.beatdown_settings=max(variants.values(),key=lambda p:p['width'])
    installed=actor(MemoryPolicy,a)
    trained=copy.copy(installed)
    if a.collection_without_shadow:
        trained.forecast=None
    if a.candidate_context:
        from response_context import ContextHead
        trained.context=ContextHead(a.candidate_context)
    if a.race_policy:
        from tower_race import TowerRace
        trained.tower_race=TowerRace.load(a.race_policy)
        trained.forecast=None
    if variants:
        from dataclasses import replace
        from beatdown_expert import BeatdownExpert
        templates={'previous':actor(load_previous(a.baseline_source),a),
                   'incumbent':actor(load_previous(a.tower_incumbent_source),a)}
        for name,settings in variants.items():
            expert=BeatdownExpert(**settings)
            variant=copy.copy(trained)
            variant.beatdown_expert=expert
            variant.match_strategy=replace(installed.match_strategy,search_width=expert.width,
                                           horizon=expert.horizon,rollout_interval=expert.interval)
            if not expert.width:
                variant.forecast=None
            templates[name]=variant
    elif a.race_population:
        from tower_race import TowerRace
        templates={}
        for label,params in json.loads(a.race_population.read_text(encoding='utf8')).items():
            variant=copy.copy(trained)
            variant.tower_race=TowerRace(**params)
            variant.forecast=None
            templates[label]=variant
    elif a.defense_returns:
        if a.teacher_data or a.fit_strategies or a.reference_bot:
            raise ValueError('Collect defensive rewards from a single playing policy')
        templates={'collector':trained}
    elif a.teacher_data:
        templates={'teacher':trained}
    elif a.fit_strategies:
        from match_strategy import MatchStrategy
        templates={}
        for name,params in json.loads(a.fit_strategies.read_text(encoding='utf8')).items():
            policy=copy.copy(trained)
            policy.match_strategy=MatchStrategy(**params)
            templates[name]=policy
    else:
        baseline=(installed if a.baseline_source.resolve()==Path(__file__).with_name('memory_policy.py').resolve()
                  else actor(load_previous(a.baseline_source),a))
        templates={'previous':baseline,'trained':trained}
    if a.reference_bot:
        templates['scripted']=trained
    names=list(templates)
    width=len(names)
    from contextlib import nullcontext
    data_path=a.teacher_data or a.defense_returns
    with (data_path.open('xb') if data_path else nullcontext()) as data,(a.trace.open('x',encoding='utf8') if a.trace else nullcontext()) as trace, a.out.open('x',encoding='utf8') as out,VectorBattle(width,1,install=a.simulator/'env/build/install/env',tables=a.tables,
              config=LadderConfig(decision_ticks=10,level=11,tower_level=11,mask_version=2),
              jvm_args=('-Xmx256m','-XX:ActiveProcessorCount=1','-XX:+UseSerialGC')) as arena:
        bot=ScriptedBot()
        bot.bind(arena)
        suite=json.loads(a.opponent_decks.read_text(encoding='utf8')) if a.opponent_decks else opponents
        if not suite or any(len(deck)!=8 or len(set(deck))!=8 for deck in suite.values()):
            raise ValueError('Each evaluation deck must contain eight different cards')
        for i in range(a.groups):
            for j,(matchup,deck) in enumerate(suite.items()):
                if not a.opponent_decks and matchup not in a.matchups:
                    continue
                seed=a.start+i*100+j
                for seat in (0,1):
                    rng=random.Random(seed)
                    d=[native[n] for n in CARDS];e=[native.get(n,n) for n in deck]
                    rng.shuffle(d);rng.shuffle(e)
                    arena.reset([seed]*width,e if seat else d,d if seat else e)
                    players=[Player(arena,k,seat,p,hasattr(p,'responses'),facts,reverse) for k,p in enumerate(templates.values())]
                    for player in players:
                        player.trace=trace
                        if names[player.i]=='teacher':
                            from rollout_teacher import RolloutTeacher
                            player.teacher=RolloutTeacher(data,a.horizon,a.teacher_interval,a.teacher_objective)
                        if a.defense_returns:
                            from general_defense_rollouts import DefenseCollector
                            player.defense_collector=DefenseCollector(data,a.horizon,a.teacher_interval)
                    randoms=[np.random.default_rng(seed) for _ in players]
                    if roster:
                        from general_defense_roster import CoverageOpponent
                        opposing=[CoverageOpponent(arena,bot,roster) for _ in players]
                    else:
                        opposing=[bot]*len(players)
                    script_rng=np.random.default_rng(seed)
                    done=set()
                    while len(done)<width:
                        arena.actions.fill(0)
                        for k,p in enumerate(players):
                            if k not in done:
                                arena.actions[k,seat]=(bot(arena.observations[k,seat],arena.masks[k,seat],script_rng)
                                                       if names[k]=='scripted' else p.action())
                                arena.actions[k,1-seat]=opposing[k](arena.observations[k,1-seat],arena.masks[k,1-seat],randoms[k])
                        arena.step()
                        for k,p in enumerate(players):
                            if k in done:
                                continue
                            info=arena.info(k)
                            if info['fault'] or info['illegal_0'] or info['illegal_1'] or info['truncated']:
                                raise RuntimeError(str(info))
                            if not arena.dones[k]:
                                continue
                            done.add(k)
                            view=arena.observations[k,seat]
                            row=dict(seed=seed,seat=seat,matchup=matchup,policy=names[k],
                                     win=info['winner']==seat,draw=info['winner']==arena.schema.winner_draw,
                                     princess=sum(max(0,arena.schema.field(view,key)) for key in ('own_left_hp','own_right_hp')),
                                     enemy_princess=sum(max(0,arena.schema.field(view,key)) for key in ('enemy_left_hp','enemy_right_hp')),
                                     own_crowns=arena.schema.field(view,'crowns'),other_crowns=arena.schema.field(view,'crowns_enemy'),
                                     median_plan_ms=statistics.median(p.timings) if p.timings else None,
                                     p95_plan_ms=float(np.quantile(p.timings,.95)) if p.timings else None,
                                     forecast_error=p.p.forecast.error if getattr(p.p,'forecast',None) else None,
                                     actions=p.plays,defended=p.uses,opponent_plays=p.p.inputs.seen,
                                     towers_lost=sum(arena.schema.field(view,key)<=0 for key in ('own_left_hp','own_right_hp')))
                            own_hp=[max(0,int(arena.schema.field(view,'own_'+z+'_hp'))) for z in ('left','right','king')]
                            enemy_hp=[max(0,int(arena.schema.field(view,'enemy_'+z+'_hp'))) for z in ('left','right','king')]
                            row.update(weakest_princess=min(own_hp[:2]),own_tower_hp=own_hp,enemy_tower_hp=enemy_hp,
                                       last_tick=int(arena.schema.field(view,'tick')),play_reasons=p.reasons,
                                       expert_steps=p.expert_steps,first_expert_tick=p.first_expert_tick,
                                       fireball_lethal_decisions=p.fireball_windows,fireball_lethal_casts=p.fireball_targets_hit)
                            out.write(json.dumps(row)+'\n');out.flush()
            print('Finished seed group',i+1,flush=True)


if __name__=='__main__':
    main()
