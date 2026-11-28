"""Shared, full-match-trained lane selection, elixir reserves and finishing decisions."""
from dataclasses import dataclass
import hashlib
import json
import math

from defense_responses import can_hit


@dataclass(frozen=True)
class TowerRace:
    attack_elixir: float
    cycle_elixir: float
    chip_fraction: float
    lane_weight: float
    cover_depth: float
    support_elixir: float
    cover_ratio: float = 0.

    def __post_init__(self):
        for value,lo,hi in ((self.attack_elixir,4,10),(self.cycle_elixir,1,10),(self.chip_fraction,0,1),
                            (self.lane_weight,0,20000),(self.cover_depth,7000,20000),(self.support_elixir,4,10),
                            (self.cover_ratio,0,2)):
            if not math.isfinite(value) or not lo<=value<=hi:
                raise ValueError('Invalid tower-race policy parameters')

    @classmethod
    def load(cls,path):
        return cls(**json.loads(path.read_text(encoding='utf8'))['parameters'])

    @classmethod
    def load_bundle(cls,path,manifest=None):
        if manifest is None:
            manifest=json.loads(path.read_text(encoding='utf8'))
        context=path.with_name('tower-race-context.npz')
        with context.open('rb') as stream:
            digest=hashlib.file_digest(stream,'sha256').hexdigest()
        if manifest.get('context_sha256')!=digest:
            raise ValueError('Tower-race defensive context differs from the evaluated bundle')
        return cls(**manifest['parameters']),context

    def priorities(self,obs,units,original):
        own={t.tower_kind:t for t in obs.towers if t.owner==0 and t.active}
        for u in units:
            key='princess_left' if u.x<9000 else 'princess_right'
            t=own.get(key) or own.get('king')
            if t and math.isfinite(original[u.id]):
                health=t.hitpoints/max(1,t.max_hitpoints)
                distance=math.dist(t.position,(u.x,u.y))
                exposure=max(0.,1-distance/18000)
                original[u.id]-=self.lane_weight*(1-health)*exposure

    @staticmethod
    def enemy_target(obs):
        enemies=[t for t in obs.towers if t.owner==1 and t.active and t.hitpoints>0]
        if not enemies:
            return None
        # A King that is already exposed can be cheaper to take than the other Princess.
        princess=[t for t in enemies if t.tower_kind!='king']
        candidates=princess if len(princess)==2 else enemies
        return min(candidates,key=lambda t:t.hitpoints)

    def covered(self,obs,allies,pressure):
        """Can existing defenders and a standing Princess handle both lanes?"""
        for left in (True,False):
            attackers=[u for u in pressure if (u.x<9000)==left]
            if not attackers:
                continue
            princess=next((z for z in obs.towers if z.owner==0 and z.active and
                           z.tower_kind==('princess_left' if left else 'princess_right')),None)
            if princess is None or any(u.structure or u.hp is None for u in attackers):
                return False
            front=min(u.y for u in attackers)
            distance=front-princess.position[1]
            # Only ranged anti-air can take air attackers. Hog and Ice Golem cannot intercept.
            defenders=[a for a in allies if a.name in {'cannon','musketeer','skeletons','ice-spirit'}
                       and (a.x<9000)==left and can_hit(a) and a.hp and abs(a.y-front)<6500]
            tower_budget=min(300,max(0,distance-2500)*.035)*min(1,princess.hitpoints/900)
            hp=sum(u.hp for u in attackers)
            air=sum(u.hp for u in attackers if u.air is not False)
            if hp*self.cover_ratio>tower_budget+sum(a.hp for a in defenders):
                return False
            if air and air*self.cover_ratio>tower_budget+sum(a.hp for a in defenders if a.name=='musketeer'):
                return False
        return True

    def finish(self,obs,ready,target=None):
        """Return whether a finisher was selected and its legal move, if available."""
        from match_strategy import tile_move
        t=target or self.enemy_target(obs)
        if t is None:
            return False,None
        x,y=t.position
        if t.tower_kind!='king' and 'the-log' in ready and t.hitpoints<=14:
            card,point,reason='the-log',(x,15500),'finish_tower_log'
        elif 'fireball' in ready and (t.hitpoints<=62 or t.hitpoints/max(1,t.max_hitpoints)<=min(.08,self.chip_fraction)):
            card,point,reason='fireball',(x,y),'finish_tower_fireball'
        else:
            return False,None
        move=tile_move(card,ready,obs,point,reason)
        return True,(move if move and math.dist((move.x,move.y),point)<=1750 else None)

    def attack(self,obs,units,allies,pressure,ready,elixir):
        from live_decision import Move
        from match_strategy import tile_move
        t=self.enemy_target(obs)
        if t is None:
            return None
        tx,ty=t.position
        king=t.tower_kind=='king'
        hp=t.hitpoints/max(1,t.max_hitpoints)
        lane=3500 if tx<9000 else 14500
        broken=next((z for z in obs.towers if z.owner==1 and not z.active and z.tower_kind!='king'),None)
        if king and broken is not None:
            lane=3500 if broken.position[0]<9000 else 14500
        def play(card,point,reason):
            move=tile_move(card,ready,obs,point,reason)
            if move is None or math.dist((move.x,move.y),point)>1750:
                return None
            return move
        # Even a lowest-level Fireball or Log dealt 62 or 14 HP in the calibrated build.
        # For higher HP the learned spell-cycle window may spend a spell to set up the finish.
        selected,finish=self.finish(obs,ready,t)
        if selected:
            return finish
        if self.cover_ratio and not king:
            # Use a single cast on both an enemy defender and the target tower.
            if 'fireball' in ready and elixir>=max(4,self.attack_elixir-2):
                nearby=[u for u in units if can_hit(u) and (u.hp or 0)>=220 and math.dist((u.x,u.y),(tx,ty))<3900]
                for u in sorted(nearby,key=lambda u:u.hp,reverse=True):
                    move=play('fireball',((tx+u.x)/2,(ty+u.y)/2),'fireball_defender_and_tower')
                    if move and max(math.dist((move.x,move.y),point) for point in ((tx,ty),(u.x,u.y)))<=2300:
                        return move
            if pressure and self.covered(obs,allies,pressure):
                pressure=[]
            if pressure:
                lead=pressure[0]
                if lead.air and (lead.hp or 0)>=450 and 'musketeer' in ready and not any(
                        a.name=='musketeer' and abs(a.x-lead.x)<6500 and abs(a.y-lead.y)<7000 for a in allies):
                    x=5500 if lead.x<9000 else 12500
                    return play('musketeer',(x,max(3500,min(11500,lead.y-4800))),'intercept_air_in_weak_lane')
        if pressure:
            lead=pressure[0]
            covered=any((a.x<9000)==(lead.x<9000) and math.dist((a.x,a.y),(lead.x,lead.y))<5500
                        for a in allies if can_hit(a))
            if not covered or lead.y<self.cover_depth or elixir<min(10,self.attack_elixir+2):
                return None
        own=[z for z in obs.towers if z.owner==0 and z.active and z.tower_kind!='king']
        weak=min(own,key=lambda z:z.hitpoints,default=None)
        weak_lane=weak.position[0] if weak else lane
        if 'fireball' in ready and hp<=self.chip_fraction and (obs.tick>=2400 or elixir>=7):
            return play('fireball',(tx,ty),'cycle_spell_on_low_tower')
        if 'hog-rider' in ready and elixir>=self.attack_elixir:
            point=(6500 if lane<9000 else 11500,21500) if king and broken else (lane,15500)
            move=play('hog-rider',point,'pressure_weak_tower')
            return move or play('hog-rider',(lane,15500),'pressure_weak_tower')
        if 'musketeer' in ready and elixir>=self.support_elixir and not any(a.name=='musketeer' for a in allies):
            return play('musketeer',(weak_lane,3500),'support_weak_lane')
        if elixir>=self.cycle_elixir:
            for card in ('ice-spirit','skeletons','ice-golem'):
                if card in ready:
                    point=(lane,15500) if card!='skeletons' else (weak_lane,3500)
                    return play(card,point,'rotate_for_attack')
            if 'the-log' in ready and not king and elixir>=max(5,self.cycle_elixir) and not pressure:
                return play('the-log',(tx,15500),'rotate_log_on_tower')
        return None if pressure else Move(reason='reserve_for_tower_race')
