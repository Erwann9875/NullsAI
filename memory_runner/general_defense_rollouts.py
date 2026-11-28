"""Sample action returns from legal defenses on the same public board during full matches."""
import math
import numpy as np

from defense_responses import CARDS, can_hit, fireball_target, threat_priority
from defensive_placement import aim_for
from match_strategy import tile_move


class DefenseCollector:
    def __init__(self, stream, horizon=160, interval=60):
        self.stream=stream
        self.horizon=horizon
        self.interval=interval
        self.next_tick=0

    def observe(self, player, obs, units, hand, move):
        if obs.tick<self.next_tick or player.pending:
            return
        focus=min(units,key=lambda u:threat_priority(u,obs.towers),default=None)
        if focus is None or not math.isfinite(threat_priority(focus,obs.towers)):
            return
        ready={c:i for i,c in enumerate(hand) if obs.action_mask.hand_slots[i] and c!='hog-rider'}
        if len(ready)<2:
            return
        group=[u for u in units if can_hit(u) and math.dist((u.x,u.y),(focus.x,focus.y))<=2700]
        actions=[0]
        cards=[-1]
        s=player.arena.schema
        for card,slot in ready.items():
            if move.card==card and not move.wait:
                point=(move.x,move.y)
            elif card=='fireball':
                point,_=fireball_target(obs.action_mask.placement_masks[str(slot)]['row_major'],focus,units,obs.towers)
            else:
                point=aim_for(card,focus,group,obs.towers)
            if point is None:
                continue
            candidate=tile_move(card,ready,obs,point,'simulate_defense')
            if candidate is not None:
                actions.append(s.play(slot,candidate.x//1000,candidate.y//1000))
                cards.append(CARDS.index(card))
        if len(actions)<3:
            return
        self.next_tick=obs.tick+self.interval
        views,infos=player.arena.lookahead(np.full(len(actions),player.i),np.full(len(actions),player.seat),
                                          np.array(actions),self.horizon)
        if any(np.any(infos[:,s.info[k]]) for k in ('fault','illegal_0','illegal_1')):
            raise RuntimeError('Invalid defensive training branch')
        h=lambda k:np.maximum(0,views[:,s.header[k][0]].astype(float))
        left,right=h('own_left_hp'),h('own_right_hp')
        value=left+right+.5*np.minimum(left,right)+h('own_king_hp')
        value+=1100*((left>0).astype(float)+(right>0))+2300*(h('own_king_hp')>0)
        value+=95*(h('elixir')-h('elixir_reserved'))/10000
        for i,view in enumerate(views):
            units_after=s.entities(view)
            alive=units_after[(units_after[:,s.entity['kind']]==s.kinds['character'])&
                              ((units_after[:,s.entity['flags']]&s.flags['alive'])!=0)]
            for e in alive:
                side=int(e[s.entity['side']])
                if side not in (0,1):
                    continue
                hp=int(e[s.entity['hp']])
                frac=1. if hp<0 else min(1.,hp/max(1,int(e[s.entity['max_hp']])))
                value[i]+=(1 if side==0 else -1)*65*(.4+.6*frac)
        cats,nums=player.p.context.encode(focus,player.p.inputs.events,hand,obs.tick)
        returns=np.full(len(CARDS),np.nan,dtype=np.float32)
        returns[cards[1:]]=(value[1:]-value[0])/500
        np.save(self.stream,np.concatenate([cats,nums,returns]).astype(np.float32),allow_pickle=False)
