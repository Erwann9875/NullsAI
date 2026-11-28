"""Fine-tune the deployed defense head across the replay vocabulary and mixed pushes."""
import argparse
import json
import os
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np
import torch
from torch.nn import functional as F

from fit_response_context import CARDS, Head, build
from support import limit_cpu


PARAMETERS = {
    'embedding':'embedding.weight', 'trunk':'trunk.weight', 'bias':'trunk.bias',
    'choice':'choice.weight', 'choice_bias':'choice.bias', 'tile_card':'tile_card.weight',
    'tile_hidden':'tile_hidden.weight', 'tile_bias':'tile_hidden.bias', 'tile':'tile.weight',
    'out_bias':'tile.bias',
}


def from_checkpoint(path, names):
    model = Head(len(names))
    with np.load(path, allow_pickle=False) as data:
        if tuple(data['cards']) != CARDS or not np.array_equal(data['names'], names):
            raise ValueError('The starting head uses a different replay vocabulary')
        model.load_state_dict({key:torch.from_numpy(data[field]) for field,key in PARAMETERS.items()})
    return model


def save_head(net, names, path):
    weights = net.state_dict()
    np.savez_compressed(path, cards=CARDS, names=names,canonical_families=True,
                        **{field:weights[key].numpy() for field,key in PARAMETERS.items()})


@torch.inference_mode()
def measure(net, data, indices, names):
    cats, nums, targets = data
    samples = []
    for ix in indices.split(2048):
        c, f = cats[ix].long(), nums[ix].float()
        card,y,x = targets[ix,:3].long().T
        logits,(ys,xs,zones) = net(c,f,card)
        mask = f[:,-len(CARDS):]>0
        valid = mask.gather(1,card[:,None]).squeeze(1)
        pick = logits.masked_fill(~mask,-1e5).argmax(1)
        tiles = ys[:,:,None]+xs[:,None,:]+zones.reshape(-1,8,6).repeat_interleave(4,1).repeat_interleave(3,2)
        pos = tiles.flatten(1).argmax(1)
        error = torch.hypot((pos//18-y).float(),(pos%18-x).float())
        # Slots 4 and 5 are the most recent and preceding opposing plays.
        mixed = (c[:,5]!=0)&(c[:,5]!=c[:,0])&(f[:,17]<=.2)&((f[:,15]-f[:,0]).abs()<=7000/9000)
        samples.append(torch.stack([c[:,0],valid,pick==card,error,mixed],1).numpy())
    ids,valid,correct,err,mixed = np.concatenate(samples).T
    def metrics(rows):
        legal=rows & valid.astype(bool)
        return dict(examples=int(rows.sum()),hand_consistent=int(legal.sum()),
                    card_accuracy=float(correct[legal].mean()) if legal.any() else None,
                    tile_error=float(err[rows].mean()) if rows.any() else None)
    families={str(names[int(i)]):metrics(ids==i) for i in np.unique(ids)}
    supported=[v['card_accuracy'] for v in families.values() if v['hand_consistent']>=10]
    return dict(overall=metrics(np.ones(len(ids),bool)),mixed=metrics(mixed.astype(bool)),
                macro_card_accuracy=float(np.mean(supported)) if supported else None,
                families_with_ten_labels=len(supported),by_family=families)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('cache','catalog','examples','previous','out','report'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--epochs',type=int,default=10)
    a=p.parse_args()
    if a.out.resolve()==a.previous.resolve():
        raise ValueError('Use a separate output checkpoint for paired evaluation')
    limit_cpu()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(194507)
    if not a.examples.exists():
        build(a.cache,json.loads(a.catalog.read_text(encoding='utf8')),a.examples,all_cards=True)
    manifest=json.loads((a.cache/'manifest.json').read_text(encoding='utf8'))
    with np.load(a.examples,allow_pickle=False) as corpus:
        if str(corpus['examples_kind'])!='all_cards_defense_v1' or str(corpus['revision'])!=manifest['dataset_revision']:
            raise ValueError('Replay cache schema or revision differs')
        data=tuple(torch.from_numpy(corpus[k]) for k in ('cats','features','labels'))
        names=corpus['names']
    cats,features,labels=data
    train,validation,test=(torch.where(labels[:,3]==i)[0] for i in range(3))
    old=from_checkpoint(a.previous,names)
    net=from_checkpoint(a.previous,names)
    counts=torch.bincount(cats[train,0].long(),minlength=len(names)).float()
    # Temper the frequency imbalance so rare opponents contribute without dominating.
    weights=(counts[counts>0].median()/counts.clamp_min(1)).pow(.33).clamp(.45,2.5)
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    best=-float('inf')
    history=[]
    for epoch in range(1,a.epochs+1):
        for ix in train[torch.randperm(len(train))].split(768):
            f=features[ix].float()
            c=cats[ix].long()
            card,y,x=labels[ix,:3].long().T
            logits,(ys,xs,zones)=net(c,f,card)
            allowed=f[:,-len(CARDS):]>0
            consistent=allowed.gather(1,card[:,None])
            masked=logits.masked_fill(~allowed & consistent,-1e4)
            loss=F.cross_entropy(masked,card,reduction='none')+.2*F.cross_entropy(logits,card,reduction='none')
            for pred,target,weight in ((ys,y,.55),(xs,x,.55),(zones,y//4*6+x//3,.45)):
                loss+=weight*F.cross_entropy(pred,target,reduction='none')
            w=weights[c[:,0]]
            opt.zero_grad(set_to_none=True)
            ((loss*w).sum()/w.sum()).backward()
            opt.step()
        m=measure(net,data,validation,names)
        criterion=m['overall']['card_accuracy']+m['macro_card_accuracy']-.1*m['overall']['tile_error']
        history.append(dict(epoch=epoch,selection_score=criterion,**m['overall']))
        if criterion>best:
            best,selected=criterion,epoch
            save_head(net,names,a.out)
        print(history[-1],flush=True)
        if epoch-selected>=3:
            break
    current=from_checkpoint(a.out,names)
    metrics={name:measure(head,data,test,names) for name,head in [('previous',old),('trained',current)]}
    covered={str(n):int(c) for n,c in zip(names,counts) if c}
    report=dict(revision=manifest['dataset_revision'],split_decisions=list(map(len,(train,validation,test))),
                training_examples_by_family=covered,missing_training_families=sorted(set(names[1:])-set(covered)),
                selected_epoch=selected,validation_history=history,held_out=metrics,threads=1)
    a.report.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print({k:{j:v for j,v in scores.items() if j!='by_family'} for k,scores in metrics.items()},flush=True)


if __name__=='__main__':
    main()
