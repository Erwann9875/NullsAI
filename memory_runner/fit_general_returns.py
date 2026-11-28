"""Use paired simulator action returns to fine-tune a replay-trained defensive choice head."""
import argparse
import json
from pathlib import Path

from train_general_defense import from_checkpoint, measure, save_head
from support import limit_cpu
import numpy as np
import torch
from torch.nn import functional as F


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('examples','previous','out','report'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--returns',type=Path,nargs='+',required=True)
    args=parser.parse_args()
    if args.out.resolve()==args.previous.resolve():
        raise ValueError('Use a separate output checkpoint')
    limit_cpu()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(553109)
    with np.load(args.examples,allow_pickle=False) as data:
        if str(data['examples_kind'])!='all_cards_defense_v1':
            raise ValueError('Expected the general defensive replay examples')
        replay=tuple(torch.from_numpy(data[k]) for k in ('cats','features','labels'))
        names=data['names']
    boards=[]
    if len({p.resolve() for p in args.returns})!=len(args.returns):
        raise ValueError('Duplicate counterfactual data file')
    for path in args.returns:
        with path.open('rb') as stream:
            while stream.peek(1):
                board=np.load(stream,allow_pickle=False)
                if board.shape!=(45,) or not np.isfinite(board[:37]).all() or np.isfinite(board[37:]).sum()<2:
                    raise ValueError('Invalid counterfactual defense example')
                boards.append(board)
    src=torch.from_numpy(np.stack(boards))
    ids,features,advantages=src[:,:7].long(),src[:,7:37],src[:,37:]
    mask=advantages.isfinite()
    if (ids<0).any() or (ids>=len(names)).any():
        raise ValueError('Unexpected replay vocabulary in counterfactuals')
    prior=from_checkpoint(args.previous,names)
    net=from_checkpoint(args.previous,names)
    # Freeze the trained card embeddings and placement layers. Update only eight card utilities.
    for param in net.parameters():
        param.requires_grad_(False)
    net.choice.requires_grad_(True)
    opt=torch.optim.AdamW(net.choice.parameters(),lr=.00065)
    cats,floats,labels=replay
    train=torch.where(labels[:,3]==0)[0]
    with torch.no_grad():
        fixed=prior(ids,features,torch.zeros(len(src),dtype=torch.long))[0]
    # The soft target retains the replay preference when action returns are similar.
    target=(fixed+advantages.nan_to_num(0).clamp(-3,3)*2).masked_fill(~mask,-1e5).softmax(1)
    for _ in range(10):
        for ix in torch.randperm(len(src)).split(96):
            logits=net(ids[ix],features[ix],torch.zeros(len(ix),dtype=torch.long))[0].masked_fill(~mask[ix],-1e5)
            teach=-(target[ix]*F.log_softmax(logits,1)).sum(1).mean()
            ri=train[torch.randint(len(train),(2*len(ix),))]
            c,f,y=cats[ri].long(),floats[ri].float(),labels[ri,0].long()
            ref=prior(c,f,y)[0].detach().softmax(1)
            kl=F.kl_div(net(c,f,y)[0].log_softmax(1),ref,reduction='batchmean')
            opt.zero_grad(set_to_none=True)
            (teach+.75*kl).backward()
            opt.step()
    save_head(net,names,args.out)
    heldout=measure(net,replay,torch.where(labels[:,3]==2)[0],names)
    groups,counts=np.unique(ids[:,0].numpy(),return_counts=True)
    report=dict(training_boards=len(src),legal_defenses=int(mask.sum()),
                boards_by_known_focus_family={str(names[g]):int(n) for g,n in zip(groups,counts) if g},
                unknown_focus_boards=int((ids[:,0]==0).sum()),held_out_replays=heldout)
    args.report.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print('Trained on',len(src),'boards and',int(mask.sum()),'legal alternative returns.',flush=True)


if __name__=='__main__':
    main()
