"""1B용: 저장한 초기 posterior에서 학습 없이 억제율 가정별 후보 점수를 계산한다."""
import argparse
import json
from pathlib import Path

from bayesdag_extension import *


def restore_predictor(initial_directory):
    """예측용 텐서만 복원한다. optimizer/MCMC의 중간 재개 기능은 아니다."""
    path=Path(initial_directory).resolve()
    info=json.loads((path/'fit.json').read_text())
    torch.manual_seed(info['seed'])
    variables=Variables([Variable(g,True,'continuous',lower=-10.,upper=10.) for g in GENES])
    model=ConditionalInterventionBayesDAG('restored_predictor',variables,str(path),
                                        torch.device('cpu'),num_chains=info['chains'],sinkhorn_n_iter=100,
                                        lambda_sparse=1.,sparse_init=True)
    snapshot=torch.load(path/'predictive_snapshot.pt',map_location='cpu')
    return model,snapshot


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--initial',required=True)
    p.add_argument('--alpha',type=float,default=1.)
    p.add_argument('--output')
    a=p.parse_args()
    model,snapshot=restore_predictor(a.initial)
    table=rank_candidates(model,snapshot,['A','C','D'],a.alpha)
    print(table.to_string(index=False))
    if a.output:
        path=Path(a.output)
        with path.open('x') as stream:table.to_csv(stream,index=False)


if __name__=='__main__':main()
