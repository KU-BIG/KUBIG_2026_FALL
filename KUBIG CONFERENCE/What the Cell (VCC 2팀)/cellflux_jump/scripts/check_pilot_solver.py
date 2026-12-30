"""Check installed ODE solver and schedule on an analytic field, without a neural network."""
import importlib.metadata,json,sys
from pathlib import Path
import torch
from flow_matching.utils import ModelWrapper
from flow_matching.solver import ODESolver
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'upstream/CellFlux'))
from training.edm_time_discretization import get_time_discretization
class ConstantField(ModelWrapper):
    def __init__(self):super().__init__(None);self.calls=0
    def forward(self,x,t,**extras):self.calls+=1;return torch.ones_like(x)
def main():
    grid=get_time_discretization(nfes=50)
    assert len(grid)==51 and torch.all(grid[1:]>grid[:-1]) and grid[-1]==1
    field=ConstantField();result=ODESolver(field).sample(x_init=torch.zeros(1),step_size=None,method='heun2',time_grid=grid)
    assert torch.allclose(result,torch.tensor([float(grid[-1]-grid[0])]),atol=1e-6)
    report=dict(passed=True,python=sys.version.split()[0],versions={x:importlib.metadata.version(x) for x in ['torch','numpy','flow-matching','torchdiffeq']},solver='heun2',schedule_points_argument=50,time_grid_entries=len(grid),time_start=float(grid[0]),time_end=float(grid[-1]),analytic_velocity_calls=field.calls,analytic_solution_check=True,cuda_available=torch.cuda.is_available(),neural_network_forward_run=False,generation_run=False)
    (ROOT/'pilot_runtime/solver_check.json').write_text(json.dumps(report,indent=2)+'\n')
    print('SOLVER PASS',json.dumps(report))
if __name__=='__main__':main()
