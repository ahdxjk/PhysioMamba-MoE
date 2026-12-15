"""Test the actual bounded-horizon recurrence and rolling eviction, without cohort files."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from models.physiomamba_moe import PhysioMambaMoE
from models.streaming import RollingPhysio
def test_stream():
    torch.manual_seed(13);torch.set_num_threads(1);h=72;t=h+16
    m=PhysioMambaMoE().eval()
    sm=torch.rand(1,t,4)>.6
    d=dict(imu_spec=torch.rand(1,t,4,24)*sm[:,:,:,None],imu_wave=torch.rand(1,t,4,50,4)*sm[:,:,:,None,None],
        valid_step=torch.ones(1,t,dtype=torch.bool),aux=torch.rand(1,t,6),site_mask=sm,cardio=torch.rand(1,t,14),demo=torch.rand(1,7))
    d['valid_step'][:,:25]=False; d['cardio'][:,:,1]=(d['cardio'][:,:,1]>.2).float();d['cardio'][:,:,13]=0;d['cardio'][:,:,7]=0
    for k in ['cardio','aux','site_mask','imu_spec','imu_wave']:d[k][:,:25]=0
    model=RollingPhysio(m,h);errs=[]
    with torch.inference_mode():
        for i in range(t):
            sl=lambda a,b:{k:(v if k=='demo' else v[:,a:b]) for k,v in d.items()}
            pred=model.update(sl(i,i+1))
            if pred is None:continue
            y=m(sl(i+1-h,i+1))
            errs.append(max(float((pred[k]-y[k]).abs().max()) for k in ['rate','vo2','expert_weights','latent','filtered_hr']))
    assert max(errs)<3e-5,max(errs)
    print('rolling 72-tick cold start and eviction, maximum output/latent difference',max(errs))
if __name__=='__main__':test_stream()

