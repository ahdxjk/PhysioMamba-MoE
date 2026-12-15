"""Validate both active and missing observations, all gradients and wall-clock speed."""
import sys,time,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from models.physiomamba_moe import CoherenceKalmanHRGate

def main():
    torch.manual_seed(113)
    dev="cuda";B,H=96,72
    ref=CoherenceKalmanHRGate().to(dev);fast=copy.deepcopy(ref)
    ref.accelerated_cuda_scan=False
    inp=torch.randn(B,H,14,device=dev)
    inp[:,:,0]*=2.5; inp[:,:,1]=(torch.rand(B,H,device=dev)>.25).float()
    m=torch.randn(B,H,1,device=dev)
    imu=(torch.rand(B,H,1,device=dev)>.3).float()
    valid=torch.rand(B,H,device=dev)>.2;valid[0]=False
    ws=[torch.randn(B,H,48,device=dev),torch.randn(B,H,1,device=dev),torch.randn(B,H,device=dev)]
    refval=None;ms=[]
    for mdl in (ref,fast):
        x=inp.clone().requires_grad_();y=m.clone().requires_grad_()
        def run():
            x.grad=None;y.grad=None;mdl.zero_grad(set_to_none=True)
            out=mdl(x,y,imu,valid,return_clean=True)
            sum((v*w).mean() for v,w in zip(out,ws)).backward()
            return out
        out=run();cur=list(out)+[x.grad,y.grad]+[p.grad for p in mdl.parameters()]
        if refval is None:refval=[t.detach().clone() for t in cur]
        else:
            diffs=[]
            for u,v in zip(cur,refval):
                diffs.append(float((u-v).abs().max()))
                torch.testing.assert_close(u,v,rtol=3.e-5,atol=1.5e-5)
            print("max differences",diffs)
        torch.cuda.synchronize();t=time.perf_counter()
        for _ in range(12):run()
        torch.cuda.synchronize();ms.append((time.perf_counter()-t)/12*1000)
    print("reference and accelerated forward+backward ms",ms,"speedup",ms[0]/ms[1])
if __name__=="__main__":main()
