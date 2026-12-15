"""Exact nonlinear HR recursion. One warp per sequence; analytic reverse pass for training.
The reference PyTorch implementation remains in CoherenceKalmanHRGate for CPU and conformance tests.
"""
import torch
from models.cuda_kernel_runtime import forward_scan

class _Scan(torch.autograd.Function):
    @staticmethod
    def forward(ctx,obs,valid_hr,step,init,base,win,wout,bias):
        clean,alpha=forward_scan(obs,valid_hr,step,init,base,win,wout,bias)
        ctx.save_for_backward(obs,valid_hr,step,init,base,win,wout,bias,clean,alpha)
        return clean,alpha
    @staticmethod
    def backward(ctx,dclean,dalpha):
        obs,hr,step,init,base,win,wout,bias,clean,alpha=ctx.saved_tensors
        prev=torch.cat((init[:,None],clean[:,:-1]),dim=1)
        delta=obs-prev;inn=delta.abs().clamp(max=4.)
        act=base+inn[:,:,None]*win
        sig=act.sigmoid(); hidden=act*sig; deriv=sig+act*sig*(1-sig)
        raw=(hidden@wout+bias).sigmoid(); link=hr*raw*(1-raw)
        dinn_dobs=delta.sign()*(delta.abs()<=4.)
        d_a_prev=-link*(deriv*(win*wout)).sum(-1)*dinn_dobs
        p=prev*.985-.009
        jac=torch.where(step, .985*(1-alpha)+(obs-p)*d_a_prev, torch.ones_like(obs))
        # Reverse affine scan. b at t is d(loss from time t onwards)/d(state[t-1]).
        a=jac.flip([1]);b=(jac*dclean+dalpha*d_a_prev).flip([1])
        j=1
        while j<a.shape[1]:
            b=torch.cat((b[:,:j],b[:,j:]+a[:,j:]*b[:,:-j]),dim=1)
            a=torch.cat((a[:,:j],a[:,j:]*a[:,:-j]),dim=1)
            j*=2
        b=b.flip([1]);total=dclean+torch.cat((b[:,1:],torch.zeros_like(b[:,:1])),dim=1)
        g_a=dalpha+total*step*(obs-p);g_logit=g_a*link
        dact=g_logit[:,:,None]*wout*deriv
        dobs=total*step*alpha+(dact*win).sum(-1)*dinn_dobs
        return (dobs,g_a*raw,None,b[:,0],dact,(dact*inn[:,:,None]).sum((0,1)),
                (g_logit[:,:,None]*hidden).sum((0,1)),g_logit.sum().reshape_as(bias))

def scan(obs,valid,step,init,base,win,wout,bias):
    return _Scan.apply(obs,valid,step,init,base,win,wout,bias)
