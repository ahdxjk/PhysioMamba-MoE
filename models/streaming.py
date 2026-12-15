"""Incremental evaluation with identical finite rolling context to independent batch windows.
One active recurrence per possible starting tick avoids re-encoding the past waveform.
"""
import torch
from torch.nn import functional as F

class RollingPhysio:
    def __init__(self,model,horizon=72):
        self.model=model.eval(); self.H=horizon; self.t=-1; self.state={};self.records={}
    def _ssm(self,block,u,slot):
        n=len(u);z,xb,dt=block.in_proj(block.norm_in(u)).split((block.inner,block.conv_width,block.heads),dim=-1)
        if block not in self.state:
            self.state[block]=(u.new_zeros(n,block.conv_width,block.kernel_size-1),u.new_zeros(n,block.heads,block.head_dim,block.d_state))
        buf,st=self.state[block];buf[slot]=0;st[slot]=0
        block_input=torch.cat([buf,xb.unsqueeze(-1)],dim=-1);buf.copy_(block_input[:,:,1:])
        raw=(block_input*block.conv.weight[:,0,:]).sum(dim=-1)
        if block.conv.bias is not None:raw+=block.conv.bias
        x,b,c=F.silu(raw).split((block.inner,block.d_state,block.d_state),dim=-1)
        x=x.reshape(n,block.heads,block.head_dim);decay,gain=block._effective_rates(dt)
        st.mul_((-decay).exp().unsqueeze(-1).unsqueeze(-1))
        st.add_((x*gain.unsqueeze(-1)).unsqueeze(-1)*b[:,None,None,:])
        y=(st*c[:,None,None,:]).sum(-1)+x*block.D[None,:,None]
        return u+block.out_proj(block.norm_out(y.flatten(1)*F.silu(z)))
    @torch.no_grad()
    def update(self,tick):
        """Pass one [1,1,...] wearable tick, [1,7] demo, with bool valid_step.
        Returns None until the 72nd tick. To score cold starts prepend invalid zero ticks.
        """
        H=self.H;self.t+=1;slot=self.t%H;m=self.model
        vs=tick['valid_step']; sm=tick['site_mask'];im=sm.any(dim=-1,keepdim=True).float()
        tok=m.site_enc(tick['imu_spec'],tick['imu_wave'],sm);motion,intens=m.site_router(tok,sm)
        c=tick['cardio'][0,0].expand(H,-1);r=c[:,0];g=m.hr_gate
        if 'prior' not in self.state:self.state['prior']=c.new_full((H,),-.6)
        prior=self.state['prior'];prior[slot]=torch.where(vs[0,0] & (c[slot,1]>.5)&(c[slot,7]<.5),r[slot],-.6)
        if g.enabled:
            cues=torch.cat([c[:,1:10],(r-prior).abs().clamp(max=4)[:,None],intens.reshape(1,1).expand(H,1),im.reshape(1,1).expand(H,1)],dim=1)
            alpha=g.gain_net(cues).sigmoid()[:,0]*c[:,1]
            state=torch.where(vs[0,0],alpha*r+(1-alpha)*(.985*prior-.6*.015),prior)
            cc=c.clone();cc[:,0]=state;cc[:,3]=(state-prior)*3.5;cc[slot,3]=0
            tok=g.proj(torch.cat([cc,(r-state)[:,None],alpha[:,None]],dim=1));self.state['prior']=state
        else:
            alpha=torch.ones_like(r);state=r;tok=g.proj(torch.cat([c,r[:,None],alpha[:,None]],dim=1))
        h=self._ssm(m.hr_ssm1,tok*vs[0,0],slot);o=self._ssm(m.mot_ssm1,motion.reshape(1,-1).expand(H,-1),slot)
        obs=((c[:,1:2]>.5)|(c[:,13:14]>.5)).float();im2=im.reshape(1,1).expand(H,1)
        gates=m.cross_gate(torch.cat([h,o,obs,im2],dim=1))*obs*im2
        delta=m.cross_proj(torch.cat([h,o],dim=1))*gates
        a,b=delta.chunk(2,dim=1);h=self._ssm(m.hr_ssm2,h+.35*a,slot);o=self._ssm(m.mot_ssm2,o+.35*b,slot)
        for key,v in [('hr',h),('mot',o),('alpha',alpha[:,None]),('clean',state[:,None])]:
            if key not in self.records:self.records[key]=v.new_zeros(H,H,v.shape[-1])
            self.records[key][:,slot]=v
        for key,v in {**{k:tick[k][0,0] for k in ('valid_step','site_mask','cardio','imu_spec','aux')},'intensity':intens[0,0]}.items():
            if key not in self.records:self.records[key]=v.new_zeros((H,)+v.shape)
            self.records[key][slot]=v
        if self.t+1<H:return None
        oldest=(slot+1)%H; order=(torch.arange(H,device=c.device)+oldest)%H
        batch={k:self.records[k][order][None] for k in ('valid_step','site_mask','cardio','imu_spec','aux')}
        batch['demo']=tick['demo']
        seq=[self.records[k][oldest,order][None] for k in ('hr','mot','alpha')]
        return m.readout(batch,*seq,self.records['intensity'][order][None],self.records['clean'][oldest,order,0][None])

