"""Window-to-rate adaptations of published temporal architectures.
Every operation sees only the wearable prefix through the scoring endpoint.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from config import CARDIO_DIM, DEMO_DIM, AUX_DIM, IMU_SPEC_DIM, NUM_SITES
from models.physiomamba_moe import MultiTimescaleMamba2Block

HORIZON = 72
GROUPS = (10, 4, AUX_DIM, *((IMU_SPEC_DIM + 1,) * NUM_SITES))
CHANNELS = sum(GROUPS)


def streams(batch):
    cardiac = batch["cardio"]
    sites = torch.cat([batch["imu_spec"], batch["site_mask"].unsqueeze(-1)], -1)
    return [cardiac[..., :10], cardiac[..., 10:], batch["aux"], *sites.unbind(2)]


def transformer(width, heads=4, layers=2):
    return nn.Sequential(*(nn.TransformerEncoderLayer(width, heads, width * 2,
        dropout=.1, batch_first=True, norm_first=True, activation="gelu") for _ in range(layers)))


def pool(x, valid):
    w = valid.unsqueeze(-1)
    return torch.cat([x[:, -1], (x[:, -12:] * w[:, -12:]).sum(1) /
        w[:, -12:].sum(1).clamp_min(1), (x * w).sum(1) / w.sum(1).clamp_min(1)], dim=-1)


class ModernConv(nn.Module):
    """Large and small depthwise kernels with independent within-variable and across-variable FFNs."""
    def __init__(self, width=8):
        super().__init__()
        n = len(GROUPS)
        self.project = nn.ModuleList(nn.Linear(c, width) for c in GROUPS)
        self.patch = nn.Conv1d(n * width, n * width, 6, stride=3, groups=n * width)
        self.layers = nn.ModuleList()
        for _ in range(2):
            self.layers.append(nn.ModuleDict(dict(
                large=nn.Conv1d(n*width,n*width,17,padding=8,groups=n*width),
                small=nn.Conv1d(n*width,n*width,3,padding=1,groups=n*width),
                within=nn.Sequential(nn.Conv1d(n*width,n*width*2,1,groups=n),nn.GELU(),
                    nn.Conv1d(n*width*2,n*width,1,groups=n)),
                across=nn.Sequential(nn.Conv1d(n*width,n*width*2,1,groups=width),nn.GELU(),
                    nn.Conv1d(n*width*2,n*width,1,groups=width)),
                norm=nn.GroupNorm(n,n*width))))
        self.width = width
        self.output = n*width*2
    def forward(self, batch, x, valid):
        n = len(GROUPS)
        x = torch.cat([m(v) for m,v in zip(self.project, streams(batch))], -1)
        x = self.patch(F.pad((x*valid.unsqueeze(-1)).transpose(1,2),(3,0)))
        for m in self.layers:
            z = m["norm"](m["large"](x)+m["small"](x))
            z = m["within"](z)
            b, _, t = z.shape
            z = z.reshape(b,n,self.width,t).transpose(1,2).reshape(b,-1,t)
            z = m["across"](z).reshape(b,self.width,n,t).transpose(1,2).reshape(b,-1,t)
            x = x+z
        return torch.cat([x[..., -1],x.mean(-1)],-1)


class TimesPeriods(nn.Module):
    """Within-record FFT selection and inception-style 2-D temporal variation modeling."""
    def __init__(self, width=24):
        super().__init__()
        self.proj = nn.Linear(CHANNELS,width)
        self.branches = nn.ModuleList(nn.Conv2d(width,width,k,padding=k//2) for k in (1,3,5))
        self.norm = nn.LayerNorm(width)
        self.output = width*3
        self.register_buffer("period_bins",torch.tensor([2,3,4,5,6,8,9,12,18,24,36]))
    def forward(self,batch,x,valid):
        h=self.proj(x)*valid.unsqueeze(-1)
        t=h.size(1)
        spec=torch.fft.rfft(h.float(),dim=1).abs().mean(-1)
        periods=self.period_bins
        bins=torch.div(t,periods,rounding_mode="floor").clamp(1,spec.shape[1]-1)
        amp=spec[:,bins]
        score,top=amp.topk(3,dim=-1)
        alpha=torch.zeros_like(amp).scatter(1,top,score.softmax(1))
        out=torch.zeros_like(h)
        for i,p in enumerate((2,3,4,5,6,8,9,12,18,24,36)):
            active=alpha[:,i]>0
            if active.any():
                g=h[active]
                z=F.pad(g.transpose(1,2),(0,(-t)%p)).reshape(len(g),g.shape[-1],-1,p)
                y=sum(con(z) for con in self.branches)/len(self.branches)
                out[active]=out[active]+alpha[active,i,None,None]*F.gelu(y.flatten(2)[...,:t].transpose(1,2))
        return pool(self.norm(h+out),valid)


class Inverted(nn.Module):
    def __init__(self, method, width=48):
        super().__init__()
        self.method=method
        self.embed=nn.Linear(HORIZON,width)
        self.tokens=nn.Parameter(torch.randn(1,CHANNELS,width)*.02)
        self.query=nn.Parameter(torch.zeros(1,1,width))
        if method=="S-Mamba":
            self.forward_ssm=MultiTimescaleMamba2Block(width,bounded_timescales=False)
            self.backward_ssm=MultiTimescaleMamba2Block(width,bounded_timescales=False)
        else:
            self.encoder=transformer(width)
        self.attn=nn.MultiheadAttention(width,4,batch_first=True)
        self.output=width
    def forward(self,batch,x,valid):
        x=self.embed(x.transpose(1,2))+self.tokens
        if self.method=="S-Mamba":
            x=(self.forward_ssm(x)+self.backward_ssm(x.flip(1)).flip(1))*.5
        else:
            x=self.encoder(x)
        return self.attn(self.query.expand(len(x),-1,-1),x,x,need_weights=False)[0][:,0]


class EndoExo(nn.Module):
    """Endogenous HR patches and a global token attend to exogenous variate tokens."""
    def __init__(self,width=48):
        super().__init__()
        self.hr=nn.Linear(6*10,width)
        self.exo=nn.Linear(HORIZON,width)
        self.global_token=nn.Parameter(torch.zeros(1,1,width))
        self.position=nn.Parameter(torch.randn(1,13,width)*.02)
        self.attn=nn.ModuleList(nn.MultiheadAttention(width,4,batch_first=True) for _ in range(2))
        self.encoder=nn.ModuleList(transformer(width,layers=1) for _ in range(2))
        self.output=width*2
    def forward(self,batch,x,valid):
        b=len(x)
        p=self.hr(x[:,:,:10].reshape(b,12,60))
        h=torch.cat([self.global_token.expand(b,-1,-1),p],1)+self.position
        exo=self.exo(x[:,:,10:].transpose(1,2))
        for enc,attention in zip(self.encoder,self.attn):
            h=enc(h)
            g=h[:,:1]+attention(h[:,:1],exo,exo,need_weights=False)[0]
            h=torch.cat([g,h[:,1:]],1)
        return torch.cat([h[:,0],h[:,-1]],1)


class CrossDimension(nn.Module):
    """Segment embeddings, per-variate temporal attention, and router-mediated cross-variate attention."""
    def __init__(self,width=32):
        super().__init__()
        self.embed=nn.Linear(8,width)
        self.pos=nn.Parameter(torch.randn(1,CHANNELS,9,width)*.02)
        self.rt=nn.Parameter(torch.randn(1,4,width)*.02)
        self.time=transformer(width,layers=1)
        self.gather=nn.MultiheadAttention(width,4,batch_first=True)
        self.distribute=nn.MultiheadAttention(width,4,batch_first=True)
        self.norm=nn.LayerNorm(width)
        self.output=width*2
    def forward(self,batch,x,valid):
        b,t,c=x.shape
        h=self.embed(x.transpose(1,2).reshape(b,c,9,8))+self.pos
        h=self.time(h.flatten(0,1)).reshape(b,c,9,-1).transpose(1,2).flatten(0,1)
        z=self.gather(self.rt.expand(len(h),-1,-1),h,h,need_weights=False)[0]
        y=self.norm(h+self.distribute(h,z,z,need_weights=False)[0]).reshape(b,9,c,-1).mean(2)
        return torch.cat([y[:,-1],y.mean(1)],-1)


class ExtendedLSTM(nn.Module):
    """A parallel matrix-memory mLSTM followed by stabilized exponential-gate sLSTM."""
    def __init__(self,width=32):
        super().__init__()
        self.project=nn.Linear(CHANNELS,width)
        self.qkv=nn.Linear(width,width*3,bias=False)
        self.iof=nn.Linear(width,6)
        self.skip=nn.Linear(width,width)
        self.s_in=nn.Linear(width,4*width)
        self.s_rec=nn.Linear(width,4*width,bias=False)
        self.out_norm=nn.LayerNorm(width)
        self.output=width*3
    def forward(self,batch,x,valid):
        h=self.project(x)
        b,t,d=h.shape
        q,k,v=[a.reshape(b,t,2,d//2).transpose(1,2) for a in self.qkv(h).chunk(3,-1)]
        i,o,f=self.iof(h).reshape(b,t,2,3).transpose(1,2).unbind(-1)
        fs=F.logsigmoid(f).cumsum(-1)
        log_decay=fs.unsqueeze(-1)-fs.unsqueeze(-2)+i.unsqueeze(-2)
        future=torch.ones(t,t,device=x.device,dtype=torch.bool).triu(1)
        mask=future|~valid[:,None,None,:]
        log_decay=log_decay.masked_fill(mask,-1e4)
        maximum=log_decay.amax(-1,keepdim=True)
        weights=(log_decay-maximum).exp().masked_fill(mask,0)
        corr=(q@k.transpose(-1,-2))/math.sqrt(d//2)*weights
        z=(corr@v)/torch.maximum(corr.sum(-1,keepdim=True).abs(),(-maximum).clamp(-18,18).exp()).clamp_min(1e-5)
        h=self.out_norm(self.skip(h)+(z*o.sigmoid().unsqueeze(-1)).transpose(1,2).reshape(b,t,d))
        inp=self.s_in(h)
        last=h.new_zeros(b,d)
        c,n,m=(torch.zeros_like(last) for _ in range(3))
        out=[]
        for at in range(t):
            i,f,z,o=(inp[:,at]+self.s_rec(last)).chunk(4,-1)
            f=F.logsigmoid(f); next_m=torch.maximum(i,f+m)
            ig,fg=(i-next_m).exp(),(f+m-next_m).exp()
            c=(fg*c+ig*z.tanh()).where(valid[:,at,None],c)
            n=(fg*n+ig).where(valid[:,at,None],n)
            m=next_m.where(valid[:,at,None],m)
            last=(o.sigmoid()*c/n.clamp_min(1e-6)).where(valid[:,at,None],last)
            out.append(last)
        return pool(torch.stack(out,1),valid)


class HistoryConv(nn.Module):
    def __init__(self,width=40):
        super().__init__()
        self.net=nn.Sequential(nn.Conv1d(CHANNELS,width,5,padding=2),nn.GELU(),
            nn.Conv1d(width,width,7,padding=6,dilation=2),nn.GELU(),
            nn.Conv1d(width,width,9,padding=12,dilation=3),nn.GELU())
        self.output=width*3
    def forward(self,batch,x,valid):
        return pool(self.net(x.transpose(1,2)).transpose(1,2),valid)


class Regressor(nn.Module):
    def __init__(self,encoder,kind="point"):
        super().__init__()
        self.encoder=encoder
        self.kind=kind
        self.proj=nn.Sequential(nn.Linear(encoder.output+DEMO_DIM,64),nn.GELU(),nn.LayerNorm(64))
        self.loc=nn.Linear(64,1)
        self.vo2=nn.Linear(64,1)
        if kind!="point":
            self.field=nn.Sequential(nn.Linear(67,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU(),nn.Linear(64,1))
        b=.02+(.65-.02)*torch.linspace(0,1,32).square()
        self.register_buffer("abar",(1-b).cumprod(0))
    def context(self,b):
        x=torch.cat(streams(b),-1)
        v=b["valid_step"]
        return self.proj(torch.cat([self.encoder(b,x*v.unsqueeze(-1),v),b["demo"]],-1))
    def velocity(self,c,z,t):
        return self.field(torch.cat([c,z.unsqueeze(-1),t.unsqueeze(-1),torch.sin(t*math.pi).unsqueeze(-1)],dim=-1)).squeeze(-1)
    def loss(self,b,rng):
        c=self.context(b); loc=F.softplus(self.loc(c)[:,0]+2.)
        truth=b["rate"];r=truth>0
        gas=b["vo2"]>0
        aux=.35*F.smooth_l1_loss(F.softplus(self.vo2(c[gas])[:,0])*4.85,b["vo2"][gas]*4.85,beta=.35) if gas.any() else loc.sum()*0.
        if not r.any():return aux
        loc,truth,c=loc[r],truth[r],c[r]
        anchor=F.smooth_l1_loss(loc,truth,beta=.45)
        if self.kind=="point":return anchor+aux
        z=(truth-loc.detach())/3
        noise=torch.randn(z.shape,device=z.device,generator=rng)
        if self.kind=="diffusion":
            j=torch.randint(len(self.abar),z.shape,device=z.device,generator=rng)
            a=self.abar[j]
            out=self.velocity(c,a.sqrt()*z+(1-a).sqrt()*noise,j/(len(self.abar)-1))
            return (out-noise).square().mean()+.35*anchor+aux
        t=torch.rand(z.shape,device=z.device,generator=rng)
        out=self.velocity(c,t*z+(1-t)*noise,t)
        return (out-(z-noise)).square().mean()+.35*anchor+aux
    @torch.no_grad()
    def distribution(self,b,n=32):
        c=self.context(b);loc=F.softplus(self.loc(c)[:,0]+2.)
        if self.kind=="point":return {"rate":loc}
        # A fixed Normal quantile grid makes scores invariant to prediction batch composition.
        q=torch.arange(1, n+1,device=c.device,dtype=c.dtype)/(n+1)
        z=torch.special.ndtri(q)[None].expand(len(c),-1)
        ctx=c[:,None,:].expand(-1,n,-1)
        if self.kind=="flow":
            for i in range(12):
                t=torch.full_like(z,(i+.5)/12)
                z=z+self.velocity(ctx,z,t)/12
        else:
            schedule=(31,28,25,22,19,16,13,10,7,4,1,0)
            for at,j in enumerate(schedule):
                noise=self.velocity(ctx,z,torch.full_like(z,j/31))
                est=(z-(1-self.abar[j]).sqrt()*noise)/self.abar[j].sqrt()
                if at+1<len(schedule):
                    a=self.abar[schedule[at+1]]
                    z=a.sqrt()*est+(1-a).sqrt()*noise
                else:z=est
        y=(loc.unsqueeze(-1)+z*3).clamp_min(.02)
        return {"rate":y.mean(1),"samples":y}
    def forward(self,b):
        return self.distribution(b) if self.kind!="point" else {"rate":F.softplus(self.loc(self.context(b))[:,0]+2.)}


def make_modern(name):
    builders={"ModernTCN":ModernConv,"TimesNet":TimesPeriods,"iTransformer":lambda:Inverted("iTransformer"),
        "TimeXer":EndoExo,"Crossformer":CrossDimension,"S-Mamba":lambda:Inverted("S-Mamba"),
        "xLSTM":ExtendedLSTM,"CSDI-Reg":HistoryConv,"RectifiedFlow-Reg":HistoryConv}
    kind={"CSDI-Reg":"diffusion","RectifiedFlow-Reg":"flow"}.get(name,"point")
    return Regressor(builders[name](),kind)


MODERN=("ModernTCN","TimesNet","iTransformer","TimeXer","Crossformer","S-Mamba","xLSTM","CSDI-Reg","RectifiedFlow-Reg")
