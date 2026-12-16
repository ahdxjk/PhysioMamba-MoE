"""
Flagship Architecture: PhysioMamba-MoE
Unified Any-Topology Multimodal Routing Network with:
  1. SO(3)-Invariant 1D Residual-SE Waveform + rFFT Spectral Site Encoder
  2. Masked Cross-Site Set-Attention Router (seamless 0..4 arbitrary wearable body sites)
  3. Coherence-Aware Kalman Quality-Gated HR Input Filter (prevents +50 bpm spike state poisoning)
  4. Horizon-Bounded Multi-Timescale Causal Mamba-2 Backbone (fast [5-30s], mid [30-150s], slow [150-480s] kinetics)
  5. Anthropometric FiLM + Heteroscedastic 4-Expert Modality Router + Exact Weir Dual-Gas Physics Layer
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from config import (
    NUM_SITES,
    CARDIO_DIM,
    IMU_SPEC_DIM,
    AUX_DIM,
    DEMO_DIM,
    WEIR_O2_KCAL_PER_L,
    WEIR_CO2_KCAL_PER_L,
)


class SE1D(nn.Module):
    """Squeeze-and-Excitation channel recalibration for 10Hz SO(3) micro-waveforms."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(channels // reduction, 4)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.SiLU(),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N, C, L]
        w = self.fc(x.mean(dim=-1)).unsqueeze(-1)
        return x * w


class SiteSpectralWaveEncoder(nn.Module):
    """
    Encodes ONLY active (b, h, site) tokens on GPU for maximum throughput!
    Combines 10Hz micro-waveform [N_act, 50, 4] + 25Hz exact rFFT/kinematic vector [N_act, 24] + site_emb[s].
    """

    def __init__(self, d_token: int = 48, use_wave_stem: bool = True):
        super().__init__()
        self.d_token = d_token
        self.use_wave_stem = use_wave_stem

        if use_wave_stem:
            self.wave_conv = nn.Sequential(
                nn.Conv1d(4, 24, kernel_size=5, stride=2, padding=2),
                nn.GroupNorm(4, 24),
                nn.SiLU(),
                SE1D(24),
                nn.Conv1d(24, 32, kernel_size=5, stride=2, padding=2),
                nn.GroupNorm(4, 32),
                nn.SiLU(),
            )
            self.wave_proj = nn.Linear(64, d_token)

        self.spec_mlp = nn.Sequential(
            nn.LayerNorm(IMU_SPEC_DIM),
            nn.Linear(IMU_SPEC_DIM, d_token),
            nn.SiLU(),
            nn.Linear(d_token, d_token),
        )
        self.site_emb = nn.Embedding(NUM_SITES, d_token)
        self.out_norm = nn.LayerNorm(d_token)

    def forward(
        self,
        imu_spec: torch.Tensor,   # [B, H, 4, 24]
        imu_wave: torch.Tensor,   # [B, H, 4, 50, 4]
        site_mask: torch.Tensor,  # [B, H, 4] bool
    ) -> torch.Tensor:
        B, H, S, _ = imu_spec.shape
        tokens = imu_spec.new_zeros((B, H, S, self.d_token))
        if not site_mask.any():
            return tokens

        sp_act = imu_spec[site_mask]  # [N_act, 24]
        s_ids = torch.arange(S, device=imu_spec.device).view(1, 1, S).expand(B, H, S)[site_mask]
        emb = self.spec_mlp(sp_act) + self.site_emb(s_ids)

        if self.use_wave_stem:
            wv_act = imu_wave[site_mask].transpose(1, 2).contiguous()  # [N_act, 4, 50]
            h_wv = self.wave_conv(wv_act)                              # [N_act, 32, 13]
            wv_pool = torch.cat([h_wv.mean(dim=-1), h_wv.amax(dim=-1)], dim=-1)
            emb = emb + self.wave_proj(wv_pool)

        tokens[site_mask] = self.out_norm(emb)
        return tokens


class AnyTopologyCrossSiteRouter(nn.Module):
    """
    Aggregates arbitrary active subsets of {Chest, Thigh, Wrist, Ankle} into a unified
    whole-body kinematic token [B, H, d_model] via Masked Set-Attention + Query Pooling!
    """

    def __init__(self, d_token: int = 48, use_attn: bool = True):
        super().__init__()
        self.d_token = d_token
        self.use_attn = use_attn
        if use_attn:
            self.q_global = nn.Parameter(torch.randn(1, 1, d_token) * 0.02)
            self.self_attn = nn.MultiheadAttention(d_token, num_heads=4, dropout=0.05, batch_first=True)
            self.cross_attn = nn.MultiheadAttention(d_token, num_heads=4, dropout=0.0, batch_first=True)
            self.ffn = nn.Sequential(
                nn.LayerNorm(d_token),
                nn.Linear(d_token, d_token * 2),
                nn.SiLU(),
                nn.Linear(d_token * 2, d_token),
            )
        self.norm = nn.LayerNorm(d_token)
        self.intensity_head = nn.Sequential(nn.Linear(d_token, 16), nn.SiLU(), nn.Linear(16, 1), nn.Softplus())

    def forward(self, site_tokens: torch.Tensor, site_mask: torch.Tensor):
        # site_tokens: [B, H, 4, D], site_mask: [B, H, 4] bool
        B, H, S, D = site_tokens.shape
        any_active = site_mask.any(dim=-1)  # [B, H]
        out_tok = site_tokens.new_zeros((B, H, D))
        intensity = site_tokens.new_zeros((B, H, 1))

        if not any_active.any():
            return out_tok, intensity

        tok_act = site_tokens[any_active]   # [M, 4, D]
        msk_act = site_mask[any_active]     # [M, 4] bool (guaranteed >= 1 True per row!)

        if self.use_attn:
            key_pad = ~msk_act  # True = ignore
            h_sa, _ = self.self_attn(tok_act, tok_act, tok_act, key_padding_mask=key_pad, need_weights=False)
            tok_act = tok_act + h_sa
            q = self.q_global.expand(tok_act.shape[0], 1, D)
            agg, _ = self.cross_attn(q, tok_act, tok_act, key_padding_mask=key_pad, need_weights=False)
            agg = agg.squeeze(1)
            agg = self.norm(agg + self.ffn(agg))
        else:
            mf = msk_act.float().unsqueeze(-1)
            agg = self.norm((tok_act * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0))

        out_tok[any_active] = agg
        intensity[any_active] = self.intensity_head(agg)
        return out_tok, intensity


class CoherenceKalmanHRGate(nn.Module):
    """
    Causal recursive Kalman-like input quality filter for Heart Rate!
    Suppresses sudden +50 bpm contact artifacts (e.g., GOTOV low-SQI chest belt) using both
    intrinsic HR jump/variance cues AND short-term HR-vs-motion physiological coherence.
    """

    def __init__(self, d_out: int = 48, enabled: bool = True):
        super().__init__()
        self.enabled = enabled
        self.accelerated_cuda_scan = True
        # Input cues: cardio[:, :, 1:10] (9 dims) + |hr - prev_clean| + motion_intensity + has_imu = 12 dims
        self.gain_net = nn.Sequential(
            nn.Linear(12, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )
        # Initialize bias slightly positive so clean HR passes with alpha ~ 0.85 initially
        nn.init.constant_(self.gain_net[-1].bias, 1.5)

        self.proj = nn.Sequential(
            nn.Linear(CARDIO_DIM + 2, d_out),
            nn.LayerNorm(d_out),
            nn.SiLU(),
        )

    def forward(
        self,
        cardio: torch.Tensor,            # [B, H, 14]
        motion_intensity: torch.Tensor,  # [B, H, 1]
        has_imu: torch.Tensor,           # [B, H, 1] float
        valid_step: torch.Tensor,        # [B, H] bool
        return_clean: bool = False,
    ):
        B, H, _ = cardio.shape
        if not self.enabled:
            zeros1 = cardio.new_zeros((B, H, 1))
            ones1 = cardio.new_ones((B, H, 1))
            tok = self.proj(torch.cat([cardio, cardio[:, :, 0:1], ones1], dim=-1))
            out = (tok * valid_step.unsqueeze(-1).float(), ones1)
            return (*out, cardio[:,:,0]) if return_clean else out

        raw_hr = cardio[:, :, 0]  # normalized (bpm - 110) / 35
        hr_valid = cardio[:, :, 1]
        jump_flag = cardio[:, :, 7]

        clean_list = []
        alpha_list = []
        # Initialize prior at neutral resting/light HR (-0.6 -> ~89 bpm) or first valid clean reading
        init_ok = valid_step[:, 0] & (hr_valid[:, 0] > 0.5) & (jump_flag[:, 0] < 0.5)
        state = torch.where(init_ok, raw_hr[:, 0], torch.full_like(raw_hr[:, 0], -0.6))

        use_cuda_scan = self.accelerated_cuda_scan and cardio.is_cuda and cardio.dtype==torch.float32
        if use_cuda_scan:
            from models.kalman_scan_cuda import scan
            cues = torch.cat([cardio[:,:,1:10],torch.zeros_like(motion_intensity),motion_intensity,has_imu],dim=-1)
            base = self.gain_net[0](cues)
            clean, gain = scan(raw_hr, hr_valid, valid_step, state, base,
                               self.gain_net[0].weight[:,9],self.gain_net[-1].weight[0],self.gain_net[-1].bias)
            clean_hr,alphas = clean.unsqueeze(-1),gain.unsqueeze(-1)
        for t in range(0 if use_cuda_scan else H):
            obs = raw_hr[:, t]
            innov = (obs - state).abs().clamp(max=4.0).unsqueeze(-1)
            cues = torch.cat([
                cardio[:, t, 1:10],       # 9 dims: valid, staleness, dhr5, dhr30, std30, flat, jump, vsqi, has_vsqi
                innov,                    # 1 dim: innovation |obs - clean_prev|
                motion_intensity[:, t],   # 1 dim: concurrent kinematic energy
                has_imu[:, t],            # 1 dim: whether IMU is observable
            ], dim=-1)
            raw_alpha = torch.sigmoid(self.gain_net(cues)).squeeze(-1)
            # Hard safety dampener when observation is missing (hr_valid == 0)
            alpha = raw_alpha * hr_valid[:, t]
            # Gentle relaxation toward -0.6 (~89 bpm) when prolonged dropout occurs
            prior = state * 0.985 + (-0.6) * 0.015
            state = torch.where(
                valid_step[:, t],
                alpha * obs + (1.0 - alpha) * prior,
                state,
            )
            clean_list.append(state)
            alpha_list.append(alpha)

        if not use_cuda_scan:
            clean_hr = torch.stack(clean_list, dim=1).unsqueeze(-1)
            alphas = torch.stack(alpha_list, dim=1).unsqueeze(-1)

        # Recompute clean 5s derivative on filtered HR
        clean_dhr = torch.zeros_like(clean_hr)
        clean_dhr[:, 1:] = (clean_hr[:, 1:] - clean_hr[:, :-1]) * 3.5
        c_mod = cardio.clone()
        c_mod[:, :, 0:1] = clean_hr
        c_mod[:, :, 3:4] = clean_dhr

        tok = self.proj(torch.cat([c_mod, raw_hr.unsqueeze(-1) - clean_hr, alphas], dim=-1))
        out = (tok * valid_step.unsqueeze(-1).float(), alphas)
        return (*out, clean_hr[:,:,0]) if return_clean else out


class MultiTimescaleMamba2Block(nn.Module):
    """
    Physiologically Bounded Multi-Timescale Causal Mamba-2 Block!
    Constrains the 6 SSM heads into 3 physiological kinetic bands:
      - Heads 0..1 (Fast):  tau in [5s, 30s]   -> rapid gait/load transitions
      - Heads 2..3 (Mid):   tau in [30s, 150s] -> primary VO2 / cardiac kinetics (~45-60s)
      - Heads 4..5 (Slow):  tau in [150s, 480s]-> EPOC recovery & slow physiological drift (capped <= 8 min)
    """

    def __init__(self, width: int = 48, d_state: int = 8, head_dim: int = 16, expand: int = 2, kernel_size: int = 4, bounded_timescales: bool = True):
        super().__init__()
        self.inner = width * expand  # 96
        self.heads = self.inner // head_dim  # 6 heads!
        assert self.heads == 6, "Expected 6 heads for 3x2 multi-timescale bands"
        self.head_dim = head_dim
        self.d_state = d_state
        self.kernel_size = kernel_size
        self.bounded = bounded_timescales
        self.conv_width = self.inner + 2 * d_state

        self.norm_in = nn.LayerNorm(width)
        self.in_proj = nn.Linear(width, self.inner + self.conv_width + self.heads, bias=False)
        self.conv = nn.Conv1d(self.conv_width, self.conv_width, kernel_size, groups=self.conv_width)

        self.rate_logit = nn.Parameter(torch.zeros(self.heads))
        self.dt_scale = nn.Parameter(torch.zeros(self.heads))
        self.D = nn.Parameter(torch.ones(self.heads) * 0.5)
        self.norm_out = nn.LayerNorm(self.inner)
        self.out_proj = nn.Linear(self.inner, width, bias=False)

        # Register per-head decay bounds (per 5s tick: rate = 5.0 / tau_seconds)
        # Fast: 5/30..5/5 = [0.167, 1.00]; Mid: 5/150..5/30 = [0.033, 0.167]; Slow: 5/480..5/150 = [0.0104, 0.033]
        self.register_buffer("rate_min", torch.tensor([0.167, 0.167, 0.033, 0.033, 0.0104, 0.0104]))
        self.register_buffer("rate_max", torch.tensor([1.000, 1.000, 0.167, 0.167, 0.0333, 0.0333]))

    def _effective_rates(self, dt_raw: torch.Tensor):
        if self.bounded:
            base_rate = self.rate_min + (self.rate_max - self.rate_min) * torch.sigmoid(self.rate_logit)
            step_rate = self.rate_min + (self.rate_max-self.rate_min) * torch.sigmoid(dt_raw + self.dt_scale + self.rate_logit)
            mod = step_rate / base_rate
            return step_rate, mod
        else:
            dt = F.softplus(dt_raw + self.dt_scale).clamp(max=4.0)
            rate = dt * F.softplus(self.rate_logit + 1.0)
            return rate, dt

    def forward(self, u_in: torch.Tensor) -> torch.Tensor:
        u = self.norm_in(u_in)
        z, xbc, dt_raw = self.in_proj(u).split((self.inner, self.conv_width, self.heads), dim=-1)
        step_rate, in_gain = self._effective_rates(dt_raw)

        causal = self.conv(F.pad(xbc.transpose(1, 2), (self.kernel_size - 1, 0))).transpose(1, 2)
        x, b, c = F.silu(causal).split((self.inner, self.d_state, self.d_state), dim=-1)
        B, L = u.shape[:2]
        x = x.reshape(B, L, self.heads, self.head_dim).transpose(1, 2)  # [B, heads, L, head_dim]

        cum = torch.cumsum(-step_rate, dim=1).transpose(1, 2)  # [B, heads, L]
        future = torch.ones((L, L), device=u.device, dtype=torch.bool).triu(1)
        log_decay = (cum.unsqueeze(-1) - cum.unsqueeze(-2)).masked_fill(future, -1e9).clamp(min=-40.0, max=0.0)
        decay = torch.where(future[None, None], torch.zeros_like(log_decay), log_decay.exp())

        cb = torch.bmm(c, b.transpose(1, 2))  # [B, L, L]
        prop = (decay * cb.unsqueeze(1)) @ (x * in_gain.transpose(1, 2).unsqueeze(-1))
        y = prop + x * self.D.view(1, self.heads, 1, 1)
        y = y.transpose(1, 2).reshape(B, L, self.inner)
        return u_in + self.out_proj(self.norm_out(y * F.silu(z)))


class FiLMModulator(nn.Module):
    """Multiplicative + Additive Anthropometric Conditioning."""

    def __init__(self, d_feat: int, d_cond: int = DEMO_DIM + 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_cond, 32),
            nn.SiLU(),
            nn.Linear(32, d_feat * 2),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.net(cond).chunk(2, dim=-1)
        return h * (1.0 + 0.6 * torch.tanh(gamma)) + beta


class GasExpertHead(nn.Module):
    """Predicts (VO2_raw, RER_logit, log_sigma2) for one physiological expert."""

    def __init__(self, in_dim: int, hidden: int = 48):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 3),
        )

    def forward(self, x: torch.Tensor, bmr_kcal_min: torch.Tensor):
        out = self.mlp(x)
        # Anchor VO2 around resting BMR / 4.85 (~0.24 L/min) so initialization is physically centered!
        rest_vo2 = (bmr_kcal_min / 4.85).clamp(min=0.12, max=0.60)
        vo2 = F.softplus(out[:, 0] + 0.8) * 0.8 + rest_vo2 * 0.5
        rer = 0.68 + 0.62 * torch.sigmoid(out[:, 1] - 0.2)  # strictly in [0.68, 1.30], centered ~0.88
        log_var = out[:, 2].clamp(min=-4.5, max=3.5)
        return vo2, rer, log_var


class PhysioMambaMoE(nn.Module):
    """
    Complete Flagship Unified Any-Topology Routing Network.
    Supports clean ablation switches via `ablation_cfg`.
    """

    def __init__(self, d_model: int = 48, ablation_cfg: dict = None):
        super().__init__()
        cfg = ablation_cfg or {}
        self.d_model = d_model
        self.use_kalman = cfg.get("use_kalman_hr_gate", True)
        self.use_wave = cfg.get("use_wave_stem", True)
        self.use_cross_site = cfg.get("use_cross_site_attn", True)
        self.use_multiscale = cfg.get("use_multiscale_ssm", True)
        self.use_moe = cfg.get("use_film_moe", True)
        self.use_weir = cfg.get("use_weir_physics_head", True)

        self.site_enc = SiteSpectralWaveEncoder(d_model, use_wave_stem=self.use_wave)
        self.site_router = AnyTopologyCrossSiteRouter(d_model, use_attn=self.use_cross_site)
        self.hr_gate = CoherenceKalmanHRGate(d_model, enabled=self.use_kalman)
        self.aux_proj = nn.Sequential(nn.Linear(AUX_DIM, 16), nn.SiLU())

        # Dual-stream Multi-Timescale Causal Mamba-2 + Cross-Stream Gated Coupling
        self.hr_ssm1 = MultiTimescaleMamba2Block(d_model, bounded_timescales=self.use_multiscale)
        self.mot_ssm1 = MultiTimescaleMamba2Block(d_model, bounded_timescales=self.use_multiscale)
        self.cross_gate = nn.Sequential(nn.Linear(d_model * 2 + 2, d_model * 2), nn.Sigmoid())
        self.cross_proj = nn.Linear(d_model * 2, d_model * 2)
        self.hr_ssm2 = MultiTimescaleMamba2Block(d_model, bounded_timescales=self.use_multiscale)
        self.mot_ssm2 = MultiTimescaleMamba2Block(d_model, bounded_timescales=self.use_multiscale)

        pool_dim = d_model * 3  # [end, mean_60s, mean_prior]
        cond_dim = DEMO_DIM + 1  # 7 demo + 1 online quiet HR anchor

        if self.use_moe:
            self.film_hr = FiLMModulator(pool_dim, cond_dim)
            self.film_mot = FiLMModulator(pool_dim, cond_dim)
            self.film_syn = FiLMModulator(pool_dim * 2 + 16, cond_dim)
            self.film_decoupled = FiLMModulator(pool_dim * 2 + 8, cond_dim)

            # Four availability-aware Weir experts:
            # E0: Cardiac unimodal, E1: Motion unimodal, E2: Joint + auxiliary, E3: Decoupled joint
            self.exp_cardio = GasExpertHead(pool_dim + cond_dim)
            self.exp_biomech = GasExpertHead(pool_dim + cond_dim)
            self.exp_synergy = GasExpertHead(pool_dim * 2 + 16 + cond_dim)
            self.exp_decoupled = GasExpertHead(pool_dim * 2 + 8 + cond_dim)

            # Context router cues: [hr_cov, hr_alpha_mean, imu_cov, has_gyro, n_sites, hr_to_mot_ratio, intensity_mean] = 7 dims
            self.router_net = nn.Sequential(
                nn.Linear(7 + cond_dim, 32),
                nn.SiLU(),
                nn.Linear(32, 4),
            )
        else:
            self.simple_head = nn.Sequential(
                nn.LayerNorm(pool_dim * 2 + 16 + cond_dim),
                nn.Linear(pool_dim * 2 + 16 + cond_dim, 64),
                nn.SiLU(),
                nn.Linear(64, 2 if self.use_weir else 1),
            )

        # Optional Physio-SSL Pretraining Projection Heads (discarded or frozen downstream)
        self.ssl_dhr_head = nn.Sequential(nn.Linear(d_model * 2, 48), nn.SiLU(), nn.Linear(48, 3))
        self.ssl_proj_imu = nn.Linear(d_model, 32)
        self.ssl_proj_hr = nn.Linear(d_model, 32)

    def _pool_stream(self, x: torch.Tensor, valid_step: torch.Tensor) -> torch.Tensor:
        vs = valid_step.float().unsqueeze(-1)
        x = x * vs
        end_s = x[:, -1, :]
        m12 = x[:, -12:, :].mean(dim=1)
        vs_early = vs[:, :-12]
        m_early = (x[:, :-12, :] * vs_early).sum(dim=1) / vs_early.sum(dim=1).clamp(min=1.0)
        return torch.cat([end_s, m12, m_early], dim=-1)

    def encode_streams(self, batch: dict, return_clean=False):
        vs = batch["valid_step"]             # [B, H] bool
        s_mask = batch["site_mask"]          # [B, H, 4] bool
        has_imu_tick = s_mask.any(dim=-1, keepdim=True).float()  # [B, H, 1]

        if "_frozen_kinematics" in batch:
            if self.training or torch.is_grad_enabled(): raise RuntimeError("Cached training activations are forbidden")
            mot_tok,mot_int=batch["_frozen_kinematics"]
        else:
            s_toks = self.site_enc(batch["imu_spec"], batch["imu_wave"], s_mask)
            mot_tok, mot_int = self.site_router(s_toks, s_mask)
        hr_tok, hr_alpha, filtered = self.hr_gate(batch["cardio"], mot_int, has_imu_tick, vs, return_clean=True)

        h_hr = self.hr_ssm1(hr_tok)
        h_mot = self.mot_ssm1(mot_tok)

        # Mask-safe cross-stream interaction (only blends where BOTH streams have observations!)
        has_hr_tick = ((batch["cardio"][:, :, 1:2] > 0.5) | (batch["cardio"][:, :, 13:14] > 0.5)).float()
        both_ok = has_hr_tick * has_imu_tick
        joint_in = torch.cat([h_hr, h_mot, has_hr_tick, has_imu_tick], dim=-1)
        gates = self.cross_gate(joint_in) * both_ok
        delta_hr, delta_mot = self.cross_proj(torch.cat([h_hr, h_mot], dim=-1)).chunk(2, dim=-1)
        g_hr, g_mot = gates.chunk(2, dim=-1)

        h_hr = self.hr_ssm2(h_hr + 0.35 * g_hr * delta_hr)
        h_mot = self.mot_ssm2(h_mot + 0.35 * g_mot * delta_mot)
        out = (h_hr, h_mot, hr_alpha, mot_int)
        return (*out, filtered) if return_clean else out

    def forward(self, batch: dict, online_hr_anchor: torch.Tensor = None) -> dict:
        return self.readout(batch, *self.encode_streams(batch, return_clean=True), online_hr_anchor=online_hr_anchor)

    def readout(self, batch, h_hr, h_mot, hr_alpha, mot_int, filtered, online_hr_anchor=None):
        vs = batch["valid_step"]
        z_hr = self._pool_stream(h_hr, vs)    # [B, 3D]
        z_mot = self._pool_stream(h_mot, vs)  # [B, 3D]

        aux_12 = self.aux_proj(batch["aux"][:, -12:, :]).mean(dim=1)  # [B, 16]
        demo = batch["demo"]                                          # [B, 7]
        bmr = demo[:, 6]

        # Estimate label-free quiet HR anchor from session history if not externally supplied
        if online_hr_anchor is None:
            # Lowest 20th percentile valid clean HR in available causal window
            clean_bpm_norm = batch["cardio"][:, :, 0]
            valid_c = vs & (batch["cardio"][:, :, 1] > 0.5) & (batch["cardio"][:, :, 7] < 0.5)
            masked_hr = torch.where(valid_c, clean_bpm_norm, torch.full_like(clean_bpm_norm, 9.0))
            k = ((valid_c.sum(dim=1, keepdim=True)-1).clamp(min=0)*0.2).long()
            q_min = masked_hr.sort(dim=1).values.gather(1,k)
            online_hr_anchor = torch.where(valid_c.any(dim=1, keepdim=True), q_min.clamp(-1.8, 0.8), torch.zeros_like(q_min))

        cond = torch.cat([demo, online_hr_anchor], dim=-1)  # [B, 8]
        latent_joint = torch.cat([z_hr, z_mot], dim=-1)     # [B, 6D] for LUPI self-distillation!

        # Modality availability over target 60s window (-12:)
        hr_cov = torch.maximum(batch["cardio"][:, -12:, 1].mean(dim=1), batch["cardio"][:, -12:, 13].mean(dim=1))
        imu_cov = batch["site_mask"][:, -12:, :].any(dim=-1).float().mean(dim=1)
        has_hr = hr_cov >= 0.25
        has_imu = imu_cov >= 0.25
        # Fallback safety if both < 0.25
        neither = (~has_hr) & (~has_imu)
        has_hr = has_hr | neither

        if not self.use_moe:
            inp = torch.cat([z_hr * has_hr.unsqueeze(-1).float(), z_mot * has_imu.unsqueeze(-1).float(), aux_12, cond], dim=-1)
            raw = self.simple_head(inp)
            if self.use_weir:
                vo2 = F.softplus(raw[:, 0] + 0.8) * 0.8 + (bmr / 4.85) * 0.5
                rer = 0.68 + 0.62 * torch.sigmoid(raw[:, 1] - 0.2)
                vco2 = vo2 * rer
                rate = vo2 * WEIR_O2_KCAL_PER_L + vco2 * WEIR_CO2_KCAL_PER_L
            else:
                rate = F.softplus(raw[:, 0] + 2.5) + 0.4
                return {"rate": rate, "latent": latent_joint, "hr_alpha": hr_alpha[:, -12:,0].mean(dim=1)}
            return {"rate": rate, "vo2": vo2, "vco2": vco2, "rer": rer, "latent": latent_joint, "hr_alpha": hr_alpha.mean(dim=1)}

        # Modulate each expert's representation via Anthropometric FiLM
        f_hr = torch.cat([self.film_hr(z_hr, cond), cond], dim=-1)
        f_mot = torch.cat([self.film_mot(z_mot, cond), cond], dim=-1)
        f_syn = torch.cat([self.film_syn(torch.cat([z_hr, z_mot, aux_12], dim=-1), cond), cond], dim=-1)

        # Decoupled-exertion cues (E3): angular cadence rhythmicity + HR-to-motion decoupling ratio
        sp_12 = batch["imu_spec"][:, -12:, :, :]
        sm_12 = batch["site_mask"][:, -12:, :].float().unsqueeze(-1)
        sp_pool = (sp_12 * sm_12).sum(dim=(1, 2)) / sm_12.sum(dim=(1, 2)).clamp(min=1.0)  # [B, 24]
        hr_lvl = batch["cardio"][:, -12:, 0].mean(dim=1, keepdim=True)
        mot_lvl = mot_int[:, -12:, 0].mean(dim=1, keepdim=True)
        hr_mot_ratio = (hr_lvl + 1.2) / (mot_lvl + 0.25)
        decoupled_cues = torch.cat([sp_pool[:, [0, 7, 10, 15, 19, 21, 23]], hr_mot_ratio], dim=-1)  # [B, 8]
        f_decoupled = torch.cat([self.film_decoupled(torch.cat([z_hr, z_mot, decoupled_cues], dim=-1), cond), cond], dim=-1)

        vo2_0, rer_0, lv_0 = self.exp_cardio(f_hr, bmr)
        vo2_1, rer_1, lv_1 = self.exp_biomech(f_mot, bmr)
        vo2_2, rer_2, lv_2 = self.exp_synergy(f_syn, bmr)
        vo2_3, rer_3, lv_3 = self.exp_decoupled(f_decoupled, bmr)

        vo2_all = torch.stack([vo2_0, vo2_1, vo2_2, vo2_3], dim=-1)  # [B, 4]
        rer_all = torch.stack([rer_0, rer_1, rer_2, rer_3], dim=-1)  # [B, 4]
        lv_all = torch.stack([lv_0, lv_1, lv_2, lv_3], dim=-1)       # [B, 4]

        # Expert eligibility mask:
        # E0 requires HR; E1 requires IMU; E2 & E3 require BOTH HR and IMU!
        both_avail = has_hr & has_imu
        exp_mask = torch.stack([has_hr, has_imu, both_avail, both_avail], dim=-1)  # [B, 4] bool

        n_sites_active = (batch["site_mask"][:, -12:, :].float().mean(dim=1) >= 0.25).float().sum(dim=1, keepdim=True) / 4.0
        has_gyro = sp_pool[:, 23:24]
        router_in = torch.cat([
            hr_cov.unsqueeze(-1),
            hr_alpha[:, -12:, 0].mean(dim=1, keepdim=True),
            imu_cov.unsqueeze(-1),
            has_gyro,
            n_sites_active,
            hr_mot_ratio.clamp(-3.0, 6.0),
            mot_lvl.clamp(0.0, 5.0),
            cond,
        ], dim=-1)
        r_logits = self.router_net(router_in) - 0.5 * lv_all  # Uncertainty-penalized routing
        r_logits = r_logits.masked_fill(~exp_mask, -1e9)
        weights = F.softmax(r_logits, dim=-1)  # [B, 4]

        vo2 = (weights * vo2_all).sum(dim=-1)
        vco2 = (weights * vo2_all * rer_all).sum(dim=-1)
        rer = vco2 / vo2.clamp(min=1e-6)
        rate = vo2 * WEIR_O2_KCAL_PER_L + vco2 * WEIR_CO2_KCAL_PER_L
        expert_rates = vo2_all * (WEIR_O2_KCAL_PER_L + WEIR_CO2_KCAL_PER_L * rer_all)
        pred_var = (weights * (lv_all.exp() + (expert_rates-rate[:,None]).square())).sum(dim=-1)

        return {
            "rate": rate,
            "vo2": vo2,
            "vco2": vco2,
            "rer": rer,
            "pred_std": pred_var.clamp(min=1e-4).sqrt(),
            "expert_weights": weights,
            "expert_rates": expert_rates,
            "expert_logvar": lv_all,
            "filtered_hr": filtered[:, -12:].mean(dim=1),
            "latent": latent_joint,
            "hr_alpha": hr_alpha[:, -12:, 0].mean(dim=1),
        }

    def forward_ssl(self, imu_spec_24: torch.Tensor, imu_wave_24: torch.Tensor, hr_hist_24: torch.Tensor):
        """
        Cross-Modal Physiological SSL on free-living chest data (24 ticks = 120s):
          1. Predicts future 20s & 60s ΔHR and future HR level from past Chest IMU + past HR
          2. Contrastive InfoNCE alignment between Chest IMU kinematics and HR dynamics!
        """
        B, H = imu_spec_24.shape[:2]
        s_spec = imu_spec_24.new_zeros((B, H, NUM_SITES, IMU_SPEC_DIM))
        s_wave = imu_wave_24.new_zeros((B, H, NUM_SITES, 50, 4))
        s_mask = torch.zeros((B, H, NUM_SITES), dtype=torch.bool, device=imu_spec_24.device)
        s_spec[:, :, 0, :] = imu_spec_24
        s_wave[:, :, 0, :, :] = imu_wave_24
        s_mask[:, :, 0] = True

        cardio_full = imu_spec_24.new_zeros((B, H, CARDIO_DIM))
        cardio_full[:, :, :8] = hr_hist_24
        cardio_full[:, :, 8] = 0.5
        vs = torch.ones((B, H), dtype=torch.bool, device=imu_spec_24.device)

        s_toks = self.site_enc(s_spec, s_wave, s_mask)
        mot_tok, mot_int = self.site_router(s_toks, s_mask)
        hr_tok, _ = self.hr_gate(cardio_full, mot_int, torch.ones((B, H, 1), device=imu_spec_24.device), vs)

        h_mot = self.mot_ssm2(self.mot_ssm1(mot_tok))
        h_hr = self.hr_ssm2(self.hr_ssm1(hr_tok))

        p_mot = h_mot.mean(dim=1)
        p_hr = h_hr.mean(dim=1)
        pred_dhr = self.ssl_dhr_head(torch.cat([h_mot[:, -1, :], h_hr[:, -1, :]], dim=-1))
        z_i = F.normalize(self.ssl_proj_imu(p_mot), dim=-1)
        z_h = F.normalize(self.ssl_proj_hr(p_hr), dim=-1)
        return pred_dhr, z_i, z_h

    def ssl_multisite(self, batch: dict, rng: torch.Generator):
        """
        Multisite cross-modal physiological SSL on causal 120-s source segments (24 ticks):
        applies random site dropout (p=0.35, preserving nonempty observations) and random
        site-slot permutation (p=0.35) before dual-stream Mamba-2 encoding.
        """
        sm = batch["site_mask"]
        keep = (torch.rand((len(sm), 1, sm.size(-1)), device=sm.device, generator=rng) > 0.35) & sm
        keep = torch.where(keep.any(dim=(1, 2))[:, None, None], keep, sm)
        imu_spec = batch["imu_spec"]
        imu_wave = batch["imu_wave"]
        index = torch.randperm(sm.shape[2], device=sm.device, generator=rng)
        if torch.rand((), device=sm.device, generator=rng) < 0.35:
            keep = keep[:, :, index]
            imu_spec = imu_spec[:, :, index]
            imu_wave = imu_wave[:, :, index]

        s_toks = self.site_enc(imu_spec, imu_wave, keep)
        mot_tok, mot_int = self.site_router(s_toks, keep)
        hr_tok, _ = self.hr_gate(
            batch["cardio"], mot_int, keep.any(dim=-1, keepdim=True).float(), batch["valid_step"]
        )
        h_mot = self.mot_ssm2(self.mot_ssm1(mot_tok))
        h_hr = self.hr_ssm2(self.hr_ssm1(hr_tok))

        pred_dhr = self.ssl_dhr_head(torch.cat([h_mot[:, -1, :], h_hr[:, -1, :]], dim=-1))
        z_i = F.normalize(self.ssl_proj_imu(h_mot.mean(dim=1)), dim=-1)
        z_h = F.normalize(self.ssl_proj_hr(h_hr.mean(dim=1)), dim=-1)
        return pred_dhr, z_i, z_h
