"""Global configuration, physical constants, and canonical sensor topology definitions."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("PHYSIOMAMBA_DATA_ROOT", PROJECT_ROOT / "data"))
CACHE_DIR = Path(os.environ.get("PHYSIOMAMBA_CACHE_DIR", DATA_ROOT / "data_cache"))
SPLIT_DIR = Path(os.environ.get("PHYSIOMAMBA_SPLIT_DIR", PROJECT_ROOT / "splits"))
CKPT_DIR = Path(os.environ.get("PHYSIOMAMBA_CKPT_DIR", PROJECT_ROOT / "checkpoints"))
RESULT_DIR = Path(os.environ.get("PHYSIOMAMBA_RESULT_DIR", PROJECT_ROOT / "results"))

# Optional raw dataset subdirectories (populated from original repositories)
DATA_HEAT = DATA_ROOT / "heat_calorimetry"
DATA_SPORT = DATA_ROOT / "sport_calorimetry"
DATA_LOW = DATA_ROOT / "low_metabolic"
DATA_AUX_HEAT = DATA_ROOT / "aux_heat"
DATA_INDEX = DATA_ROOT / "metadata"

# Physical & Calorimetry Constants (Non-protein Weir 1949)
WEIR_O2_KCAL_PER_L = 3.941
WEIR_CO2_KCAL_PER_L = 1.106
KCAL_MIN_TO_WATTS = 4184.0 / 60.0  # 69.73333333333333 W per kcal/min
WATTS_TO_KCAL_MIN = 60.0 / 4184.0
GRAVITY_MS2 = 9.80665
DEG_TO_RAD = 3.141592653589793 / 180.0

# Canonical Temporal Grid
TICK_SECONDS = 5
WINDOW_SECONDS = 60
WINDOW_TICKS = WINDOW_SECONDS // TICK_SECONDS  # 12 ticks = 60 s
MIN_GAS_COVERAGE_S = 48.0
MAX_BREATH_GAP_S = 10.0  # 15.0 s allowed for designated metabolic-cart exports

# Canonical Wearable Body Sites (Any-Topology Routing)
SITE_NAMES = ("chest", "thigh", "wrist", "ankle")
SITE_CHEST = 0
SITE_THIGH = 1
SITE_WRIST = 2
SITE_ANKLE = 3
NUM_SITES = 4

# Feature Dimensions per 5-second Causal Tick
CARDIO_DIM = 14        # HR, mask, staleness, dHR_5s, dHR_30s, std_30s, flat, jump, vendor_sqi, vendor_mask, 4x PPG spectral
IMU_SPEC_DIM = 24      # 15x SO(3) ACC temporal+rFFT + 7x SO(3) Gyro temporal+rFFT + has_acc + has_gyro
IMU_WAVE_LEN = 50      # 10 Hz over 5 s = 50 samples
IMU_WAVE_CHANNELS = 4  # [enmo, dyn_norm, vert_proj, gyro_norm]
AUX_DIM = 6            # [br_norm, resp_amp_rel, has_resp, skin_temp_norm, core_or_env_temp_norm, has_temp]
DEMO_DIM = 7           # [age_norm, male, height_norm, weight_norm, bmi_norm, bsa_norm, henry_bmr_kcal_min]

# Reproducibility Seeds
SEEDS = [20261204, 20261214, 20261224]
SPLIT_SEED = 20260553
