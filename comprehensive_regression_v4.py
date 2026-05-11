"""
Comprehensive Regression Analysis with Balance Table
----------------------------------------------------
Two modes:
1. FARM_QUALIFICATION: Test treatment effects on farm qualification outcomes
2. BALANCE_TABLE: Check balance on pre-treatment characteristics

Outputs:
- Summary Table or Balance Table depending on mode
- Descriptive Statistics
- Individual regression details in Excel tabs
"""

import pandas as pd
import statsmodels.api as sm
from scipy import stats
import os
from datetime import datetime
import numpy as np

# ============================================================================
# CONFIGURATION
# ============================================================================

# Data sources
EXCEL_PATH = r'C:\Users\ACER\Documents\PhD Reaserch\Kharif 25\Rice irrigation\Data analysis\Stats\Regressions\kharif25_all_data_table.xlsx'

# ============================================================================
# DATA SOURCE TOGGLE
# ============================================================================

USE_RAW_DATA = True            # True = calculate from raw readings; False = use pre-calculated

# ============================================================================
# RAW DATA QUALIFICATION RULES (only used when USE_RAW_DATA = True)
# ============================================================================

MIN_READINGS_PER_PIPE = 2      # Minimum readings for pipe to be valid
MAX_THRESHOLD_MM = 210         # All readings must be ≤ this (mm)
MIN_THRESHOLD_MM = 110         # At least one reading must be ≤ this (mm)

# ============================================================================
# OUTCOME TYPE SELECTION
# ============================================================================

OUTCOME_TYPE = 'FARM_QUALIFICATION'  # Options: 'FARM_QUALIFICATION', 'BALANCE_TABLE', or 'VILLAGE_GROUP'

RUN_SUMMARY_TABLE = False   # True = build outcome summary table (water level, hours, yield by group & cycle)

# When OUTCOME_TYPE = 'FARM_QUALIFICATION', select which outcome to regress on.
# Turn exactly ONE to True (first True wins if multiple are set):
RUN_OUTCOME_QUALIFIED_PCT    = True   # % of pipes qualified (0–100)
RUN_OUTCOME_QUALIFIED_BINARY = True  # binary: any pipe qualified (0/1)
RUN_OUTCOME_WATER_LEVEL      = True  # avg water level reading (mm)
RUN_OUTCOME_IRRIGATION_HOURS = True  # irrigation hours per acre
RUN_OUTCOME_YIELD            = False  # avg non-basmati yield (cols 378–385)
RUN_OUTCOME_BASMATI_YIELD    = False  # basmati yield (col 412)
RUN_OUTCOME_TOTAL_YIELD      = True  # avg across all yield entries (non-basmati + basmati)
RUN_OUTCOME_PIPE_PASSING     = False  # pipe passing % (avg across 5 pipes, 0–100)
RUN_OUTCOME_PIPE_MAX_PASSING = True  # pipe max-threshold passing % (0–100)
RUN_OUTCOME_PIPE_MIN_PASSING = True  # pipe min-threshold passing % (0–100)
RUN_OUTCOME_1000_GRAIN       = True  # 1000-grain weight (g)
RUN_OUTCOME_REPORTED_IRR_VEG = False  # reported irrigation (mm) in vegetative period
RUN_OUTCOME_METER_IRR_VEG         = False  # meters data irrigation (mm) in vegetative period
RUN_OUTCOME_TRADITIONAL_IRR_HOURS = True  # traditional irrigation hours (col 442)
RUN_OUTCOME_PVC_AWARENESS    = True  # PVC pipe awareness (binary 0/1)
RUN_OUTCOME_PVC_SEEN         = True   # have you looked at the PVC pipe (binary 0/1)
RUN_OUTCOME_PVC_FREQ_3X      = True   # checks pipe three times a week (binary 0/1)
RUN_OUTCOME_AWD_KNOWLEDGE    = True  # do you know what is AWD (binary 0/1)
RUN_OUTCOME_AWD_MAX_BOUNDARY = True  # AWD max boundary awareness: 1 if answered 200mm, else 0
RUN_OUTCOME_AWD_MIN_BOUNDARY = True  # AWD min boundary awareness: 1 if answered 100mm, else 0

# When OUTCOME_TYPE = 'BALANCE_TABLE' (balance checks on pre-treatment characteristics):
RUN_BALANCE_FARM_SIZE = True      # Farm size (acres)
RUN_BALANCE_LASER_LEVEL = True    # Laser leveling frequency (years)
RUN_BALANCE_ZONE = True           # Zone (1-10, continuous)
RUN_BALANCE_VARIETY = True        # Most common variety (binary: has it or not)
RUN_BALANCE_AGE = True            # Farmer age (years)
RUN_BALANCE_SOIL_CLAY = True      # Soil clay percentage (continuous)
RUN_BALANCE_SEED_PER_ACRE = True  # Seed per acre (kg, continuous)
RUN_BALANCE_PUMP_OPERATOR = True  # Pump operator (most common category, binary)
RUN_BALANCE_HAD_FUNGI = True      # Had fungi (binary yes/no)
RUN_BALANCE_FIJI_VIRUS = True     # Fiji virus presence (binary yes/no)
RUN_BALANCE_EDUCATION = True      # Education level (ordinal 1–6)
RUN_BALANCE_SAND_PCT = True       # Soil sand percentage (continuous)
RUN_BALANCE_BOREWELL_DEPTH = True # Avg borewell depth minus water table (feet)
RUN_BALANCE_HP_PUMP = True        # Avg HP of pump (continuous)
RUN_BALANCE_DELIVERY_PIPE = True  # Avg delivery pipe diameter (mm)
RUN_BALANCE_READINGS_PER_CYCLE = True  # Number of readings per cycle

# ============================================================================
# REGRESSION TOGGLES - TURN EACH REGRESSION ON/OFF
# ============================================================================

RUN_POOLED = True                # Pooled (all cycles with cycle FE)
RUN_CYCLE_1 = False              # Cycle 1 only
RUN_CYCLE_2 = False              # Cycle 2 only
RUN_CYCLE_3 = False              # Cycle 3 only
RUN_CYCLE_4 = False              # Cycle 4 only
RUN_CYCLE_5 = False              # Cycle 5 only
RUN_CYCLE_6 = False              # Cycle 6 only
RUN_AVG_2_5 = False              # Average of cycles 2-5 per farm

# ============================================================================
# SPECIFICATION TABLE MODE (for testing FE combinations)
# ============================================================================

RUN_SPECIFICATION_TABLE = False    # True = run pooled with cumulative FE; False = normal mode
# When True, runs pooled regression with these specifications:
#   Spec 1: No FE
#   Spec 2: + Cycle FE
#   Spec 3: + Cycle + Zone FE
#   Spec 4: + Cycle + Zone + Variety FE

# ============================================================================
# SUBGROUP FILTER TOGGLES
# ============================================================================

USE_SUBGROUP_FILTER = False        # Turn on/off subgroup filtering
INCLUDE_COMPLIED = False          # Include "complied" subgroup
INCLUDE_NONCOMPLIED = False         # Include "non_complied" subgroup
INCLUDE_UNASSIGNED = False         # Include "unassigned" subgroup

# ============================================================================
# FIXED EFFECTS & BASELINE CONTROLS
# True = included in the regression; False = excluded
# ============================================================================

#                                    FARM_QUALIFICATION   BALANCE_TABLE
USE_CYCLE_FE           = True      # Cycle FE (pooled)    —
USE_ZONE_FE            = True      # Zone FE (dummies)    —
USE_VARIETY_FE         = True      # Variety FE (dummies) —
FQ_CTRL_FARM_SIZE      = True # Baseline control     —
FQ_CTRL_LASER_LEVEL    = True     # Baseline control     —
FQ_CTRL_AGE            = True   # Baseline control     —
FQ_CTRL_SOIL_CLAY      = True     # Baseline control     —
FQ_CTRL_SEED_PER_ACRE  = False     # Baseline control     —
FQ_CTRL_PUMP_OPERATOR  = True     # Baseline control     —
FQ_CTRL_HAD_FUNGI      = False    # Baseline control     —
FQ_CTRL_FIJI_VIRUS     = False     # Baseline control     —
FQ_CTRL_EDUCATION      = True    # Baseline control     —
FQ_CTRL_SAND_PCT       = True     # Baseline control     —
FQ_CTRL_BOREWELL_DEPTH = True    # Baseline control (water level to borewell gap)    —
FQ_CTRL_HP_PUMP        = True    # Baseline control     —
FQ_CTRL_DELIVERY_PIPE  = False     # Baseline control     —
FQ_CTRL_READINGS_PER_CYCLE  = False     # Baseline control     —
FQ_CTRL_MOTOR_LOWERING      = True    # Baseline control: total motor lowering (feet) in last 7 years
FQ_CTRL_SOIL_TEXTURE        = True    # Baseline control: reported soil texture (sand / clay / sand_clay dummies)

FQ_CTRL_IMPUTE_MISSING = False      # True = impute missing controls with sample mean (N=2270)
                                   # False = drop observations with missing controls (complete case)

# ============================================================================
# CLUSTERING
# ============================================================================

USE_CLUSTERING = True
CLUSTER_VARIABLE = 'village_id'
USE_VILLAGE_CYCLE_CLUSTERING = True   # True = village×cycle; False = village only
USE_TWOWAY_CLUSTERING = True          # True = cluster on village-cycle AND farm_id; False = one-way only

USE_VILLAGE_WEIGHTS = False

# ============================================================================
# SPECIFICATIONS
# ============================================================================

CYCLES_TO_INCLUDE = [2, 3, 4, 5, 6]
REFERENCE_CYCLE = 2
REFERENCE_ZONE = 1
REFERENCE_GROUP = 'control'
TOP_N_VARIETIES = 6

# ============================================================================
# COLUMN MAPPINGS
# All columns from kharif25_all_data_table.xlsx (0-based index = Excel col - 1)
# ============================================================================

# Core identifiers
COL_CYCLE           = 0    # Excel col 1:  cycle
COL_FARM_ID         = 1    # Excel col 2:  farm_id

# Pipe water level readings (5 pipes × 5 readings = 25 columns)
COL_READINGS_START       = 2    # Excel col 3:  pipe1_r1 (first reading)
COL_READINGS_END         = 26   # Excel col 27: pipe5_r5 (last reading)
COL_READINGS_PER_CYCLE   = 420  # Excel col 421: pre-computed readings per cycle
COL_1000_GRAIN_GR        = 421  # Excel col 422: 1000-grain weight (g)
COL_REPORTED_IRR_VEG_MM  = 424  # Excel col 425: reported irrigation (mm) in vegetative period
COL_METER_IRR_VEG_MM     = 425  # Excel col 426: meters data irrigation (mm) in vegetative period
COL_REPORTED_SOIL_TEXTURE    = 217  # Excel col 218: reported soil texture (sand / clay / sand_clay)
COL_TRADITIONAL_IRR_HOURS    = 441  # Excel col 442: traditional irrigation hours
COL_MOTOR_LOWERING_FEET  = 428  # Excel col 429: total motor lowering (feet) in last 7 years
COL_PVC_PIPE_AWARENESS   = 429  # Excel col 430: PVC pipe awareness (yes/no)
COL_PVC_PIPE_SEEN        = 430  # Excel col 431: have you looked at the PVC pipe (yes/no)
COL_PVC_CHECK_FREQ       = 432  # Excel col 433: how often have you looked at the PVC pipe (5 categories)
COL_AWD_KNOWLEDGE        = 433  # Excel col 434: do you know what is AWD (yes/no)
COL_AWD_MAX_BOUNDARY_MM  = 434  # Excel col 435: AWD max boundary awareness (mm, 0–300)
COL_AWD_MIN_BOUNDARY_MM  = 435  # Excel col 436: AWD min boundary awareness (mm, 0–300)

# Treatment & location
COL_VILLAGE_ID      = 27   # Excel col 28: village_id
COL_AWD_GROUP       = 28   # Excel col 29: AWD group
COL_AWD_SUBGROUP    = 29   # Excel col 30: AWD subgroup

# Farm characteristics
COL_FARM_SIZE       = 30   # Excel col 31: farm size
COL_RC_STUDY_GROUP  = 31   # Excel col 32: RC study group
COL_RC_STUDY_SUBGROUP = 32 # Excel col 33: RC study subgroup
COL_METER_ID1       = 33   # Excel col 34: meter ID 1
COL_METER_ID2       = 34   # Excel col 35: meter ID 2
COL_ZONE            = 35   # Excel col 36: zone

# Agronomic / survey variables
COL_LASER_LEVEL     = 226  # Excel col 227: laser leveling (years)
COL_SEED_PER_ACRE   = 79   # Excel col 80:  seed per acre
COL_PUMP_OPERATOR   = 111  # Excel col 112: who operates the pump
COL_HAD_FUNGI       = 238  # Excel col 239: had fungi
COL_FIJI_VIRUS      = 260  # Excel col 261: fiji virus presence (yes/no)
COL_FARMER_AGE      = 309  # Excel col 310: farmer age
COL_EDUCATION_LEVEL = 316  # Excel col 317: education level

# Non-basmati variety & yield (interleaved pairs: variety_n at even index, yield_n at odd)
COL_VARIETY_1       = 377  # Excel col 378: non-basmati variety 1
COL_YIELD_1         = 378  # Excel col 379: yield 1
COL_VARIETY_2       = 379  # Excel col 380: non-basmati variety 2
COL_YIELD_2         = 380  # Excel col 381: yield 2
COL_VARIETY_3       = 381  # Excel col 382: non-basmati variety 3
COL_YIELD_3         = 382  # Excel col 383: yield 3
COL_VARIETY_4       = 383  # Excel col 384: non-basmati variety 4
COL_YIELD_4         = 384  # Excel col 385: yield 4
# Basmati variety & yield (separate columns)
COL_BASMATI_VARIETY = 410  # Excel col 411: basmati variety name
COL_BASMATI_YIELD   = 411  # Excel col 412: basmati yield

# Soil & irrigation (from lab/meter data merged into table)
COL_SAND_PCT                        = 386  # Excel col 387: sand %
COL_SILT_PCT                        = 387  # Excel col 388: silt %
COL_CLAY_PCT                        = 388  # Excel col 389: clay %
COL_IRRIGATION_HOURS_PER_ACRE       = 389  # Excel col 390: irrigation hours per acre
COL_AVG_FLOODING_HEIGHT_CM          = 390  # Excel col 391: avg flooding height (cm)
COL_AVG_BOREWELL_DEPTH_WATER_TABLE  = 391  # Excel col 392: avg borewell depth minus water table
COL_AVG_HP_PUMP                     = 392  # Excel col 393: avg HP of pump
COL_AVG_DELIVERY_PIPE_MM            = 393  # Excel col 394: avg delivery pipe diameter (mm)

# Pipe-level outcome columns (one entry per pipe, 5 pipes total; 0 or 1 per row)
COL_PIPE_PASSING_COLS     = [395, 396, 397, 398, 399]   # Excel 396–400: pipe 1–5 passing
COL_PIPE_MAX_PASSING_COLS = [400, 402, 404, 406, 408]   # Excel 401, 403, 405, 407, 409
COL_PIPE_MIN_PASSING_COLS = [401, 403, 405, 407, 409]   # Excel 402, 404, 406, 408, 410

# Output settings
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_FILENAME = 'comprehensive_regression_results.xlsx'

PRINT_FULL_OLS = False

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def reorder_params(model):
    """Return model param index with group_treatment always before group_training."""
    idx = list(model.params.index)
    if 'group_treatment' in idx and 'group_training' in idx:
        tr_pos  = idx.index('group_treatment')
        trn_pos = idx.index('group_training')
        if trn_pos < tr_pos:  # training is before treatment — swap
            idx[tr_pos], idx[trn_pos] = idx[trn_pos], idx[tr_pos]
    return idx

def get_significance_stars(pval):
    if pval < 0.01:
        return '***'
    elif pval < 0.05:
        return '**'
    elif pval < 0.10:
        return '*'
    else:
        return ''

def get_ctrl_mean(model):
    """Return the raw mean of the outcome for the control group (rows where all treatment dummies == 0)."""
    y_vals = model.model.endog
    exog_names = model.model.exog_names
    X = model.model.exog
    treat_cols = [i for i, n in enumerate(exog_names) if n.startswith('group_')]
    ctrl_mask = np.all(X[:, treat_cols] == 0, axis=1) if treat_cols else np.ones(len(y_vals), dtype=bool)
    ctrl_y = y_vals[ctrl_mask]
    return ctrl_y.mean() if len(ctrl_y) > 0 else np.nan

def calculate_qualification_from_raw(df_raw):
    """Calculate qualified_farm (binary) and qualified_pct from raw water level readings"""
    
    print(f"\n{'='*70}")
    print("CALCULATING QUALIFICATION FROM RAW READINGS")
    print(f"{'='*70}")
    print(f"Rules:")
    print(f"  Min readings per pipe: {MIN_READINGS_PER_PIPE}")
    print(f"  Max threshold: {MAX_THRESHOLD_MM} mm (all readings must be ≤)")
    print(f"  Min threshold: {MIN_THRESHOLD_MM} mm (at least one reading must be ≤)")
    print(f"{'='*70}")
    
    results = []
    
    # Get reading columns (pipe1_r1 through pipe5_r5)
    reading_cols = df_raw.columns[COL_READINGS_START:COL_READINGS_END+1]

    for idx, row in df_raw.iterrows():
        farm_id = row.iloc[COL_FARM_ID]
        cycle = row.iloc[COL_CYCLE]
        
        valid_pipes = 0
        qualified_pipes = 0
        
        # Check each pipe (5 pipes total)
        for pipe_num in range(1, 6):
            # Get readings for this pipe
            pipe_cols = [col for col in reading_cols if col.startswith(f'pipe{pipe_num}_')]
            pipe_readings = row[pipe_cols].dropna().values
            
            # Convert to numeric and filter valid readings
            pipe_readings = pd.to_numeric(pipe_readings, errors='coerce')
            pipe_readings = pipe_readings[~np.isnan(pipe_readings)]
            
            # Check if pipe is valid (has enough readings)
            if len(pipe_readings) >= MIN_READINGS_PER_PIPE:
                valid_pipes += 1
                
                # Check if pipe is qualified
                all_below_max = all(r <= MAX_THRESHOLD_MM for r in pipe_readings)
                any_below_min = any(r <= MIN_THRESHOLD_MM for r in pipe_readings)
                
                if all_below_max and any_below_min:
                    qualified_pipes += 1
        
        # Calculate outcomes
        qualified_farm = (1 if qualified_pipes > 0 else 0) if valid_pipes > 0 else np.nan
        qualified_pct  = (qualified_pipes / valid_pipes * 100) if valid_pipes > 0 else np.nan
        
        results.append({
            'farm_id': farm_id,
            'cycle': cycle,
            'valid_pipes': valid_pipes,
            'qualified_pipes': qualified_pipes,
            'qualified_farm': qualified_farm,
            'qualified_pct': qualified_pct
        })
    
    df_results = pd.DataFrame(results)
    
    # Show summary
    print(f"\nCalculation complete:")
    print(f"  Total farm-cycle observations: {len(df_results)}")
    print(f"  Avg valid pipes per observation: {df_results['valid_pipes'].mean():.2f}")
    print(f"  Avg qualified pipes per observation: {df_results['qualified_pipes'].mean():.2f}")
    print(f"  Binary qualification rate: {df_results['qualified_farm'].mean()*100:.1f}%")
    print(f"  Avg qualification percentage: {df_results['qualified_pct'].mean():.1f}%")
    print(f"{'='*70}\n")
    
    return df_results

def get_descriptive_stats(df):
    """Calculate descriptive statistics for a dataset"""
    stats = {
        'N_total': len(df),
        'N_villages': df['village_id'].nunique(),
        'N_farms': df['farm_id'].nunique(),
        'N_clusters': df['cluster_var'].nunique()
    }
    
    # Average farms per village
    farms_per_village = df.groupby('village_id')['farm_id'].nunique()
    stats['Avg_farms_per_village'] = farms_per_village.mean()
    stats['Min_farms_per_village'] = farms_per_village.min()
    stats['Max_farms_per_village'] = farms_per_village.max()
    
    # Group means
    for group in df['treatment_group'].unique():
        group_data = df[df['treatment_group'] == group]
        stats[f'Mean_{group}'] = group_data['qualified_pct'].mean()
        stats[f'N_{group}'] = len(group_data)
    
    return stats

def run_regression(X, y, df, name, use_weights=True, use_clustering=True):
    """Run regression with configured options"""
    print(f"\n{'='*70}")
    print(f"RUNNING: {name}")
    print(f"{'='*70}")
    print(f"N observations: {len(df)}")
    print(f"N villages: {df['village_id'].nunique()}")
    print(f"N farms: {df['farm_id'].nunique()}")
    print(f"N clusters (dimension 1): {df['cluster_var'].nunique()}")
    if USE_TWOWAY_CLUSTERING and use_clustering:
        print(f"N clusters (dimension 2): {df['farm_id'].nunique()}")
    
    # Farms per village
    farms_per_village = df.groupby('village_id')['farm_id'].nunique()
    print(f"Farms per village: {farms_per_village.mean():.1f} (avg), {farms_per_village.min()}-{farms_per_village.max()} (range)")
    
    # Show group means
    print("\nGroup means:")
    for group in sorted(df['treatment_group'].unique()):
        group_data = df[df['treatment_group'] == group]
        mean_val = y[df['treatment_group'] == group].mean()
        n_obs = len(group_data)
        print(f"  {group.capitalize()}: {mean_val:.2f} (N={n_obs})")
    
    # Drop rows where X or y contain NaN/inf (complete-case for this regression)
    valid_mask = (
        np.isfinite(X.values).all(axis=1) &
        np.isfinite(y.values)
    )
    if valid_mask.sum() < len(X):
        print(f"  Dropping {(~valid_mask).sum()} rows with NaN/inf in X or y (complete case: {valid_mask.sum()} obs)")
        X  = X[valid_mask]
        y  = y[valid_mask]
        df = df[valid_mask]

    if len(y) == 0:
        raise ValueError(f"No observations remaining after dropping missing values in regression '{name}'.")

    # Fit base model first
    if use_weights and USE_VILLAGE_WEIGHTS:
        base_model = sm.WLS(y, X, weights=df['weight']).fit()
    else:
        base_model = sm.OLS(y, X).fit()
    
    # Apply clustering
    if use_clustering and USE_CLUSTERING:
        if USE_TWOWAY_CLUSTERING:
            print("Clustering: Two-way (village-cycle + farm)")
            # Two-way clustering using Cameron-Gelbach-Miller method
            
            # Cluster by dimension 1 (village-cycle)
            if use_weights and USE_VILLAGE_WEIGHTS:
                cov1 = sm.WLS(y, X, weights=df['weight']).fit(
                    cov_type='cluster',
                    cov_kwds={'groups': df['cluster_var']}
                ).cov_params()
            else:
                cov1 = sm.OLS(y, X).fit(
                    cov_type='cluster',
                    cov_kwds={'groups': df['cluster_var']}
                ).cov_params()
            
            # Cluster by dimension 2 (farm)
            if use_weights and USE_VILLAGE_WEIGHTS:
                cov2 = sm.WLS(y, X, weights=df['weight']).fit(
                    cov_type='cluster',
                    cov_kwds={'groups': df['farm_id']}
                ).cov_params()
            else:
                cov2 = sm.OLS(y, X).fit(
                    cov_type='cluster',
                    cov_kwds={'groups': df['farm_id']}
                ).cov_params()
            
            # Intersection: Use heteroskedasticity-robust SEs
            if use_weights and USE_VILLAGE_WEIGHTS:
                cov_int = sm.WLS(y, X, weights=df['weight']).fit(
                    cov_type='HC1'
                ).cov_params()
            else:
                cov_int = sm.OLS(y, X).fit(
                    cov_type='HC1'
                ).cov_params()
            
            # Cameron-Gelbach-Miller: Var(two-way) = Var(1) + Var(2) - Var(intersection)
            cov_twoway = cov1 + cov2 - cov_int
            
            # Create wrapper class to properly return two-way covariance
            class TwoWayClusteredResults:
                def __init__(self, base_model, cov_twoway):
                    self._base = base_model
                    self._cov_twoway = cov_twoway
                    
                def __getattr__(self, name):
                    return getattr(self._base, name)
                
                @property
                def cov_params(self):
                    return self._cov_twoway
                
                @property
                def bse(self):
                    return pd.Series(np.sqrt(np.diag(self._cov_twoway)), index=self._cov_twoway.index)
                
                @property
                def tvalues(self):
                    return pd.Series(self.params.values / self.bse.values, index=self.params.index)
                
                @property
                def pvalues(self):
                    from scipy.stats import t as t_dist
                    pvals = 2 * (1 - t_dist.cdf(np.abs(self.tvalues.values), self.df_resid))
                    return pd.Series(pvals, index=self.tvalues.index)
                
                def conf_int(self, alpha=0.05):
                    from scipy.stats import t as t_dist
                    q = t_dist.ppf(1 - alpha / 2, self.df_resid)
                    lower = self.params - q * self.bse
                    upper = self.params + q * self.bse
                    return pd.DataFrame({0: lower, 1: upper}, index=self.params.index)
            
            model = TwoWayClusteredResults(base_model, cov_twoway)
            
        else:
            print("Clustering: One-way (village-cycle)")
            if use_weights and USE_VILLAGE_WEIGHTS:
                model = sm.WLS(y, X, weights=df['weight']).fit(
                    cov_type='cluster',
                    cov_kwds={'groups': df['cluster_var']}
                )
            else:
                model = sm.OLS(y, X).fit(
                    cov_type='cluster',
                    cov_kwds={'groups': df['cluster_var']}
                )
    else:
        print("Clustering: None")
        model = base_model
    
    if PRINT_FULL_OLS:
        print("\n" + str(model.summary))
    
    return model

def create_dummies(df, include_cycle_fe=True):
    """Create dummy variables based on configuration"""
    
    # Treatment dummies (always)
    treatment_dummies = pd.get_dummies(df['treatment_group'], prefix='group', drop_first=False, dtype=int)
    if f'group_{REFERENCE_GROUP}' in treatment_dummies.columns:
        treatment_dummies = treatment_dummies.drop(columns=[f'group_{REFERENCE_GROUP}'])
    
    dummy_list = [treatment_dummies]
    
    # Cycle dummies
    if include_cycle_fe and USE_CYCLE_FE:
        cycle_dummies = pd.get_dummies(df['cycle'], prefix='cycle', drop_first=False, dtype=int)
        if f'cycle_{REFERENCE_CYCLE}' in cycle_dummies.columns:
            cycle_dummies = cycle_dummies.drop(columns=[f'cycle_{REFERENCE_CYCLE}'])
        dummy_list.append(cycle_dummies)
    
    # Zone dummies (FE)
    if USE_ZONE_FE and 'zone' in df.columns:
        zone_dummies = pd.get_dummies(df['zone'].astype('Int64'), prefix='zone', drop_first=True, dtype=int)
        dummy_list.append(zone_dummies)

    # Variety dummies (top N minus reference + 'other' for all remaining varieties)
    if USE_VARIETY_FE and 'variety' in df.columns:
        variety_dummies = pd.get_dummies(df['variety'], prefix='variety', drop_first=False, dtype=int)
        # Include top varieties (excluding reference) + 'other'
        top_variety_cols = [f'variety_{v}' for v in top_varieties if v != reference_variety]
        wanted_cols = top_variety_cols + (['variety_other'] if 'variety_other' in variety_dummies.columns else [])
        variety_dummies = variety_dummies[[col for col in wanted_cols if col in variety_dummies.columns]]
        if len(variety_dummies.columns) > 0:
            dummy_list.append(variety_dummies)

    # Baseline controls (continuous/binary covariates)
    _ctrl_map = [
        (FQ_CTRL_FARM_SIZE,      'farm_size'),
        (FQ_CTRL_LASER_LEVEL,    'laser_level_years'),
        (FQ_CTRL_AGE,            'age'),
        (FQ_CTRL_SOIL_CLAY,      'clay_pct'),
        (FQ_CTRL_SEED_PER_ACRE,  'seed_per_acre'),
        (FQ_CTRL_PUMP_OPERATOR,  'pump_operator_common'),
        (FQ_CTRL_HAD_FUNGI,      'had_fungi'),
        (FQ_CTRL_FIJI_VIRUS,     'fiji_virus'),
        (FQ_CTRL_EDUCATION,      'education_ordinal'),
        (FQ_CTRL_SAND_PCT,       'sand_pct'),
        (FQ_CTRL_BOREWELL_DEPTH, 'borewell_depth'),
        (FQ_CTRL_HP_PUMP,        'hp_pump'),
        (FQ_CTRL_DELIVERY_PIPE,  'delivery_pipe_mm'),
        (FQ_CTRL_READINGS_PER_CYCLE, 'readings_per_cycle'),
        (FQ_CTRL_MOTOR_LOWERING,     'motor_lowering_feet'),
        (FQ_CTRL_SOIL_TEXTURE,       'soil_texture_clay'),
        (FQ_CTRL_SOIL_TEXTURE,       'soil_texture_sand_clay'),
    ]
    for toggle, col in _ctrl_map:
        if toggle and col in df.columns:
            dummy_list.append(df[[col]].astype(float))

    X = pd.concat(dummy_list, axis=1)
    X = sm.add_constant(X)
    y = df['qualified_pct']
    
    X = X.astype(float)
    y = y.astype(float)
    
    return X, y

def create_treatment_only_dummies(df):
    """Create treatment dummies for balance table, with optional zone/village FE."""

    # Treatment dummies (always)
    treatment_dummies = pd.get_dummies(df['treatment_group'], prefix='group', drop_first=False, dtype=int)
    if f'group_{REFERENCE_GROUP}' in treatment_dummies.columns:
        treatment_dummies = treatment_dummies.drop(columns=[f'group_{REFERENCE_GROUP}'])
    dummy_list = [treatment_dummies]

    X = pd.concat(dummy_list, axis=1)
    X = sm.add_constant(X)
    X = X.astype(float)

    return X

# ============================================================================
# RESOLVE OUTCOME VARIABLE FROM TOGGLES (needed before data loading)
# ============================================================================

if OUTCOME_TYPE == 'FARM_QUALIFICATION':
    _outcome_toggle_map_early = [
        (RUN_OUTCOME_QUALIFIED_PCT,    'QUALIFIED_PCT'),
        (RUN_OUTCOME_QUALIFIED_BINARY, 'QUALIFIED_BINARY'),
        (RUN_OUTCOME_WATER_LEVEL,      'WATER_LEVEL'),
        (RUN_OUTCOME_IRRIGATION_HOURS, 'IRRIGATION_HOURS'),
        (RUN_OUTCOME_YIELD,            'YIELD'),
        (RUN_OUTCOME_BASMATI_YIELD,    'BASMATI_YIELD'),
        (RUN_OUTCOME_TOTAL_YIELD,      'TOTAL_YIELD'),
        (RUN_OUTCOME_PIPE_PASSING,     'PIPE_PASSING'),
        (RUN_OUTCOME_PIPE_MAX_PASSING, 'PIPE_MAX_PASSING'),
        (RUN_OUTCOME_PIPE_MIN_PASSING, 'PIPE_MIN_PASSING'),
        (RUN_OUTCOME_1000_GRAIN,       '1000_GRAIN'),
        (RUN_OUTCOME_REPORTED_IRR_VEG, 'REPORTED_IRR_VEG'),
        (RUN_OUTCOME_METER_IRR_VEG,         'METER_IRR_VEG'),
        (RUN_OUTCOME_TRADITIONAL_IRR_HOURS, 'TRADITIONAL_IRR_HOURS'),
        (RUN_OUTCOME_PVC_AWARENESS,    'PVC_AWARENESS'),
        (RUN_OUTCOME_PVC_SEEN,         'PVC_SEEN'),
        (RUN_OUTCOME_PVC_FREQ_3X,      'PVC_FREQ_3X'),
        (RUN_OUTCOME_AWD_KNOWLEDGE,    'AWD_KNOWLEDGE'),
        (RUN_OUTCOME_AWD_MAX_BOUNDARY, 'AWD_MAX_BOUNDARY'),
        (RUN_OUTCOME_AWD_MIN_BOUNDARY, 'AWD_MIN_BOUNDARY'),
    ]
    _active_early = [key for toggle, key in _outcome_toggle_map_early if toggle]
    if not _active_early:
        raise ValueError("No outcome variable selected. Set at least one RUN_OUTCOME_* toggle to True.")
    OUTCOME_VARIABLES = _active_early   # all active outcomes — loop runs once per outcome
    OUTCOME_VARIABLE  = _active_early[0]  # kept for data-loading compat (all outcomes computed anyway)
else:
    OUTCOME_VARIABLES = []
    OUTCOME_VARIABLE  = None  # BALANCE_TABLE and VILLAGE_GROUP do not use this

# ============================================================================
# DATA LOADING
# ============================================================================

print("\n" + "="*70)
print("COMPREHENSIVE REGRESSION ANALYSIS")
print(f"Mode: {OUTCOME_TYPE}")
print("="*70)

# Load data based on USE_RAW_DATA toggle
print("\n" + "="*70)
print("LOADING RAW WATER LEVEL DATA")
print("="*70)

df_raw = pd.read_excel(EXCEL_PATH)
print(f"Raw data rows: {len(df_raw)}")

if OUTCOME_TYPE == 'FARM_QUALIFICATION' and OUTCOME_VARIABLE in ('QUALIFIED_PCT', 'QUALIFIED_BINARY'):
    df_qualification = calculate_qualification_from_raw(df_raw)

df = df_raw.copy()
df['cycle'] = pd.to_numeric(df.iloc[:, COL_CYCLE], errors='coerce')
df['farm_id'] = df.iloc[:, COL_FARM_ID]
df['village_id'] = df.iloc[:, COL_VILLAGE_ID]
df['treatment_group'] = df.iloc[:, COL_AWD_GROUP].astype(str).str.strip().str.lower()
df = df[df['treatment_group'] != 'dsr'].copy()
print(f"Excluded DSR farms. Remaining rows: {len(df)}")
df['subgroup'] = df.iloc[:, COL_AWD_SUBGROUP].astype(str).str.strip().str.lower()
df['zone'] = pd.to_numeric(df.iloc[:, COL_ZONE], errors='coerce')
# Readings per cycle: read from pre-computed Excel column 421
df['readings_per_cycle'] = pd.to_numeric(df.iloc[:, COL_READINGS_PER_CYCLE], errors='coerce')

if OUTCOME_TYPE == 'FARM_QUALIFICATION' and OUTCOME_VARIABLE in ('QUALIFIED_PCT', 'QUALIFIED_BINARY'):
    df = df.merge(df_qualification[['farm_id', 'cycle', 'qualified_farm', 'qualified_pct']],
                  on=['farm_id', 'cycle'], how='left')

if OUTCOME_TYPE == 'FARM_QUALIFICATION':
    # Water level: mean of all pipe readings (mm) — NaN if no valid pipes
    _reading_df = df.iloc[:, COL_READINGS_START:COL_READINGS_END+1].apply(pd.to_numeric, errors='coerce')
    _has_valid_pipes = pd.Series(False, index=df.index)
    for _p in range(5):
        _has_valid_pipes |= (_reading_df.iloc[:, _p*5:(_p+1)*5].count(axis=1) >= MIN_READINGS_PER_PIPE)
    df['water_level'] = _reading_df.mean(axis=1).where(_has_valid_pipes, np.nan)

    # Irrigation hours per acre
    df['irrigation_hours'] = pd.to_numeric(df.iloc[:, COL_IRRIGATION_HOURS_PER_ACRE], errors='coerce')

    # Yield: mean across up to 4 non-basmati entries only
    _yield_df = df.iloc[:, [COL_YIELD_1, COL_YIELD_2, COL_YIELD_3, COL_YIELD_4]].apply(pd.to_numeric, errors='coerce')
    df['avg_yield'] = _yield_df.mean(axis=1)

    # Basmati yield
    df['basmati_yield'] = pd.to_numeric(df.iloc[:, COL_BASMATI_YIELD], errors='coerce')

    # Total yield: mean across all 4 non-basmati entries + basmati (ignores NaN)
    _total_yield_df = df.iloc[:, [COL_YIELD_1, COL_YIELD_2, COL_YIELD_3, COL_YIELD_4, COL_BASMATI_YIELD]].apply(pd.to_numeric, errors='coerce')
    df['total_yield'] = _total_yield_df.mean(axis=1)

    # 1000-grain weight (g)
    df['grain_1000_gr'] = pd.to_numeric(df.iloc[:, COL_1000_GRAIN_GR], errors='coerce')

    # Reported irrigation (mm) in vegetative period
    df['reported_irr_veg_mm'] = pd.to_numeric(df.iloc[:, COL_REPORTED_IRR_VEG_MM], errors='coerce')

    # Meters data irrigation (mm) in vegetative period
    df['meter_irr_veg_mm'] = pd.to_numeric(df.iloc[:, COL_METER_IRR_VEG_MM], errors='coerce')

    # Traditional irrigation hours
    df['traditional_irr_hours'] = pd.to_numeric(df.iloc[:, COL_TRADITIONAL_IRR_HOURS], errors='coerce')

    # PVC pipe awareness (yes=1, no=0)
    _pvc_raw = df.iloc[:, COL_PVC_PIPE_AWARENESS].astype(str).str.strip().str.lower()
    df['pvc_awareness'] = _pvc_raw.map({'yes': 1, 'no': 0, '1': 1, '0': 0, 'true': 1, 'false': 0})

    # Have you looked at the PVC pipe (yes=1, no=0)
    _pvc_seen_raw = df.iloc[:, COL_PVC_PIPE_SEEN].astype(str).str.strip().str.lower()
    df['pvc_seen'] = _pvc_seen_raw.map({'yes': 1, 'no': 0, '1': 1, '0': 0, 'true': 1, 'false': 0})

    # AWD max boundary awareness: binary 1 = answered 200mm (correct), 0 = any other numeric answer, NaN = missing
    _awd_max_raw = pd.to_numeric(df.iloc[:, COL_AWD_MAX_BOUNDARY_MM], errors='coerce')
    df['awd_max_boundary_mm'] = _awd_max_raw.apply(lambda x: 1 if x == 200 else (0 if pd.notna(x) else np.nan))

    # AWD min boundary awareness: binary 1 = answered 100mm (correct), 0 = any other numeric answer, NaN = missing
    _awd_min_raw = pd.to_numeric(df.iloc[:, COL_AWD_MIN_BOUNDARY_MM], errors='coerce')
    df['awd_min_boundary_mm'] = _awd_min_raw.apply(lambda x: 1 if x == 100 else (0 if pd.notna(x) else np.nan))

    # AWD knowledge (yes=1, no=0)
    _awd_know_raw = df.iloc[:, COL_AWD_KNOWLEDGE].astype(str).str.strip().str.lower()
    df['awd_knowledge'] = _awd_know_raw.map({'yes': 1, 'no': 0, '1': 1, '0': 0, 'true': 1, 'false': 0})

    # PVC check frequency: binary 1 = "Three times a week", 0 = all other valid answers
    _pvc_freq_raw = df.iloc[:, COL_PVC_CHECK_FREQ].astype(str).str.strip()
    _valid_freq = {'Once a month (or less)', 'Once in two weeks', 'Once a week', 'Twice a week', 'Three times a week'}
    df['pvc_freq_3x'] = _pvc_freq_raw.apply(
        lambda x: 1 if x == 'Three times a week' else (0 if x in _valid_freq else np.nan)
    )

    # Pipe passing: mean of 5 binary pipe columns × 100 (→ 0–100) — NaN if no valid pipes
    _pipe_pass_df = df.iloc[:, COL_PIPE_PASSING_COLS].apply(pd.to_numeric, errors='coerce')
    df['pipe_passing_pct'] = (_pipe_pass_df.mean(axis=1) * 100).where(_has_valid_pipes, np.nan)

    # Pipe max passing: (# valid pipes with max(readings) ≤ MAX_THRESHOLD) / # valid pipes × 100
    # Pipe min passing: (# valid pipes with min(readings) ≤ MIN_THRESHOLD) / # valid pipes × 100
    # Same valid-pipe denominator logic as qualified_pct — divides by valid pipes, not always 5
    _valid_count   = pd.Series(0.0, index=df.index)
    _max_pass_count = pd.Series(0.0, index=df.index)
    _min_pass_count = pd.Series(0.0, index=df.index)
    for _p in range(5):
        _pcols = _reading_df.iloc[:, _p*5:(_p+1)*5]
        _valid = _pcols.count(axis=1) >= MIN_READINGS_PER_PIPE
        _valid_count    += _valid.astype(float)
        _max_pass_count += (_valid & (_pcols.max(axis=1) <= MAX_THRESHOLD_MM)).astype(float)
        _min_pass_count += (_valid & (_pcols.min(axis=1) <= MIN_THRESHOLD_MM)).astype(float)
    df['pipe_max_passing_pct'] = (_max_pass_count / _valid_count * 100).where(_valid_count > 0, np.nan)
    df['pipe_min_passing_pct'] = (_min_pass_count / _valid_count * 100).where(_valid_count > 0, np.nan)

if OUTCOME_TYPE == 'BALANCE_TABLE' and RUN_BALANCE_FARM_SIZE:
    df['farm_size'] = pd.to_numeric(df.iloc[:, COL_FARM_SIZE], errors='coerce')

df['valid_farm'] = 1

# Filter: only valid farms
df = df[df['valid_farm'] == 1]

# Load FQ baseline controls BEFORE cycle filter so cycle-1 survey values can be
# filled across all cycles (cycle 1 is where survey data lives, but it gets
# removed by the filter below — so we must fill first, then filter).
if OUTCOME_TYPE == 'FARM_QUALIFICATION':
    _fq_numeric_controls = [
        (FQ_CTRL_FARM_SIZE,      'farm_size',         COL_FARM_SIZE),
        (FQ_CTRL_LASER_LEVEL,    'laser_level_years', COL_LASER_LEVEL),
        (FQ_CTRL_AGE,            'age',               COL_FARMER_AGE),
        (FQ_CTRL_SOIL_CLAY,      'clay_pct',          COL_CLAY_PCT),
        (FQ_CTRL_SEED_PER_ACRE,  'seed_per_acre',     COL_SEED_PER_ACRE),
        (FQ_CTRL_SAND_PCT,       'sand_pct',          COL_SAND_PCT),
        (FQ_CTRL_BOREWELL_DEPTH, 'borewell_depth',    COL_AVG_BOREWELL_DEPTH_WATER_TABLE),
        (FQ_CTRL_HP_PUMP,        'hp_pump',           COL_AVG_HP_PUMP),
        (FQ_CTRL_DELIVERY_PIPE,  'delivery_pipe_mm',    COL_AVG_DELIVERY_PIPE_MM),
        (FQ_CTRL_MOTOR_LOWERING, 'motor_lowering_feet', COL_MOTOR_LOWERING_FEET),
    ]
    for toggle, colname, col_idx in _fq_numeric_controls:
        if toggle:
            df[colname] = pd.to_numeric(df.iloc[:, col_idx], errors='coerce')
            print(f"  ✓ FQ control loaded: {colname}")
    if FQ_CTRL_PUMP_OPERATOR:
        pump_vals = df.iloc[:, COL_PUMP_OPERATOR].astype(str).str.strip().str.lower()
        pump_clean = pump_vals[~pump_vals.isin(['nan', ''])]
        _mc_pump = pump_clean.value_counts().index[0] if len(pump_clean) > 0 else None
        df['pump_operator_common'] = (pump_vals == _mc_pump).astype(float)
        df.loc[pump_vals.isin(['nan', '']), 'pump_operator_common'] = np.nan
        print(f"  ✓ FQ control loaded: pump_operator_common (most common: {_mc_pump})")
    if FQ_CTRL_HAD_FUNGI:
        fungi_raw = df.iloc[:, COL_HAD_FUNGI].astype(str).str.strip().str.lower()
        df['had_fungi'] = fungi_raw.map({'yes': 1, 'no': 0, '1': 1, '0': 0, 'true': 1, 'false': 0})
        print("  ✓ FQ control loaded: had_fungi")
    if FQ_CTRL_FIJI_VIRUS:
        fiji_raw = df.iloc[:, COL_FIJI_VIRUS].astype(str).str.strip().str.lower()
        df['fiji_virus'] = fiji_raw.map({'yes': 1, 'no': 0, '1': 1, '0': 0, 'true': 1, 'false': 0})
        print("  ✓ FQ control loaded: fiji_virus")
    if FQ_CTRL_EDUCATION:
        edu_vals = df.iloc[:, COL_EDUCATION_LEVEL].astype(str).str.strip().str.lower()
        df['education_ordinal'] = edu_vals.map({
            'no formal education': 1, 'primary education (up to class 5)': 2,
            'secondary education (between class 6-10)': 3, 'high school (between class 11-12)': 4,
            'graduation': 5, "master's degree": 6,
        })
        print("  ✓ FQ control loaded: education_ordinal")
    if FQ_CTRL_SOIL_TEXTURE:
        _tex_raw = df.iloc[:, COL_REPORTED_SOIL_TEXTURE].astype(str).str.strip().str.lower()
        _valid_textures = {'sand', 'clay', 'sand_clay'}
        _tex_clean = _tex_raw.apply(lambda x: x if x in _valid_textures else np.nan)
        # Dummies: sand=reference (dropped), clay dummy, sand_clay dummy
        df['soil_texture_clay']     = (_tex_clean == 'clay').astype(float).where(_tex_clean.notna(), np.nan)
        df['soil_texture_sand_clay'] = (_tex_clean == 'sand_clay').astype(float).where(_tex_clean.notna(), np.nan)
        print("  ✓ FQ control loaded: soil_texture (sand=reference, dummies for clay & sand_clay)")
    # Fill across all cycles WHILE cycle 1 is still present
    _survey_cols = [c for _, c, _ in _fq_numeric_controls] + ['pump_operator_common', 'had_fungi', 'fiji_virus', 'education_ordinal', 'soil_texture_clay', 'soil_texture_sand_clay']
    _active_survey_cols = [c for c in _survey_cols if c in df.columns]
    if _active_survey_cols:
        df[_active_survey_cols] = (
            df.groupby('farm_id')[_active_survey_cols]
            .transform(lambda x: x.ffill().bfill())
        )
        if FQ_CTRL_IMPUTE_MISSING:
            # Impute remaining NaN with sample mean → N stays at 2270
            _fill_values = {
                col: df[col].mean(skipna=True)
                for col in _active_survey_cols
                if df[col].isna().any()
            }
            if _fill_values:
                df = df.fillna(_fill_values)
                for col, mean_val in _fill_values.items():
                    print(f"  ✓ {col}: imputed missing values with mean={mean_val:.3f}")
        else:
            # Complete case: keep NaN → dropna() will reduce N to ~1490
            print(f"  FQ_CTRL_IMPUTE_MISSING=False → missing controls kept, N will drop to complete cases")

# Outcome map — defined once, used in the per-outcome loop below
_outcome_map = {
    'QUALIFIED_PCT':    ('qualified_pct',       'Qualified % (pct of pipes, 0–100)'),
    'QUALIFIED_BINARY': ('qualified_farm',       'Qualified Farm (binary 0/1)'),
    'WATER_LEVEL':      ('water_level',          'Avg Water Level reading (mm)'),
    'IRRIGATION_HOURS': ('irrigation_hours',     'Irrigation Hours per Acre'),
    'YIELD':            ('avg_yield',            'Average Non-Basmati Yield (across up to 4 crop entries)'),
    'BASMATI_YIELD':    ('basmati_yield',         'Basmati Yield (col 412)'),
    'TOTAL_YIELD':      ('total_yield',           'Total Yield — Non-Basmati + Basmati (avg across all entries)'),
    'PIPE_PASSING':     ('pipe_passing_pct',     'Pipe Passing % (avg across 5 pipes, 0–100)'),
    'PIPE_MAX_PASSING': ('pipe_max_passing_pct', 'Pipe Max-Threshold Passing % (0–100)'),
    'PIPE_MIN_PASSING': ('pipe_min_passing_pct', 'Pipe Min-Threshold Passing % (0–100)'),
    '1000_GRAIN':       ('grain_1000_gr',         '1000-Grain Weight (g)'),
    'REPORTED_IRR_VEG': ('reported_irr_veg_mm',   'Reported Irrigation (mm) in Vegetative Period'),
    'METER_IRR_VEG':         ('meter_irr_veg_mm',       'Meters Data Irrigation (mm) in Vegetative Period'),
    'TRADITIONAL_IRR_HOURS': ('traditional_irr_hours',  'Traditional Irrigation Hours'),
    'PVC_AWARENESS':    ('pvc_awareness',          'PVC Pipe Awareness (binary 0/1)'),
    'PVC_SEEN':         ('pvc_seen',               'Have You Looked at the PVC Pipe (binary 0/1)'),
    'PVC_FREQ_3X':      ('pvc_freq_3x',            'Checks Pipe Three Times a Week (binary 0/1)'),
    'AWD_KNOWLEDGE':    ('awd_knowledge',           'Do You Know What is AWD (binary 0/1)'),
    'AWD_MAX_BOUNDARY': ('awd_max_boundary_mm',     'AWD Max Boundary Correct (1 = answered 200mm, binary)'),
    'AWD_MIN_BOUNDARY': ('awd_min_boundary_mm',     'AWD Min Boundary Correct (1 = answered 100mm, binary)'),
}

# Cycle-1-only outcomes (survey/harvest — collected once per season, not per cycle)
CYCLE_1_ONLY_OUTCOMES = {
    'YIELD', 'BASMATI_YIELD', 'TOTAL_YIELD', '1000_GRAIN',
    'IRRIGATION_HOURS', 'REPORTED_IRR_VEG', 'METER_IRR_VEG', 'TRADITIONAL_IRR_HOURS',
    'PVC_AWARENESS', 'PVC_SEEN', 'PVC_FREQ_3X',
    'AWD_KNOWLEDGE', 'AWD_MAX_BOUNDARY', 'AWD_MIN_BOUNDARY',
}

# Create village-cycle cluster variable (done once before the outcome loop)
if USE_VILLAGE_CYCLE_CLUSTERING:
    df['cluster_var'] = df['village_id'].astype(str) + '_' + df['cycle'].astype(str)
    cluster_name = 'village × cycle'
else:
    df['cluster_var'] = df['village_id']
    cluster_name = 'village'
print(f"Clustering level: {cluster_name}")

# Apply subgroup filter once before the outcome loop
if USE_SUBGROUP_FILTER:
    subgroups_to_include = []
    if INCLUDE_COMPLIED:
        subgroups_to_include.append('complied')
    if INCLUDE_NONCOMPLIED:
        subgroups_to_include.append('non_complied')
    if INCLUDE_UNASSIGNED:
        subgroups_to_include.append('unassigned')
    if subgroups_to_include:
        print(f"\n{'='*70}")
        print("SUBGROUP FILTERING ENABLED")
        print(f"{'='*70}")
        print(f"Including subgroups: {subgroups_to_include}")
        print(f"Observations before filter: {len(df)}")
        df = df[df['subgroup'].isin(subgroups_to_include)]
        print(f"Observations after filter: {len(df)}")
        print(f"{'='*70}")
    else:
        print("\n⚠ WARNING: Subgroup filter enabled but no subgroups selected!")
        print("All data will be excluded. Turn off USE_SUBGROUP_FILTER or select subgroups.")
        exit()

# Save pre-cycle-filter snapshot — the outcome loop resets df from this each iteration
df_prefilter = df.copy()

# ============================================================================
# LOAD BALANCE TABLE DATA (if in balance mode)
# ============================================================================

# For FARM_QUALIFICATION: per-outcome results are accumulated here, keyed by outcome name
# Each entry: {'summary_table': df, 'results': dict_of_models, 'outcome_name': str}
all_outcomes_collected = []

balance_data = {}
most_common_variety = None   # set inside balance loading block
most_common_pump    = None   # set inside balance loading block
top_varieties = []
reference_variety = None

if OUTCOME_TYPE == 'BALANCE_TABLE':
    print("\n" + "="*70)
    print("LOADING BALANCE TABLE DATA")
    print("="*70)
    
    # Farm size - already loaded if using raw data
    if RUN_BALANCE_FARM_SIZE and USE_RAW_DATA:
        print("  ✓ Farm size loaded from raw data")
        balance_data['farm_size'] = df[['farm_id', 'cycle', 'farm_size']].copy()
    elif RUN_BALANCE_FARM_SIZE and not USE_RAW_DATA:
        # Need to load from raw data tab
        raw_url = f'{BASE_URL}/edit?gid={RAW_DATA_GID}#gid={RAW_DATA_GID}'
        raw_csv = raw_url.replace('/edit?gid=', '/export?format=csv&gid=')
        df_raw_temp = pd.read_csv(raw_csv)
        df_farm_size = pd.DataFrame({
            'farm_id': df_raw_temp.iloc[:, RAW_COL_FARM_ID],
            'cycle': df_raw_temp.iloc[:, RAW_COL_CYCLE],
            'farm_size': pd.to_numeric(df_raw_temp.iloc[:, RAW_COL_FARM_SIZE], errors='coerce')
        })
        df = df.merge(df_farm_size, on=['farm_id', 'cycle'], how='left')
        balance_data['farm_size'] = df[['farm_id', 'cycle', 'farm_size']].copy()
        print("  ✓ Farm size loaded")
    
    # Variety
    if RUN_BALANCE_VARIETY:
        # Get all variety columns (4 non-basmati + 1 basmati)
        _all_var_col_idxs = [COL_VARIETY_1, COL_VARIETY_2, COL_VARIETY_3, COL_VARIETY_4, COL_BASMATI_VARIETY]
        variety_cols = [df.iloc[:, c] for c in _all_var_col_idxs]

        # Stack all varieties and find most common
        all_varieties = pd.concat([v.astype(str).str.strip().str.lower() for v in variety_cols])
        all_varieties = all_varieties[~all_varieties.isin(['unknown', 'other', 'nan', ''])]
        most_common_variety = all_varieties.value_counts().index[0] if len(all_varieties) > 0 else None

        # For each farm, check if ANY of their varieties (non-basmati or basmati) match the most common
        df['has_common_variety'] = 0
        for col_idx in _all_var_col_idxs:
            variety_match = df.iloc[:, col_idx].astype(str).str.strip().str.lower() == most_common_variety
            df['has_common_variety'] = df['has_common_variety'] | variety_match.astype(int)
        
        balance_data['variety'] = df[['farm_id', 'cycle', 'has_common_variety']].copy()
        print(f"  ✓ Variety loaded (most common: {most_common_variety})")
    
    # Age
    if RUN_BALANCE_AGE:
        df['age'] = pd.to_numeric(df.iloc[:, COL_FARMER_AGE], errors='coerce')
        balance_data['age'] = df[['farm_id', 'cycle', 'age']].copy()
        print("  ✓ Age loaded")

    # Soil clay
    if RUN_BALANCE_SOIL_CLAY:
        df['clay_pct'] = pd.to_numeric(df.iloc[:, COL_CLAY_PCT], errors='coerce')
        balance_data['soil_clay'] = df[['farm_id', 'cycle', 'clay_pct']].copy()
        print("  ✓ Soil clay loaded")

    print("="*70)

    # Laser leveling
    if RUN_BALANCE_LASER_LEVEL:
        df['laser_level_years'] = pd.to_numeric(df.iloc[:, COL_LASER_LEVEL], errors='coerce')
        balance_data['laser_level'] = df[['farm_id', 'cycle', 'laser_level_years']].copy()
        print("  ✓ Laser leveling loaded")

    # Seed per acre (kg)
    if RUN_BALANCE_SEED_PER_ACRE:
        df['seed_per_acre'] = pd.to_numeric(df.iloc[:, COL_SEED_PER_ACRE], errors='coerce')
        balance_data['seed_per_acre'] = df[['farm_id', 'cycle', 'seed_per_acre']].copy()
        print("  ✓ Seed per acre loaded")

    # Pump operator (binary: is the most common operator type)
    if RUN_BALANCE_PUMP_OPERATOR:
        pump_vals = df.iloc[:, COL_PUMP_OPERATOR].astype(str).str.strip().str.lower()
        pump_clean = pump_vals[~pump_vals.isin(['nan', ''])]
        most_common_pump = pump_clean.value_counts().index[0] if len(pump_clean) > 0 else None
        df['pump_operator_common'] = (pump_vals == most_common_pump).astype(int)
        df.loc[pump_vals.isin(['nan', '']), 'pump_operator_common'] = np.nan
        balance_data['pump_operator'] = df[['farm_id', 'cycle', 'pump_operator_common']].copy()
        print(f"  ✓ Pump operator loaded (most common: '{most_common_pump}')")

    # Had fungi (yes/no → 1/0)
    if RUN_BALANCE_HAD_FUNGI:
        fungi_raw = df.iloc[:, COL_HAD_FUNGI].astype(str).str.strip().str.lower()
        df['had_fungi'] = fungi_raw.map({'yes': 1, 'no': 0, '1': 1, '0': 0, 'true': 1, 'false': 0})
        balance_data['had_fungi'] = df[['farm_id', 'cycle', 'had_fungi']].copy()
        print("  ✓ Had fungi loaded")

    # Fiji virus presence (yes/no → 1/0)
    if RUN_BALANCE_FIJI_VIRUS:
        fiji_raw = df.iloc[:, COL_FIJI_VIRUS].astype(str).str.strip().str.lower()
        df['fiji_virus'] = fiji_raw.map({'yes': 1, 'no': 0, '1': 1, '0': 0, 'true': 1, 'false': 0})
        balance_data['fiji_virus'] = df[['farm_id', 'cycle', 'fiji_virus']].copy()
        print("  ✓ Fiji virus loaded")

    # Education level (ordinal: 1=no formal, 2=primary, 3=secondary, 4=high school, 5=graduation, 6=master's)
    if RUN_BALANCE_EDUCATION:
        EDUCATION_ORDINAL = {
            'no formal education': 1,
            'primary education (up to class 5)': 2,
            'secondary education (between class 6-10)': 3,
            'high school (between class 11-12)': 4,
            'graduation': 5,
            "master's degree": 6,
        }
        edu_vals = df.iloc[:, COL_EDUCATION_LEVEL].astype(str).str.strip().str.lower()
        df['education_ordinal'] = edu_vals.map(EDUCATION_ORDINAL)  # NaN for unknowns
        n_mapped = df['education_ordinal'].notna().sum()
        n_total = edu_vals.notna().sum()
        balance_data['education'] = df[['farm_id', 'cycle', 'education_ordinal']].copy()
        print(f"  ✓ Education level loaded as ordinal ({n_mapped}/{n_total} rows mapped)")

    # Soil sand percentage
    if RUN_BALANCE_SAND_PCT:
        df['sand_pct'] = pd.to_numeric(df.iloc[:, COL_SAND_PCT], errors='coerce')
        balance_data['sand_pct'] = df[['farm_id', 'cycle', 'sand_pct']].copy()
        print("  ✓ Sand percentage loaded")

    # Borewell depth minus water table (feet)
    if RUN_BALANCE_BOREWELL_DEPTH:
        df['borewell_depth'] = pd.to_numeric(df.iloc[:, COL_AVG_BOREWELL_DEPTH_WATER_TABLE], errors='coerce')
        balance_data['borewell_depth'] = df[['farm_id', 'cycle', 'borewell_depth']].copy()
        print("  ✓ Borewell depth loaded")

    # Avg HP of pump
    if RUN_BALANCE_HP_PUMP:
        df['hp_pump'] = pd.to_numeric(df.iloc[:, COL_AVG_HP_PUMP], errors='coerce')
        balance_data['hp_pump'] = df[['farm_id', 'cycle', 'hp_pump']].copy()
        print("  ✓ HP pump loaded")

    # Avg delivery pipe diameter (mm)
    if RUN_BALANCE_DELIVERY_PIPE:
        df['delivery_pipe_mm'] = pd.to_numeric(df.iloc[:, COL_AVG_DELIVERY_PIPE_MM], errors='coerce')
        balance_data['delivery_pipe'] = df[['farm_id', 'cycle', 'delivery_pipe_mm']].copy()
        print("  ✓ Delivery pipe loaded")

    # Number of readings per cycle (computed from non-null count across reading columns 2–26)
    if RUN_BALANCE_READINGS_PER_CYCLE:
        balance_data['readings_per_cycle'] = df[['farm_id', 'cycle', 'readings_per_cycle']].copy()
        print("  ✓ Readings per cycle computed from reading columns (0–25)")

# For FARM_QUALIFICATION mode, load variety if needed
# Apply cycle filter and outcome remap for the FIRST (or only) active outcome
if OUTCOME_TYPE == 'FARM_QUALIFICATION':
    if OUTCOME_VARIABLE in CYCLE_1_ONLY_OUTCOMES:
        df = df[df['cycle'] == 1]
        print(f"Cycle filter: cycle 1 only (outcome '{OUTCOME_VARIABLE}' is collected once)")
    else:
        df = df[df['cycle'].isin(CYCLES_TO_INCLUDE)]
    _outcome_col, outcome_name = _outcome_map[OUTCOME_VARIABLE]
    df['qualified_pct'] = df[_outcome_col]
    print(f"\nOutcome variable: {outcome_name}")

if OUTCOME_TYPE == 'FARM_QUALIFICATION' and USE_VARIETY_FE:
    print("\nLoading variety from unified table...")
    # Pick first non-null variety across all variety columns (non-basmati first, then basmati)
    _all_var_col_idxs = [COL_VARIETY_1, COL_VARIETY_2, COL_VARIETY_3, COL_VARIETY_4, COL_BASMATI_VARIETY]
    _var_df = pd.DataFrame({c: df.iloc[:, c].astype(str).str.strip().str.lower() for c in _all_var_col_idxs})
    _var_df = _var_df.replace({'nan': None, '': None})
    # None = all variety columns blank → NaN (excluded from regression)
    # has a value but not in top 6 → 'other'
    df['variety'] = _var_df.apply(lambda row: next((v for v in row if v is not None), None), axis=1)

    variety_counts = df[df['variety'].notna()]['variety'].value_counts()
    top_varieties = variety_counts.head(TOP_N_VARIETIES).index.tolist()
    reference_variety = top_varieties[0] if len(top_varieties) > 0 else None

    # Recode anything not in top N as 'other'; keep NaN as NaN
    df['variety'] = df['variety'].apply(lambda v: v if pd.isna(v) or v in top_varieties else 'other')
    
    print(f"  Reference variety: {reference_variety}")
    print(f"  Other varieties with dummies: {[v for v in top_varieties if v != reference_variety]}")


# Keep needed columns based on mode
if OUTCOME_TYPE == 'FARM_QUALIFICATION':
    cols = ['cycle', 'farm_id', 'village_id', 'treatment_group', 'qualified_pct', 'cluster_var']
    if USE_ZONE_FE:
        cols.append('zone')
    if USE_VARIETY_FE:
        cols.append('variety')
    # Add any toggled baseline controls
    for toggle, colname, _ in _fq_numeric_controls:
        if toggle:
            cols.append(colname)
    if FQ_CTRL_PUMP_OPERATOR:
        cols.append('pump_operator_common')
    if FQ_CTRL_HAD_FUNGI:
        cols.append('had_fungi')
    if FQ_CTRL_FIJI_VIRUS:
        cols.append('fiji_virus')
    if FQ_CTRL_EDUCATION:
        cols.append('education_ordinal')
    if FQ_CTRL_READINGS_PER_CYCLE:
        cols.append('readings_per_cycle')
    if FQ_CTRL_SOIL_TEXTURE:
        cols.append('soil_texture_clay')
        cols.append('soil_texture_sand_clay')
elif OUTCOME_TYPE == 'VILLAGE_GROUP':
    cols = ['cycle', 'farm_id', 'village_id', 'treatment_group', 'cluster_var']
elif OUTCOME_TYPE == 'BALANCE_TABLE':
    cols = ['cycle', 'farm_id', 'village_id', 'treatment_group', 'cluster_var']
    if RUN_BALANCE_ZONE:
        cols.append('zone')
    if RUN_BALANCE_FARM_SIZE:
        cols.append('farm_size')
    if RUN_BALANCE_LASER_LEVEL:
        cols.append('laser_level_years')
    if RUN_BALANCE_AGE:
        cols.append('age')
    if RUN_BALANCE_SOIL_CLAY:
        cols.append('clay_pct')
    if RUN_BALANCE_VARIETY:
        cols.append('has_common_variety')
    if RUN_BALANCE_SEED_PER_ACRE:
        cols.append('seed_per_acre')
    if RUN_BALANCE_PUMP_OPERATOR:
        cols.append('pump_operator_common')
    if RUN_BALANCE_HAD_FUNGI:
        cols.append('had_fungi')
    if RUN_BALANCE_FIJI_VIRUS:
        cols.append('fiji_virus')
    if RUN_BALANCE_EDUCATION:
        cols.append('education_ordinal')
    if RUN_BALANCE_SAND_PCT:
        cols.append('sand_pct')
    if RUN_BALANCE_BOREWELL_DEPTH:
        cols.append('borewell_depth')
    if RUN_BALANCE_HP_PUMP:
        cols.append('hp_pump')
    if RUN_BALANCE_DELIVERY_PIPE:
        cols.append('delivery_pipe_mm')
    if RUN_BALANCE_READINGS_PER_CYCLE:
        cols.append('readings_per_cycle')

# DIAGNOSTIC: Check before dropna
print(f"\n{'='*70}")
print("DIAGNOSTIC: Before dropna()")
print(f"{'='*70}")
print(f"df shape before selecting cols: {df.shape}")
print(f"Selecting columns: {cols}")
df_selected = df[cols]
print(f"df shape after selecting cols: {df_selected.shape}")

# Check null counts per column
print(f"\nNull counts per column:")
for col in cols:
    null_count = df_selected[col].isna().sum()
    total = len(df_selected)
    pct = (null_count / total * 100) if total > 0 else 0
    print(f"  {col}: {null_count}/{total} ({pct:.1f}% null)")

print(f"\nRows with at least one null: {df_selected.isna().any(axis=1).sum()}")
print(f"Rows with no nulls: {df_selected.notna().all(axis=1).sum()}")
print(f"{'='*70}\n")

# For balance table, don't drop all nulls - we'll handle per-variable
if OUTCOME_TYPE == 'BALANCE_TABLE':
    df_all = df_selected  # Keep nulls, drop when running each regression
else:
    df_all = df_selected.dropna(subset=['qualified_pct'])  # Drop rows where outcome is missing

print(f"Total valid observations after dropna: {len(df_all)}")
if len(df_all) == 0:
    raise ValueError(
        f"No observations remaining after dropping missing values. "
        f"The outcome variable '{OUTCOME_VARIABLE}' (column 'qualified_pct') "
        f"may have no data in cycles {CYCLES_TO_INCLUDE}. "
        f"Check that the relevant Excel column is populated."
    )
print(f"Farms: {df_all['farm_id'].nunique()}")
print(f"Villages: {df_all['village_id'].nunique()}")

# ============================================================================
# CALCULATE WEIGHTS
# ============================================================================

if USE_VILLAGE_WEIGHTS:
    df_all['obs_per_village'] = df_all.groupby('village_id')['village_id'].transform('count')
    df_all['weight'] = 1 / df_all['obs_per_village']
    print(f"\nWeighting: Village-level")
else:
    df_all['weight'] = 1.0
    print(f"Weighting: Farm-level")

# ============================================================================
# RUN REGRESSIONS
# ============================================================================

results = {}
summary_table = pd.DataFrame()  # placeholder; populated below only when not RUN_SUMMARY_TABLE

if not RUN_SUMMARY_TABLE and OUTCOME_TYPE == 'BALANCE_TABLE':
    print("\n" + "="*70)
    print("RUNNING BALANCE TABLE REGRESSIONS")
    print("Cycle 1 only (one observation per farm), treatment dummies only, no FE")
    print("="*70)
    
    # Filter to cycle 1 (pre-treatment baseline, one observation per farm)
    df_balance = df_all[pd.to_numeric(df_all['cycle'], errors='coerce') == 1].copy()

    # readings_per_cycle varies by cycle — replace cycle-1 value with per-farm mean across all cycles
    if 'readings_per_cycle' in df_balance.columns:
        _rpc_avg = df_all.groupby('farm_id')['readings_per_cycle'].mean()
        df_balance['readings_per_cycle'] = df_balance['farm_id'].map(_rpc_avg)

    print(f"\n{'='*70}")
    print("DIAGNOSTIC: Balance sample after filtering")
    print(f"{'='*70}")
    print(f"df_all shape before cycle filter: {df_all.shape}")
    print(f"df_all cycles: {df_all['cycle'].value_counts().sort_index()}")
    print(f"df_balance shape after cycle != 1 filter: {df_balance.shape}")
    print(f"df_balance columns: {df_balance.columns.tolist()}")
    
    # Check each variable
    if RUN_BALANCE_FARM_SIZE:
        print(f"\nfarm_size: {df_balance['farm_size'].notna().sum()} non-null, range: {df_balance['farm_size'].min():.2f} - {df_balance['farm_size'].max():.2f}")
    if RUN_BALANCE_LASER_LEVEL and 'laser_level_years' in df_balance.columns:
        print(f"laser_level_years: {df_balance['laser_level_years'].notna().sum()} non-null, range: {df_balance['laser_level_years'].min():.2f} - {df_balance['laser_level_years'].max():.2f}")
    if RUN_BALANCE_AGE and 'age' in df_balance.columns:
        print(f"age: {df_balance['age'].notna().sum()} non-null, range: {df_balance['age'].min():.2f} - {df_balance['age'].max():.2f}")
    if RUN_BALANCE_SOIL_CLAY and 'clay_pct' in df_balance.columns:
        print(f"clay_pct: {df_balance['clay_pct'].notna().sum()} non-null, range: {df_balance['clay_pct'].min():.2f} - {df_balance['clay_pct'].max():.2f}")
    if RUN_BALANCE_VARIETY and 'has_common_variety' in df_balance.columns:
        print(f"has_common_variety: {df_balance['has_common_variety'].notna().sum()} non-null, mean: {df_balance['has_common_variety'].mean():.2f}")
    if RUN_BALANCE_SEED_PER_ACRE and 'seed_per_acre' in df_balance.columns:
        print(f"seed_per_acre: {df_balance['seed_per_acre'].notna().sum()} non-null, range: {df_balance['seed_per_acre'].min():.2f} - {df_balance['seed_per_acre'].max():.2f}")
    if RUN_BALANCE_PUMP_OPERATOR and 'pump_operator_common' in df_balance.columns:
        print(f"pump_operator_common: {df_balance['pump_operator_common'].notna().sum()} non-null, mean: {df_balance['pump_operator_common'].mean():.2f}")
    if RUN_BALANCE_HAD_FUNGI and 'had_fungi' in df_balance.columns:
        print(f"had_fungi: {df_balance['had_fungi'].notna().sum()} non-null, mean: {df_balance['had_fungi'].mean():.2f}")
    if RUN_BALANCE_FIJI_VIRUS and 'fiji_virus' in df_balance.columns:
        print(f"fiji_virus: {df_balance['fiji_virus'].notna().sum()} non-null, mean: {df_balance['fiji_virus'].mean():.2f}")
    if RUN_BALANCE_EDUCATION and 'education_ordinal' in df_balance.columns:
        print(f"education_ordinal: {df_balance['education_ordinal'].notna().sum()} non-null, mean: {df_balance['education_ordinal'].mean():.2f}, range: {df_balance['education_ordinal'].min():.0f}–{df_balance['education_ordinal'].max():.0f}")
    if RUN_BALANCE_SAND_PCT and 'sand_pct' in df_balance.columns:
        print(f"sand_pct: {df_balance['sand_pct'].notna().sum()} non-null, range: {df_balance['sand_pct'].min():.2f} - {df_balance['sand_pct'].max():.2f}")
    if RUN_BALANCE_BOREWELL_DEPTH and 'borewell_depth' in df_balance.columns:
        print(f"borewell_depth: {df_balance['borewell_depth'].notna().sum()} non-null, range: {df_balance['borewell_depth'].min():.2f} - {df_balance['borewell_depth'].max():.2f}")
    if RUN_BALANCE_HP_PUMP and 'hp_pump' in df_balance.columns:
        print(f"hp_pump: {df_balance['hp_pump'].notna().sum()} non-null, range: {df_balance['hp_pump'].min():.2f} - {df_balance['hp_pump'].max():.2f}")
    if RUN_BALANCE_DELIVERY_PIPE and 'delivery_pipe_mm' in df_balance.columns:
        print(f"delivery_pipe_mm: {df_balance['delivery_pipe_mm'].notna().sum()} non-null, range: {df_balance['delivery_pipe_mm'].min():.2f} - {df_balance['delivery_pipe_mm'].max():.2f}")
    
    print(f"\nTreatment groups: {df_balance['treatment_group'].value_counts()}")
    print(f"{'='*70}\n")
    
    if len(df_balance) == 0:
        print("ERROR: No observations in df_balance!")
        exit()
    
    print(f"Balance sample: {len(df_balance)} observations")
    print(f"Farms: {df_balance['farm_id'].nunique()}")
    print(f"Villages: {df_balance['village_id'].nunique()}")
    
    _BALANCE_BASE_COLS = ['farm_id', 'village_id', 'treatment_group', 'cluster_var', 'weight']

    # Run regression for each balance variable (each drops its own NAs)
    if RUN_BALANCE_ZONE:
        df_temp = df_balance[_BALANCE_BASE_COLS + ['zone']].dropna()
        X_temp = create_treatment_only_dummies(df_temp)
        y = df_temp['zone'].astype(float)
        model = run_regression(X_temp, y, df_temp, "Zone")
        results['Zone'] = model

    if RUN_BALANCE_FARM_SIZE:
        df_temp = df_balance[_BALANCE_BASE_COLS + ['farm_size']].dropna()
        X_temp = create_treatment_only_dummies(df_temp)
        y = df_temp['farm_size'].astype(float)
        model = run_regression(X_temp, y, df_temp, "Farm Size")
        results['Farm Size'] = model
    
    if RUN_BALANCE_LASER_LEVEL:
        df_temp = df_balance[_BALANCE_BASE_COLS + ['laser_level_years']].dropna()
        X_temp = create_treatment_only_dummies(df_temp)
        y = df_temp['laser_level_years'].astype(float)
        model = run_regression(X_temp, y, df_temp, "Laser Level (years)")
        results['Laser Level (years)'] = model
    
    if RUN_BALANCE_VARIETY:
        df_temp = df_balance[_BALANCE_BASE_COLS + ['has_common_variety']].dropna()
        X_temp = create_treatment_only_dummies(df_temp)
        y = df_temp['has_common_variety'].astype(float)
        model = run_regression(X_temp, y, df_temp, "Has Common Variety")
        results['Has Common Variety'] = model
    
    if RUN_BALANCE_AGE:
        df_temp = df_balance[_BALANCE_BASE_COLS + ['age']].dropna()
        X_temp = create_treatment_only_dummies(df_temp)
        y = df_temp['age'].astype(float)
        model = run_regression(X_temp, y, df_temp, "Farmer Age")
        results['Farmer Age'] = model
    
    if RUN_BALANCE_SOIL_CLAY:
        df_temp = df_balance[_BALANCE_BASE_COLS + ['clay_pct']].dropna()
        X_temp = create_treatment_only_dummies(df_temp)
        y = df_temp['clay_pct'].astype(float)
        model = run_regression(X_temp, y, df_temp, "Soil Clay %")
        results['Soil Clay %'] = model

    if RUN_BALANCE_SEED_PER_ACRE:
        df_temp = df_balance[_BALANCE_BASE_COLS + ['seed_per_acre']].dropna()
        X_temp = create_treatment_only_dummies(df_temp)
        y = df_temp['seed_per_acre'].astype(float)
        model = run_regression(X_temp, y, df_temp, "Seed per Acre (kg)")
        results['Seed per Acre (kg)'] = model

    if RUN_BALANCE_PUMP_OPERATOR:
        df_temp = df_balance[_BALANCE_BASE_COLS + ['pump_operator_common']].dropna()
        X_temp = create_treatment_only_dummies(df_temp)
        y = df_temp['pump_operator_common'].astype(float)
        model = run_regression(X_temp, y, df_temp, "Pump Operator (most common)")
        results['Pump Operator'] = model

    if RUN_BALANCE_HAD_FUNGI:
        df_temp = df_balance[_BALANCE_BASE_COLS + ['had_fungi']].dropna()
        X_temp = create_treatment_only_dummies(df_temp)
        y = df_temp['had_fungi'].astype(float)
        model = run_regression(X_temp, y, df_temp, "Had Fungi (binary)")
        results['Had Fungi'] = model

    if RUN_BALANCE_FIJI_VIRUS:
        df_temp = df_balance[_BALANCE_BASE_COLS + ['fiji_virus']].dropna()
        X_temp = create_treatment_only_dummies(df_temp)
        y = df_temp['fiji_virus'].astype(float)
        model = run_regression(X_temp, y, df_temp, "Fiji Virus (binary)")
        results['Fiji Virus'] = model

    if RUN_BALANCE_EDUCATION:
        df_temp = df_balance[_BALANCE_BASE_COLS + ['education_ordinal']].dropna()
        X_temp = create_treatment_only_dummies(df_temp)
        y = df_temp['education_ordinal'].astype(float)
        model = run_regression(X_temp, y, df_temp, "Education Level (ordinal 1-6)")
        results['Education Level (ordinal)'] = model

    if RUN_BALANCE_SAND_PCT:
        df_temp = df_balance[_BALANCE_BASE_COLS + ['sand_pct']].dropna()
        X_temp = create_treatment_only_dummies(df_temp)
        y = df_temp['sand_pct'].astype(float)
        model = run_regression(X_temp, y, df_temp, "Soil Sand %")
        results['Soil Sand %'] = model

    if RUN_BALANCE_BOREWELL_DEPTH:
        df_temp = df_balance[_BALANCE_BASE_COLS + ['borewell_depth']].dropna()
        X_temp = create_treatment_only_dummies(df_temp)
        y = df_temp['borewell_depth'].astype(float)
        model = run_regression(X_temp, y, df_temp, "Borewell Depth (feet)")
        results['Borewell Depth (feet)'] = model

    if RUN_BALANCE_HP_PUMP:
        df_temp = df_balance[_BALANCE_BASE_COLS + ['hp_pump']].dropna()
        X_temp = create_treatment_only_dummies(df_temp)
        y = df_temp['hp_pump'].astype(float)
        model = run_regression(X_temp, y, df_temp, "Avg HP Pump")
        results['Avg HP Pump'] = model

    if RUN_BALANCE_DELIVERY_PIPE:
        df_temp = df_balance[_BALANCE_BASE_COLS + ['delivery_pipe_mm']].dropna()
        X_temp = create_treatment_only_dummies(df_temp)
        y = df_temp['delivery_pipe_mm'].astype(float)
        model = run_regression(X_temp, y, df_temp, "Delivery Pipe (mm)")
        results['Delivery Pipe (mm)'] = model

    if RUN_BALANCE_READINGS_PER_CYCLE:
        df_temp = df_balance[_BALANCE_BASE_COLS + ['readings_per_cycle']].dropna()
        X_temp = create_treatment_only_dummies(df_temp)
        y = df_temp['readings_per_cycle'].astype(float)
        model = run_regression(X_temp, y, df_temp, "Readings per Cycle")
        results['Readings per Cycle'] = model

elif not RUN_SUMMARY_TABLE and OUTCOME_TYPE == 'VILLAGE_GROUP':
    print("\n" + "="*70)
    print("RUNNING VILLAGE-LEVEL REGRESSION")
    print("Equation: Ȳ_v = α + δ·VillageGroup_v + ε_v")
    print("VillageGroup = 1 if treatment village, 0 if control/training village")
    print("="*70)

    # Compute farm-level avg_yield from raw yield columns
    _vg_yield_df = df_raw.iloc[:, [COL_YIELD_1, COL_YIELD_2, COL_YIELD_3, COL_YIELD_4]].apply(pd.to_numeric, errors='coerce')
    df_vg = df_raw.copy()
    df_vg['avg_yield']       = _vg_yield_df.mean(axis=1)
    df_vg['village_id']      = df_raw.iloc[:, COL_VILLAGE_ID]
    df_vg['treatment_group'] = df_raw.iloc[:, COL_AWD_GROUP].astype(str).str.strip().str.lower()

    # Aggregate to village level: mean yield and dominant treatment group
    df_village = (
        df_vg.groupby('village_id')
        .agg(
            village_yield   = ('avg_yield',       'mean'),
            treatment_group = ('treatment_group',  lambda x: x.mode()[0]),
        )
        .dropna(subset=['village_yield'])
        .reset_index()
    )

    # Binary village group: 1 = treatment village, 0 = control or training village
    df_village['village_treatment'] = (df_village['treatment_group'] == 'treatment').astype(float)

    n_villages    = len(df_village)
    n_treat_vil   = df_village['village_treatment'].sum()
    n_control_vil = n_villages - n_treat_vil
    print(f"\nVillages: {n_villages} total  ({int(n_treat_vil)} treatment,  {int(n_control_vil)} control/training)")
    print(f"Control/training village mean yield: {df_village.loc[df_village['village_treatment']==0,'village_yield'].mean():.2f}")
    print(f"Treatment village mean yield:        {df_village.loc[df_village['village_treatment']==1,'village_yield'].mean():.2f}")

    # OLS: Ȳ_v = α + δ·VillageGroup_v + ε_v  (HC3 robust SE — no clustering at village level)
    import statsmodels.api as sm
    X_vg = sm.add_constant(df_village[['village_treatment']].astype(float))
    y_vg = df_village['village_yield'].astype(float)
    _vg_model = sm.OLS(y_vg, X_vg).fit(cov_type='HC3')
    print("\n" + _vg_model.summary().tables[1].as_text())

    # Store for summary table
    results['Village Group'] = _vg_model

elif not RUN_SUMMARY_TABLE and OUTCOME_TYPE == 'FARM_QUALIFICATION':
    # SPECIFICATION TABLE MODE (cumulative FE)
    if RUN_SPECIFICATION_TABLE:
        print("\n" + "="*70)
        print("SPECIFICATION TABLE MODE: Testing cumulative fixed effects")
        print("="*70)
        
        df_pooled = df_all[df_all['cycle'] != 1].copy()
        
        # Specification 1: No FE
        print("\nSpec 1: No fixed effects")
        USE_CYCLE_FE_orig = USE_CYCLE_FE
        USE_ZONE_FE_orig = USE_ZONE_FE
        USE_VARIETY_FE_orig = USE_VARIETY_FE
        
        USE_CYCLE_FE = False
        USE_ZONE_FE = False
        USE_VARIETY_FE = False
        X, y = create_dummies(df_pooled, include_cycle_fe=False)
        model1 = run_regression(X, y, df_pooled, "SPEC 1: No FE")
        results['(1) No FE'] = model1
        
        # Specification 2: + Cycle FE
        print("\nSpec 2: + Cycle FE")
        USE_CYCLE_FE = True
        USE_ZONE_FE = False
        USE_VARIETY_FE = False
        X, y = create_dummies(df_pooled, include_cycle_fe=True)
        model2 = run_regression(X, y, df_pooled, "SPEC 2: + Cycle FE")
        results['(2) + Cycle FE'] = model2
        
        # Specification 3: + Cycle + Zone FE
        print("\nSpec 3: + Cycle + Zone FE")
        USE_CYCLE_FE = True
        USE_ZONE_FE = True
        USE_VARIETY_FE = False
        X, y = create_dummies(df_pooled, include_cycle_fe=True)
        model3 = run_regression(X, y, df_pooled, "SPEC 3: + Cycle + Zone FE")
        results['(3) + Zone FE'] = model3
        
        # Specification 4: + Cycle + Zone + Variety FE
        print("\nSpec 4: + Cycle + Zone + Variety FE")
        USE_CYCLE_FE = True
        USE_ZONE_FE = True
        USE_VARIETY_FE = True
        X, y = create_dummies(df_pooled, include_cycle_fe=True)
        model4 = run_regression(X, y, df_pooled, "SPEC 4: + Cycle + Zone + Variety FE")
        results['(4) + Variety FE'] = model4
        
        # Restore original settings
        USE_CYCLE_FE = USE_CYCLE_FE_orig
        USE_ZONE_FE = USE_ZONE_FE_orig
        USE_VARIETY_FE = USE_VARIETY_FE_orig

    # NORMAL MODE (individual regressions)
    else:
        # POOLED REGRESSION
        if RUN_POOLED:
            if OUTCOME_TYPE == 'FARM_QUALIFICATION' and OUTCOME_VARIABLE in CYCLE_1_ONLY_OUTCOMES:
                df_pooled = df_all.copy()  # Already filtered to cycle 1; no cycle FE needed
            else:
                df_pooled = df_all[df_all['cycle'] != 1].copy()
            _cycle1_only = OUTCOME_TYPE == 'FARM_QUALIFICATION' and OUTCOME_VARIABLE in CYCLE_1_ONLY_OUTCOMES
            X, y = create_dummies(df_pooled, include_cycle_fe=not _cycle1_only)
            _pooled_label = "POOLED (cycle 1 only)" if _cycle1_only else "POOLED (cycles 2-6)"
            model = run_regression(X, y, df_pooled, _pooled_label)
            results['Pooled'] = model

        # INDIVIDUAL CYCLE REGRESSIONS
        cycle_toggles = {
            1: RUN_CYCLE_1,
            2: RUN_CYCLE_2,
            3: RUN_CYCLE_3,
            4: RUN_CYCLE_4,
            5: RUN_CYCLE_5,
            6: RUN_CYCLE_6
        }

        for cycle_num, should_run in cycle_toggles.items():
            if should_run:
                df_cycle = df_all[df_all['cycle'] == cycle_num].copy()
                X, y = create_dummies(df_cycle, include_cycle_fe=False)
                model = run_regression(X, y, df_cycle, f"CYCLE {cycle_num}")
                results[f'Cycle {cycle_num}'] = model

        # AVERAGE 2-5 REGRESSION
        if RUN_AVG_2_5:
            df_avg = df_all[df_all['cycle'].isin([2, 3, 4, 5])].copy()
            
            # Group by farm and take mean
            agg_cols = {'qualified_pct': 'mean', 'village_id': 'first', 'treatment_group': 'first',
                        'weight': 'first', 'cluster_var': 'first'}
            if USE_VARIETY_FE:
                agg_cols['variety'] = 'first'
            
            df_avg_farm = df_avg.groupby('farm_id').agg(agg_cols).reset_index()
            
            # For average regression, cluster should just be village
            df_avg_farm['cluster_var'] = df_avg_farm['village_id']
            
            X, y = create_dummies(df_avg_farm, include_cycle_fe=False)
            model = run_regression(X, y, df_avg_farm, "AVERAGE CYCLES 2-5")
            results['Avg 2-5'] = model

# ============================================================================
# CREATE SUMMARY / BALANCE TABLE
# ============================================================================

if not RUN_SUMMARY_TABLE:
    print("\n" + "="*70)
    if OUTCOME_TYPE == 'BALANCE_TABLE':
        print("CREATING BALANCE TABLE")
    else:
        print("CREATING SUMMARY TABLE")
    print("="*70)

# ---- BALANCE TABLE: wide format (columns = variables) -----------------------
if not RUN_SUMMARY_TABLE and OUTCOME_TYPE == 'BALANCE_TABLE':
    summary_rows = []
    col_names = ['Variable'] + list(results.keys())

    # --- Build group means table (written to a separate tab) ---
    means_col_names = ['Group'] + list(results.keys())
    ctrl_mean_row  = ['Control']
    treat_mean_row = ['Treatment']
    train_mean_row = ['Training']
    for model in results.values():
        const      = model.params.get('const', np.nan)
        treat_coef = model.params.get('group_treatment', np.nan)
        train_coef = model.params.get('group_training',  np.nan)
        ctrl_mean_row.append(f"{const:.3f}"  if not np.isnan(const) else '—')
        treat_mean_row.append(
            f"{const + treat_coef:.3f}" if not (np.isnan(const) or np.isnan(treat_coef)) else '—')
        train_mean_row.append(
            f"{const + train_coef:.3f}" if not (np.isnan(const) or np.isnan(train_coef)) else '—')
    group_means_table = pd.DataFrame(
        [ctrl_mean_row, treat_mean_row, train_mean_row], columns=means_col_names)

    # --- Coefficient rows ---
    const_row, const_se_row = ['Control (constant)'], ['']
    for model in results.values():
        coef = model.params['const']; se = model.bse['const']; pval = model.pvalues['const']
        const_row.append(f"{coef:.3f}{get_significance_stars(pval)}")
        const_se_row.append(f"({se:.3f})")
    summary_rows.extend([const_row, const_se_row])

    treat_row, treat_se_row = ['Treatment'], ['']
    for model in results.values():
        if 'group_treatment' in model.params.index:
            coef = model.params['group_treatment']; se = model.bse['group_treatment']; pval = model.pvalues['group_treatment']
            treat_row.append(f"{coef:.3f}{get_significance_stars(pval)}"); treat_se_row.append(f"({se:.3f})")
        else:
            treat_row.append('—'); treat_se_row.append('')
    summary_rows.extend([treat_row, treat_se_row])

    train_row, train_se_row = ['Training'], ['']
    for model in results.values():
        if 'group_training' in model.params.index:
            coef = model.params['group_training']; se = model.bse['group_training']; pval = model.pvalues['group_training']
            train_row.append(f"{coef:.3f}{get_significance_stars(pval)}"); train_se_row.append(f"({se:.3f})")
        else:
            train_row.append('—'); train_se_row.append('')
    summary_rows.extend([train_row, train_se_row])

    summary_rows.append([''] * len(col_names))
    n_row = ['N']
    for model in results.values(): n_row.append(int(model.nobs))
    summary_rows.append(n_row)

    r2_row = ['R²']
    for model in results.values(): r2_row.append(f"{model.rsquared:.3f}")
    summary_rows.append(r2_row)

    summary_table = pd.DataFrame(summary_rows, columns=col_names)
    print("\n" + summary_table.to_string(index=False))

# ---- FARM_QUALIFICATION: original wide format --------------------------------
elif not RUN_SUMMARY_TABLE:
    summary_rows = []
    col_names = ['Variable'] + list(results.keys())

    const_row, const_se_row = ['Control (constant)'], ['']
    for model in results.values():
        coef = model.params['const']; se = model.bse['const']; pval = model.pvalues['const']
        const_row.append(f"{coef:.2f}{get_significance_stars(pval)}")
        const_se_row.append(f"({se:.2f})")
    summary_rows.extend([const_row, const_se_row])

    treat_row, treat_se_row = ['Treatment'], ['']
    for model in results.values():
        if 'group_treatment' in model.params.index:
            coef = model.params['group_treatment']; se = model.bse['group_treatment']; pval = model.pvalues['group_treatment']
            treat_row.append(f"{coef:.2f}{get_significance_stars(pval)}"); treat_se_row.append(f"({se:.2f})")
        else:
            treat_row.append('—'); treat_se_row.append('')
    summary_rows.extend([treat_row, treat_se_row])

    train_row, train_se_row = ['Training'], ['']
    for model in results.values():
        if 'group_training' in model.params.index:
            coef = model.params['group_training']; se = model.bse['group_training']; pval = model.pvalues['group_training']
            train_row.append(f"{coef:.2f}{get_significance_stars(pval)}"); train_se_row.append(f"({se:.2f})")
        else:
            train_row.append('—'); train_se_row.append('')
    summary_rows.extend([train_row, train_se_row])

    summary_rows.append([''] * len(col_names))
    n_row = ['N']
    for model in results.values(): n_row.append(int(model.nobs))
    summary_rows.append(n_row)

    ctrl_mean_row = ['Control mean']
    for model in results.values(): ctrl_mean_row.append(f"{get_ctrl_mean(model):.2f}")
    summary_rows.append(ctrl_mean_row)

    r2_row = ['R²']
    for model in results.values(): r2_row.append(f"{model.rsquared:.3f}")
    summary_rows.append(r2_row)

    # Detailed coefficients block below the clean summary
    summary_rows.append([''] * len(col_names))
    summary_rows.append(['--- Detailed Coefficients ---'] + [''] * len(results))
    _skip_params = {'const', 'group_treatment', 'group_training'}
    _first_model_params = list(results.values())[0].params.index
    for _pn in _first_model_params:
        if _pn in _skip_params:
            continue
        _dr = [_pn]; _dsr = ['']
        for model in results.values():
            if _pn in model.params.index:
                _dr.append(f"{model.params[_pn]:.2f}{get_significance_stars(model.pvalues[_pn])}")
                _dsr.append(f"({model.bse[_pn]:.2f})")
            else:
                _dr.append('—'); _dsr.append('')
        summary_rows.append(_dr); summary_rows.append(_dsr)

    summary_table = pd.DataFrame(summary_rows, columns=col_names)
    print("\n" + summary_table.to_string(index=False))

# Collect first outcome's results
if OUTCOME_TYPE == 'FARM_QUALIFICATION' and not RUN_SUMMARY_TABLE:
    all_outcomes_collected.append({
        'outcome_variable': OUTCOME_VARIABLE,
        'outcome_name':     outcome_name,
        'summary_table':    summary_table,
        'results':          results,
    })

# ============================================================================
# ADDITIONAL OUTCOMES LOOP (FARM_QUALIFICATION only)
# Runs for any active outcomes beyond the first one
# ============================================================================

if OUTCOME_TYPE == 'FARM_QUALIFICATION' and not RUN_SUMMARY_TABLE and len(OUTCOME_VARIABLES) > 1:
    for _ov in OUTCOME_VARIABLES[1:]:
        print(f"\n{'='*70}")
        print(f"ADDITIONAL OUTCOME: {_outcome_map[_ov][1]}")
        print(f"{'='*70}")

        # Reset df and apply cycle filter for this outcome
        _df = df_prefilter.copy()
        if _ov in CYCLE_1_ONLY_OUTCOMES:
            _df = _df[_df['cycle'] == 1]
        else:
            _df = _df[_df['cycle'].isin(CYCLES_TO_INCLUDE)]

        # Remap outcome to unified column
        _ov_col, _ov_name = _outcome_map[_ov]
        _df['qualified_pct'] = _df[_ov_col]

        # Variety loading (if enabled)
        _ov_top_varieties = top_varieties
        _ov_ref_variety   = reference_variety
        if USE_VARIETY_FE:
            _ov_var_col_idxs = [COL_VARIETY_1, COL_VARIETY_2, COL_VARIETY_3, COL_VARIETY_4, COL_BASMATI_VARIETY]
            _ov_var_df = pd.DataFrame({c: _df.iloc[:, c].astype(str).str.strip().str.lower() for c in _ov_var_col_idxs})
            _ov_var_df = _ov_var_df.replace({'nan': None, '': None})
            _df['variety'] = _ov_var_df.apply(lambda row: next((v for v in row if v is not None), None), axis=1)
            _ov_vcounts = _df[_df['variety'].notna()]['variety'].value_counts()
            _ov_top_varieties = _ov_vcounts.head(TOP_N_VARIETIES).index.tolist()
            _ov_ref_variety   = _ov_top_varieties[0] if _ov_top_varieties else None
            _df['variety'] = _df['variety'].apply(lambda v: v if pd.isna(v) or v in _ov_top_varieties else 'other')
            # temporarily override globals used by create_dummies
            top_varieties     = _ov_top_varieties
            reference_variety = _ov_ref_variety

        # Column selection (mirrors main code)
        _ov_cols = ['cycle', 'farm_id', 'village_id', 'treatment_group', 'qualified_pct', 'cluster_var']
        if USE_ZONE_FE:    _ov_cols.append('zone')
        if USE_VARIETY_FE: _ov_cols.append('variety')
        for _toggle, _colname, _ in _fq_numeric_controls:
            if _toggle: _ov_cols.append(_colname)
        if FQ_CTRL_PUMP_OPERATOR:     _ov_cols.append('pump_operator_common')
        if FQ_CTRL_HAD_FUNGI:         _ov_cols.append('had_fungi')
        if FQ_CTRL_FIJI_VIRUS:        _ov_cols.append('fiji_virus')
        if FQ_CTRL_EDUCATION:         _ov_cols.append('education_ordinal')
        if FQ_CTRL_READINGS_PER_CYCLE: _ov_cols.append('readings_per_cycle')
        if FQ_CTRL_SOIL_TEXTURE:
            _ov_cols.append('soil_texture_clay')
            _ov_cols.append('soil_texture_sand_clay')

        _ov_sel = _df[_ov_cols]
        print(f"\nNull counts per column:")
        for _c in _ov_cols:
            _nc = _ov_sel[_c].isna().sum()
            _tot = len(_ov_sel)
            print(f"  {_c}: {_nc}/{_tot} ({_nc/_tot*100:.1f}% null)" if _tot > 0 else f"  {_c}: —")
        print(f"\nRows with at least one null: {_ov_sel.isna().any(axis=1).sum()}")
        print(f"Rows with no nulls: {_ov_sel.notna().all(axis=1).sum()}")

        _ov_all = _ov_sel.dropna(subset=['qualified_pct']).copy()
        if len(_ov_all) == 0:
            print(f"  ⚠ No observations for outcome '{_ov}' — skipping.")
            continue
        _ov_all['weight'] = 1.0
        print(f"  N after dropna: {len(_ov_all)}  Farms: {_ov_all['farm_id'].nunique()}")

        # Run regressions
        _ov_results = {}
        if RUN_POOLED:
            _ov_pooled = _ov_all.copy() if _ov in CYCLE_1_ONLY_OUTCOMES else _ov_all[_ov_all['cycle'] != 1].copy()
            _ov_X, _ov_y = create_dummies(_ov_pooled, include_cycle_fe=(_ov not in CYCLE_1_ONLY_OUTCOMES))
            _ov_label = "POOLED (cycle 1 only)" if _ov in CYCLE_1_ONLY_OUTCOMES else "POOLED (cycles 2-6)"
            _ov_results['Pooled'] = run_regression(_ov_X, _ov_y, _ov_pooled, _ov_label)
        _ov_cycle_toggles = {1: RUN_CYCLE_1, 2: RUN_CYCLE_2, 3: RUN_CYCLE_3,
                             4: RUN_CYCLE_4, 5: RUN_CYCLE_5, 6: RUN_CYCLE_6}
        for _cn, _ct in _ov_cycle_toggles.items():
            if _ct:
                _ov_cyc = _ov_all[_ov_all['cycle'] == _cn].copy()
                _ov_X, _ov_y = create_dummies(_ov_cyc, include_cycle_fe=False)
                _ov_results[f'Cycle {_cn}'] = run_regression(_ov_X, _ov_y, _ov_cyc, f"CYCLE {_cn}")

        if not _ov_results:
            print(f"  ⚠ No regressions enabled for outcome '{_ov}' — skipping.")
            continue

        # Build summary table for this outcome — same format as first outcome:
        # top block: Control constant / Treatment / Training / N / Control mean / R²
        # then full detailed coefficients below
        _ov_col_names = ['Variable'] + list(_ov_results.keys())
        _ov_rows = []

        def _ov_coef_se(param):
            row, se_row = [param], ['']
            for _m in _ov_results.values():
                if param in _m.params.index:
                    row.append(f"{_m.params[param]:.2f}{get_significance_stars(_m.pvalues[param])}")
                    se_row.append(f"({_m.bse[param]:.2f})")
                else:
                    row.append('—'); se_row.append('')
            return row, se_row

        # Clean top block
        _cr, _csr = _ov_coef_se('const')
        _cr[0] = 'Control (constant)'
        _ov_rows.extend([_cr, _csr])
        _tr, _tsr = _ov_coef_se('group_treatment')
        _tr[0] = 'Treatment'
        _ov_rows.extend([_tr, _tsr])
        _trr, _trsr = _ov_coef_se('group_training')
        _trr[0] = 'Training'
        _ov_rows.extend([_trr, _trsr])
        _ov_rows.append([''] * len(_ov_col_names))
        _n_row = ['N']; [_n_row.append(int(_m.nobs)) for _m in _ov_results.values()]
        _ov_rows.append(_n_row)
        _cm_row = ['Control mean']; [_cm_row.append(f"{get_ctrl_mean(_m):.2f}") for _m in _ov_results.values()]
        _ov_rows.append(_cm_row)
        _r2_row = ['R²']; [_r2_row.append(f"{_m.rsquared:.3f}") for _m in _ov_results.values()]
        _ov_rows.append(_r2_row)

        # Detailed coefficients block below
        _ov_rows.append([''] * len(_ov_col_names))
        _ov_rows.append(['--- Detailed Coefficients ---'] + [''] * len(_ov_results))
        _skip = {'const', 'group_treatment', 'group_training'}
        _ov_param_names = list(list(_ov_results.values())[0].params.index)
        for _pn in _ov_param_names:
            if _pn in _skip:
                continue
            _dr, _dsr = _ov_coef_se(_pn)
            _ov_rows.append(_dr); _ov_rows.append(_dsr)
        _ov_summary = pd.DataFrame(_ov_rows, columns=_ov_col_names)
        print("\n" + _ov_summary.to_string(index=False))

        all_outcomes_collected.append({
            'outcome_variable': _ov,
            'outcome_name':     _ov_name,
            'summary_table':    _ov_summary,
            'results':          _ov_results,
        })

    # Restore globals used by create_dummies
    top_varieties     = all_outcomes_collected[0]['results'] and top_varieties
    reference_variety = reference_variety

if not RUN_SUMMARY_TABLE:
    print("\n" + "="*60)
    print("*** p<0.01, ** p<0.05, * p<0.10")
    print("="*60)

# ============================================================================
# BUILD CATEGORY DISTRIBUTION TABLES (balance table mode only)
# ============================================================================

def build_cat_dist(cat_series, group_series, label='Category', sort_by_total=True):
    """Cross-tab of a categorical series vs treatment groups."""
    cats   = cat_series.astype(str).str.strip().str.lower()
    groups = sorted(group_series.dropna().unique())
    valid  = ~cats.isin(['nan', ''])
    unique_cats = cats[valid].value_counts().index.tolist()  # sorted by frequency

    rows = []
    for cat in unique_cats:
        row = {label: cat}
        total_n = 0
        for g in groups:
            mask = (group_series == g) & valid
            n_g   = mask.sum()
            n_has = ((cats == cat) & mask).sum()
            total_n += n_has
            row[f'{g} N']   = int(n_has)
            row[f'{g} %']   = f"{n_has/n_g*100:.1f}%" if n_g > 0 else '—'
        row['Total N'] = int(total_n)
        row['Total %'] = f"{total_n/valid.sum()*100:.1f}%" if valid.sum() > 0 else '—'
        rows.append(row)

    df_dist = pd.DataFrame(rows)
    return df_dist

variety_dist_df    = None
pump_dist_df       = None
education_dist_df  = None

if not RUN_SUMMARY_TABLE and OUTCOME_TYPE == 'BALANCE_TABLE':
    # Use cycle-1 data from the full df (all columns still accessible)
    df_c1 = df[pd.to_numeric(df['cycle'], errors='coerce') == 1].copy()
    grp_c1 = df_c1['treatment_group']

    # ---- Variety distribution -----------------------------------------------
    if RUN_BALANCE_VARIETY:
        # Each farm can have up to 4 varieties; build one row per farm listing all
        variety_entries = []
        for _, row in df_c1.iterrows():
            farm_varieties = set()
            for col_idx in [COL_VARIETY_1, COL_VARIETY_2, COL_VARIETY_3, COL_VARIETY_4, COL_BASMATI_VARIETY]:
                v = str(row.iloc[col_idx]).strip().lower()
                if v not in ('nan', ''):
                    farm_varieties.add(v)
            for v in farm_varieties:
                variety_entries.append({'variety': v, 'treatment_group': row['treatment_group']})
        df_variety_long = pd.DataFrame(variety_entries)
        if not df_variety_long.empty:
            variety_dist_df = build_cat_dist(df_variety_long['variety'],
                                             df_variety_long['treatment_group'],
                                             label='Variety')
            # Mark the reference variety used in regressions
            variety_dist_df.insert(1, 'Is Reference', '')
            variety_dist_df.loc[variety_dist_df['Variety'] == most_common_variety, 'Is Reference'] = '← reference'
            print(f"\nVariety distribution built ({len(variety_dist_df)} varieties). Reference: {most_common_variety}")

    # ---- Pump operator distribution -----------------------------------------
    if RUN_BALANCE_PUMP_OPERATOR:
        pump_dist_df = build_cat_dist(df_c1.iloc[:, COL_PUMP_OPERATOR],
                                      grp_c1, label='Pump Operator')
        pump_dist_df.insert(1, 'Is Reference', '')
        pump_dist_df.loc[0, 'Is Reference'] = '← most common (used as binary)'
        print(f"\nPump operator distribution built ({len(pump_dist_df)} categories). Most common: {most_common_pump}")

    # ---- Education distribution ----------------------------------------------
    if RUN_BALANCE_EDUCATION:
        edu_order = {
            'no formal education': 1,
            'primary education (up to class 5)': 2,
            'secondary education (between class 6-10)': 3,
            'high school (between class 11-12)': 4,
            'graduation': 5,
            "master's degree": 6,
        }
        edu_dist_df = build_cat_dist(df_c1.iloc[:, COL_EDUCATION_LEVEL],
                                     grp_c1, label='Education Level',
                                     sort_by_total=False)
        # Reorder by ordinal if possible
        def edu_sort_key(cat):
            return edu_order.get(cat.strip().lower(), 99)
        edu_dist_df['_sort'] = edu_dist_df['Education Level'].apply(edu_sort_key)
        edu_dist_df = edu_dist_df.sort_values('_sort').drop(columns='_sort').reset_index(drop=True)
        edu_dist_df.insert(1, 'Ordinal', edu_dist_df['Education Level'].apply(
            lambda x: edu_order.get(x.strip().lower(), '?')))
        education_dist_df = edu_dist_df
        print(f"\nEducation distribution built ({len(education_dist_df)} levels).")

# ============================================================================
# SUMMARY TABLE (water level per cycle, irrigation hours, yield by group)
# ============================================================================

outcome_summary_df = None   # written to Excel only if RUN_SUMMARY_TABLE

if RUN_SUMMARY_TABLE:
    print("\n" + "="*70)
    print("SUMMARY TABLE")
    print("="*70)

    # Build fresh from raw data so this is independent of regression mode
    df_sum = df_raw.copy()
    df_sum['cycle']           = pd.to_numeric(df_sum.iloc[:, COL_CYCLE], errors='coerce')
    df_sum['treatment_group'] = df_sum.iloc[:, COL_AWD_GROUP].astype(str).str.strip().str.lower()
    df_sum['subgroup']        = df_sum.iloc[:, COL_AWD_SUBGROUP].astype(str).str.strip().str.lower()

    # Apply same subgroup filter as main analysis
    if USE_SUBGROUP_FILTER:
        _sum_subgroups = [g for g, flag in [
            ('complied',     INCLUDE_COMPLIED),
            ('non_complied', INCLUDE_NONCOMPLIED),
            ('unassigned',   INCLUDE_UNASSIGNED),
        ] if flag]
        if _sum_subgroups:
            df_sum = df_sum[df_sum['subgroup'].isin(_sum_subgroups)]

    # Compute outcome variables
    _ncols = len(df_sum.columns)
    print(f"  Data columns available: {_ncols}")

    _rdf = df_sum.iloc[:, COL_READINGS_START:COL_READINGS_END+1].apply(pd.to_numeric, errors='coerce')
    df_sum['water_level']     = _rdf.mean(axis=1)

    df_sum['irr_hours'] = (
        pd.to_numeric(df_sum.iloc[:, COL_IRRIGATION_HOURS_PER_ACRE], errors='coerce')
        if COL_IRRIGATION_HOURS_PER_ACRE < _ncols else np.nan
    )

    _nb_yield = df_sum.iloc[:, [c for c in [COL_YIELD_1, COL_YIELD_2, COL_YIELD_3, COL_YIELD_4] if c < _ncols]].apply(pd.to_numeric, errors='coerce')
    df_sum['yield_nonbasmati'] = _nb_yield.mean(axis=1) if not _nb_yield.empty else np.nan

    df_sum['yield_basmati'] = (
        pd.to_numeric(df_sum.iloc[:, COL_BASMATI_YIELD], errors='coerce')
        if COL_BASMATI_YIELD < _ncols else np.nan
    )
    if COL_BASMATI_YIELD >= _ncols:
        print(f"  ⚠ COL_BASMATI_YIELD (col {COL_BASMATI_YIELD}) not in data — basmati yield row will show '—'")

    _groups = ['control', 'training', 'treatment']
    _gcols  = ['Control', 'Training', 'Treatment']

    def _sum_cell(vals):
        """Format a series as 'mean (N)' dropping NaN."""
        v = vals.dropna()
        return f"{v.mean():.2f} (N={len(v)})" if len(v) > 0 else '—'

    sum_rows = []

    # --- Water level: one row per cycle ---
    for cyc in range(1, 7):
        df_c = df_sum[df_sum['cycle'] == cyc]
        row  = {'Parameter': f'Water Level Cycle {cyc} (mm)'}
        for g, gc in zip(_groups, _gcols):
            row[gc] = _sum_cell(df_c.loc[df_c['treatment_group'] == g, 'water_level'])
        sum_rows.append(row)

    sum_rows.append({'Parameter': '', 'Control': '', 'Training': '', 'Treatment': ''})  # blank separator

    # --- Irrigation hours and yield: cycle 1 only (season-level values, same across all cycles) ---
    df_c1 = df_sum[df_sum['cycle'] == 1]

    row = {'Parameter': 'Irrigation Hours/Acre'}
    for g, gc in zip(_groups, _gcols):
        row[gc] = _sum_cell(df_c1.loc[df_c1['treatment_group'] == g, 'irr_hours'])
    sum_rows.append(row)

    sum_rows.append({'Parameter': '', 'Control': '', 'Training': '', 'Treatment': ''})  # blank separator

    row = {'Parameter': 'Yield - Non-Basmati (avg kg/acre)'}
    for g, gc in zip(_groups, _gcols):
        row[gc] = _sum_cell(df_c1.loc[df_c1['treatment_group'] == g, 'yield_nonbasmati'])
    sum_rows.append(row)

    row = {'Parameter': 'Yield - Basmati (kg/acre)'}
    for g, gc in zip(_groups, _gcols):
        row[gc] = _sum_cell(df_c1.loc[df_c1['treatment_group'] == g, 'yield_basmati'])
    sum_rows.append(row)

    df_sum['grain_1000_gr'] = (
        pd.to_numeric(df_sum.iloc[:, COL_1000_GRAIN_GR], errors='coerce')
        if COL_1000_GRAIN_GR < _ncols else np.nan
    )
    if COL_1000_GRAIN_GR >= _ncols:
        print(f"  ⚠ COL_1000_GRAIN_GR (col {COL_1000_GRAIN_GR}) not in data — 1000-grain row will show '—'")

    row = {'Parameter': '1000-Grain Weight (g)'}
    _df_c1_grain = df_sum[df_sum['cycle'] == 1]
    for g, gc in zip(_groups, _gcols):
        row[gc] = _sum_cell(_df_c1_grain.loc[_df_c1_grain['treatment_group'] == g, 'grain_1000_gr'])
    sum_rows.append(row)

    outcome_summary_df = pd.DataFrame(sum_rows, columns=['Parameter'] + _gcols)
    print("\n" + outcome_summary_df.to_string(index=False))

# ============================================================================
# EXPORT TO EXCEL
# ============================================================================

output_path = os.path.join(OUTPUT_DIR, OUTPUT_FILENAME)

with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
    # Tab 1: Outcome Summary (water level / hours / yield by group) — first tab for easy access
    if outcome_summary_df is not None:
        outcome_summary_df.to_excel(writer, sheet_name='Outcome Summary', index=False)

    if not RUN_SUMMARY_TABLE:
        if OUTCOME_TYPE == 'BALANCE_TABLE':
            # Balance table: single summary + group means + distributions
            summary_table.to_excel(writer, sheet_name='Balance Table', index=False)
            group_means_table.to_excel(writer, sheet_name='Group Means', index=False)
            if variety_dist_df is not None:
                variety_dist_df.to_excel(writer, sheet_name='Variety Distribution', index=False)
            if pump_dist_df is not None:
                pump_dist_df.to_excel(writer, sheet_name='Pump Operator Distribution', index=False)
            if education_dist_df is not None:
                education_dist_df.to_excel(writer, sheet_name='Education Distribution', index=False)
            # Full OLS tabs
            for name, model in results.items():
                sheet_name = f"OLS_{name.replace(' ', '_').replace(':', '_')}"[:31]
                _idx = reorder_params(model)
                pd.DataFrame({
                    'Variable': _idx, 'Coefficient': list(model.params[_idx]),
                    'Std Error': list(model.bse[_idx]), 't-statistic': list(model.tvalues[_idx]),
                    'p-value': list(model.pvalues[_idx]),
                    'CI_lower': list(model.conf_int().loc[_idx].iloc[:, 0]),
                    'CI_upper': list(model.conf_int().loc[_idx].iloc[:, 1]),
                }).to_excel(writer, sheet_name=sheet_name, index=False)

        elif OUTCOME_TYPE == 'FARM_QUALIFICATION':
            # One "Reg - {outcome}" tab per collected outcome
            for _oc in all_outcomes_collected:
                _tab = f"Reg - {_oc['outcome_variable']}"[:31]
                _oc['summary_table'].to_excel(writer, sheet_name=_tab, index=False)

            # Full OLS detail tabs (prefixed with outcome variable name)
            for _oc in all_outcomes_collected:
                # Build a short but unique prefix from the outcome variable key
                _ov_prefix = _oc['outcome_variable'].replace('QUALIFIED_', 'Q').replace('PIPE_', 'P').replace('IRRIGATION', 'IRR').replace('BOUNDARY', 'BND').replace('AWARENESS', 'AWR').replace('KNOWLEDGE', 'KNW').replace('TRADITIONAL', 'TRAD')[:12]
                for name, model in _oc['results'].items():
                    sheet_name = f"{_ov_prefix}_{name.replace(' ', '_')}"[:31]
                    _idx = reorder_params(model)
                    pd.DataFrame({
                        'Variable': _idx, 'Coefficient': list(model.params[_idx]),
                        'Std Error': list(model.bse[_idx]), 't-statistic': list(model.tvalues[_idx]),
                        'p-value': list(model.pvalues[_idx]),
                        'CI_lower': list(model.conf_int().loc[_idx].iloc[:, 0]),
                        'CI_upper': list(model.conf_int().loc[_idx].iloc[:, 1]),
                    }).to_excel(writer, sheet_name=sheet_name, index=False)

            # Model Statistics tab (all outcomes combined)
            stats_rows = []
            for _oc in all_outcomes_collected:
                for name, model in _oc['results'].items():
                    stats_rows.append({
                        'Outcome':  _oc['outcome_name'],
                        'Regression': name,
                        'N':          int(model.nobs),
                        'R²':         f"{model.rsquared:.4f}",
                        'Adj R²':     f"{model.rsquared_adj:.4f}",
                        'F-stat':     f"{model.fvalue:.2f}",
                        'Prob(F)':    f"{model.f_pvalue:.4f}",
                    })
            pd.DataFrame(stats_rows).to_excel(writer, sheet_name='Model Statistics', index=False)

        else:
            # VILLAGE_GROUP or other modes
            summary_table.to_excel(writer, sheet_name='Regression Table', index=False)

print(f"\n✓ Results exported to: {output_path}")
print("="*70)
if not RUN_SUMMARY_TABLE:
    print(f"\nCompleted {len(results)} regression(s):")
    for name in results.keys():
        print(f"  • {name}")
    print("="*70)
