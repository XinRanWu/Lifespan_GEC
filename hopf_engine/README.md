# Hopf Whole-Brain Model with Competitive Interactions

Code to implement Hopf whole-brain models with both cooperative and competitive interactions, as introduced in Luppi et al (2026) "Competitive interactions shape mammalian brain network dynamics and computation" ([Nature Neuroscience]([https://doi.org/10.1101/2024.10.19.619194](https://doi.org/10.1038/s41593-026-02205-3)))

Authors: Andrea I. Luppi, Yonatan Sanz Perl, Jakub Vohryzek, Hana Ali, Pedro A. M. Mediano, Fernando E. Rosas, Filip Milisav, Laura E. Suarez, Silvia Gini, Daniel Gutierrez-Barragan, Yohan Yee, Seán Froudist-Walsh, Alessandro Gozzi, Bratislav Misic, Gustavo Deco, & Morten L. Kringelbach

Code supports both MATLAB and C++ implementations. Includes a MATLAB wrapper for the C++ implementation, and an analysis pipeline to compare results across different implementations. Requires python 3.12 and MATLAB R2024b or later.

## MATLAB Setup Instructions

### Step 1: Environment Setup

1. **Create Conda Environment**
   ```bash
   conda create -n hopf_env python=3.12
   conda activate hopf_env
   ```

2. **Install Python Dependencies**
   ```bash
   pip install -r requirements.txt          # numpy scipy matplotlib mat73
   ```

3. **Install Eigen [optional, is present in repo]**
      
   **Option A: Local installation**
   ```bash
   # Download Eigen headers to cpp/Eigen/
   # Ensure cpp/Eigen/Eigen/Dense exists
   # NOTE: ALREADY INCLUDED IN REPO
   ```

    **Option B: System installation**
   ```bash
   # macOS
   brew install eigen
   
   # Linux
   sudo apt install libeigen3-dev
   ```

### Step 2: Build C++ Extension

1. **Run Build Command**
    ```bash
    # From project root directory
    python build_hopf.py
    ```

    *Expected output:*
    ```
    🚀 Building Hopf C++ Extension
    ✅ Found local Eigen at: cpp/Eigen  # (or system path)
    ✓ Build completed!
    🎉 SUCCESS!
    ```

2. **[OPTIONAL] Test C++ Build**
    ```bash
    # Quick test to verify the module builds and imports correctly
    python -c "import hopf; print('✓ Build successful')"
    ```

### Step 3: Configure MATLAB

1. **Set Python Version in MATLAB**
   ```matlab
   % Find your conda environment path ('which python' in terminal) and set it
   pyversion('/Users/yourname/miniconda3/envs/hopf_env/bin/python')
   
   % Verify it worked
   pyversion
   ```

2. **[OPTIONAL] Test Python-MATLAB Connection**
   ```matlab
    % Test basic functionality
    py.numpy.array([1,2,3])

    % Verify module import
    py.importlib.import_module('hopf')

    % Force reload if needed
    clear classes
    pyversion  % This will show current Python version
    ```

## MATLAB Analysis Pipeline

### Dataset Structure Requirements

Place your datasets under `data/matlab/` with the following structure:

```
data/matlab/
├── dataset1/               # Dataset name (e.g., 'single', 'hcp_10subjects')
│   ├── SC.mat              # Structural connectivity (required)
│   └── FMRI.mat            # BOLD timeseries (required)
├── dataset2/
│   ├── SC.mat
│   └── FMRI.mat
└── dataset3/
    ├── SC.mat
    └── FMRI.mat
```

**Data Format Requirements:**
- **SC.mat**: Contains structural connectivity matrix/matrices
  - Single subject: N×N matrix
  - Multi-subject: Cell array of N×N matrices `{SC1, SC2, ...}`
- **FMRI.mat**: Contains BOLD timeseries data
  - Single subject: N×T matrix (N regions, T timepoints)
  - Multi-subject: Cell array of N×T matrices `{BOLD1, BOLD2, ...}`
- **Compatibility**: SC and FMRI must have same number of subjects and regions

The script can automatically detect whether it's a single-subject or multi-subject dataset based on the structure of `SC.mat` and `FMRI.mat`. If `SC.mat` is a single N×N matrix and `FMRI.mat` is a single N×T matrix, it will treat it as a single-subject dataset. If they are cell arrays, it will treat them as multi-subject datasets, and process them in parallel.

### Implementation Modes

| Mode | Description | Output |
|------|-------------|--------|
| `'cpp'` | C++ implementation only (fast) | Processing results only |
| `'matlab'` | MATLAB implementation only | Processing results only |
| `'both'` | **Both implementations + automated comparison** | Processing results + comparison analysis + visualization |

### Configuration Files

Create EITHER flat OR hierarchical configuration files to customize parameters. If it's flat, then the same parameters will be used for all datasets. If it's hierarchical, then the global parameters will be used for all datasets, and each dataset can override the global parameters with its own parameters.

**Flat Example: `matlab/common/hopf_config.json`**
```json
{
  "sigma": 0.001,
  "max_iterations": 2000,
  "learning_rate_FC": 0.001,
  "learning_rate_FC_tau": 0.0001,
  "matlab_burnin": false,
  "max_C": 0.15,
  "convergence_threshold": 0.0005,
  "tau": 1,
  "alphaL1": 0.0001,
  "max_patience": 0,
  "description": "Optimized parameters, expected FC correlation ~0.7"
}
```

**Hierarchical Example: `matlab/common/hopf_config.json`**
```json
{
  "global": {
    "sigma": 0.001,
    "max_iterations": 2000,
    "learning_rate_FC": 0.001,
    "learning_rate_FC_tau": 0.0001,
    "matlab_burnin": false,
    "max_C": 0.15,
    "convergence_threshold": 0.0005,
    "tau": 1,
    "alphaL1": 0.0001,
    "max_patience": 0,
    "description": "Optimized parameters, expected FC correlation ~0.7"
  },
  "datasets": {
    "single": {
      "a": -0.02,
      "description": "Single subject dataset"
    },
    "gec_3": {
      "a": -0.025,
      "sigma": 0.005,
      "description": "HCP multi-subject dataset"
    }
  }
}
```

**Configuration Hashing:**
In order to ensure we don't re-process the same dataset for the same configuration, and to keep track of different configuration runs, the system automatically creates unique hashes for each configuration. The hash is generated based on all parameters that affect the results, excluding documentation fields (`description` and `implementation`). This allows for efficient result caching and comparison tracking.

### Parallel Processing

The pipeline automatically uses parallel processing for multi-subject datasets:

```matlab
% For single subject datasets: sequential processing
% For multi-subject datasets: automatic parallel pool

% Check parallel pool status
gcp('nocreate')  % See if pool exists

% Manually start parallel pool if needed
parpool  % Uses default number of workers
```

### Output Organization

The pipeline creates a comprehensive organized output structure:

```
outputs/
├── processing/                                                     # Computational results
│   └── {dataset_name}/                                             # Per dataset
│       ├── cpp/                                                    # C++ implementation results
│       │   └── {config_hash}_{config_summary}/                     # Unique config identifier
│       │       ├── subject_001_results.mat                         # Individual subject results
│       │       ├── subject_002_results.mat                         # (for multi-subject datasets)
│       │       ├── ...
│       │       ├── all_subjects_results.mat                        # Aggregated results
│       │       ├── summary_statistics.mat                          # Population statistics
│       │       ├── config_used.json                                # Exact configuration used
│       │       ├── error_log.mat                                   # Failed subjects (if any)
│       │       └── summary_plot.png                                # Multi-subject visualization
│       └── matlab/                                                 # MATLAB implementation results
│           └── {config_hash}_{config_summary}/                     # Same structure as C++
│               └── ... (identical structure)
└── comparisons/                                                    # Implementation comparisons
    └── {dataset_name}/                                             # Per dataset
        └── cpp_{cpp_hash}_matlab_{matlab_hash}/                    # Comparison identifier
            ├── {dataset_name}_implementation_comparison.png        # Single-subject comparison
            ├── {dataset_name}_multi_subject_comparison.png         # Multi-subject comparison
            ├── comparison_config.json                              # Configuration used
            └── comparison_summary.txt                              # Analysis summary
```

### Usage Examples

#### Basic Analysis Workflow

```matlab
% 1. Basic usage, runs C++ analysis on all auto-detected datasets
run_hopf_analysis()

% 2. Run C++ analysis on specific dataset only
run_hopf_analysis('data_root', 'data/matlab/single_subject_only')

% 3. Run MATLAB analysis on all auto-detected datasets
run_hopf_analysis('implementation', 'matlab')

% 4. Run full comparison (C++ vs MATLAB)
run_hopf_analysis('implementation', 'both')

% 5. Check specific dataset results
results = load('outputs/processing/single/cpp/e9634ed0_single_s0.001_i2000/all_subjects_results.mat');

% 6. View comparison results (if 'both' mode was used)
% Check outputs/comparisons/{dataset_name}/ for visualization
```

#### Parameter Optimization

```matlab
% Test different sigma values
sigmas = [0.001, 0.005, 0.01, 0.02];
for i = 1:length(sigmas)
    config = struct('sigma', sigmas(i));
    config_file = sprintf('sigma_%.3f_config.json', sigmas(i));
    hopf_config_utils.save_config_to_file(config, config_file);
    run_hopf_analysis('config_file', config_file);
end

% Compare results across configurations
hopf_results_utils.compare_configs('outputs/processing/{dataset_name}/cpp/');
```

### Resuming and Recovery

The pipeline includes resuming capabilities that automatically detect and continue from where processing was interrupted:

#### Automatic Resume Detection

```matlab
% The pipeline automatically:
% 1. Scans for existing individual subject result files
% 2. Identifies which subjects are missing 
% 3. Processes only the missing subjects
% 4. Regenerates aggregated results including both old and new subjects

run_hopf_analysis('implementation', 'both')  % Will resume automatically
```

#### Resume Behavior

| Scenario | Behavior | Example |
|----------|----------|---------|
| **Complete dataset** | Loads existing results, skips processing | All subjects 1-10 completed |
| **Partial completion** | Resumes from missing subjects | Subjects 1-7 done, processes 8-10 |
| **Mixed datasets** | Handles each dataset independently | Dataset A complete, Dataset B partial |
| **Implementation-specific** | Resumes per implementation | C++ complete, MATLAB partial |
| **Failed subjects** | Skips failed, processes remaining | Subject 5 failed, continues with 6-10 |

#### Force Rerun

```matlab
% Override resume behavior and reprocess everything
run_hopf_analysis('force_rerun', true)

% This will:
% - Delete existing results 
% - Reprocess all subjects from scratch
% - Regenerate all aggregated results and visualizations
```

## Direct Wrapper Usage [NOT NEEDED FOR ANALYSIS PIPELINE]

For fine-grained control, use the wrapper functions directly:

### Basic Usage
```matlab
% Load your data
load('data/matlab/single/SC.mat');           
load('data/matlab/single/FMRI.mat');       

% Use configuration-driven approach
config = hopf_config_utils.load_and_hash_config('hopf_config.json', 'single');

% Competitive mode (default, better performance)
[GEC, FC_corr, FCsim] = fcn_Hopf_CPP_wrapper(FMRI, SC, config, false);

% Cooperative mode (only positive connections)
[GEC, FC_corr, FCsim] = fcn_Hopf_CPP_wrapper(FMRI, SC, config, true);
```

### Custom Configuration
```matlab
% Custom parameters
config = struct();
config.sigma = 0.005;
config.max_iterations = 2000;
config.learning_rate_FC = 0.001;
config.matlab_burnin = true;

[GEC, FC_corr, FCsim] = fcn_Hopf_CPP_wrapper(FMRI, SC, config, false);
```

## Expected Results

### Optimization Results

| Mode | Expected FC Correlation | Runtime | Notes |
|------|------------------------|---------|-------|
| **Cooperative** (`'cooperative_only', true`) | ~0.36 | 60-70s | No negative GEC values |
| **Competitive** (default) | ~0.68 | 80-90s | Positive and negative GEC values |
| **MATLAB Baseline** | Same as above | 30min-2h | Reference comparison |

## File Structure

```
project/
├── matlab/                                                         # MATLAB integration
│   ├── analysis_utils/                                             # Modular analysis utilities
│   │   ├── hopf_analysis_utils.m                                   # Main orchestrator (delegates to specialized utils)
│   │   ├── hopf_config_utils.m                                     # Configuration management and hashing
│   │   ├── hopf_data_utils.m                                       # Dataset discovery and loading
│   │   ├── hopf_processing_utils.m                                 # Core processing logic and parallel handling
│   │   ├── hopf_results_utils.m                                    # Results saving, loading, and summary statistics
│   │   ├── hopf_visualization_utils.m                              # Plotting (single/multi-subject adaptive)
│   │   └── hopf_comparison_utils.m                                 # Implementation comparison and analysis
│   ├── matlab_utils/                                               # MATLAB-specific utilities
│   │   ├── fcn_Hopf_NonLinear_cooperative_competitive.m
│   │   └── fcn_Hopf_simulate_BOLD_from_GEC.m
│   ├── cpp_utils/                                                  # C++ wrapper utilities
│   │   └── fcn_Hopf_CPP_wrapper.m
│   ├── common/                                                     # Shared utilities
│   │   ├── fcn_extract_frequencies.m
│   │   ├── gaussfilt.m
│   │   └── hopf_config.json                                        # Default hierarchical configuration
│   └── run_hopf_analysis.m                                         # Main analysis entry point
├── cpp/                                                            # C++ implementation
│   ├── hopf_config.hpp                                             # Configuration class
│   ├── hopf_optimization.hpp                                       # Optimization implementation
│   ├── hopf_python_interface.cpp                                   # Python interface (needed for MATLAB)
│   ├── hopf_simulation.hpp                                         # Simulation implementation
│   └── Eigen/                                                      # Local Eigen installation (optional)
├── data/                                                           # Test data
│   └── matlab/                                                     # MATLAB analysis data
│       ├── single/
│       │   ├── SC.mat                                              # Single-subject Structural connectivity
│       │   └── FMRI.mat                                            # Single-subject BOLD timeseries
│       └── gec_3/
│           ├── SC.mat                                              # Multi-subject Cell array of Structural connectivity
│           └── FMRI.mat                                            # Multi-subject Cell array of BOLD timeseries
├── outputs/                                                        # Analysis results
│   ├── processing/                                                 # Computational results (organized by dataset/implementation/config)
│   └── comparisons/                                                # Implementation comparisons (organized by dataset/config_pair)
├── build_hopf.py                                                   # Build script
├── requirements.txt                                                # Python dependencies
└── README.md
```

## Maintenance and Testing Status

### Testing Validation

**Test Date**: July 08, 2025  
**Implementations Tested**: C++ and MATLAB  
**Test Environment**: MATLAB R2024b with Python 3.12 integration

The following resuming and recovery scenarios have been thoroughly tested and validated:

| Test Scenario | Status | Description |
|---------------|--------|-------------|
| **Aggregate removal** | ✅ **PASSED** | Deleted `all_subjects_results.mat`, regenerated correctly |
| **Single subject removal** | ✅ **PASSED** | Removed subject 2 from dataset 1, processed and aggregated |
| **Cross-dataset independence** | ✅ **PASSED** | Removed subject 1 from dataset 2, other datasets unaffected |
| **Multi-subject removal** | ✅ **PASSED** | Removed subjects 2 and 3 from dataset 1, processed missing subjects |
| **Implementation-specific resume** | ✅ **PASSED** | Removed C++ results from dataset 1, MATLAB results preserved |
| **Multi-dataset implementation** | ✅ **PASSED** | Removed C++ from dataset 2, other combinations unaffected |
| **Complete implementation removal** | ✅ **PASSED** | Removed C++ from both datasets, processed independently |
| **Comparison regeneration** | ✅ **PASSED** | Removed comparison files, regenerated after processing |

### Performance Benchmarks

| Implementation | Single Subject Runtime | Speedup vs MATLAB |
|----------------|------------------------|-------------------|
| **C++ Cooperative** | ~48.1s | **10.5x faster** |
| **C++ Competitive** | ~62.6s | **8.0x faster** |  
| **MATLAB Cooperative** | ~506.1s | Reference baseline |
| **MATLAB Competitive** | ~499.5s | Reference baseline |

## Troubleshooting

### MATLAB Analysis Pipeline Issues

| Problem | Solution |
|---------|----------|
| **"No valid datasets found"** | Ensure datasets follow the required structure in `data/matlab/` |
| **"Python version not set"** | Run `pyversion('/path/to/hopf_env/bin/python')` |
| **"Module hopf not found"** | Rebuild with `python build_hopf.py`, ensure conda env active |
| **"Python command failed"** | Check `pyversion` points to correct environment |
| **"Data conversion error"** | Ensure SC and FMRI are double precision: `SC = double(SC)` |

### Common Issues

| Problem | Solution |
|---------|----------|
| **"Eigen not found"** | Install: `brew install eigen` (macOS) or `sudo apt install libeigen3-dev` (Linux) |
| **"Could not find SC.mat and FMRI.mat"** | Ensure files are in `data/` directory |
| **"C++ optimization failed"** | Run `python build_hopf.py` to rebuild the module |
| **Build failures** | Ensure conda environment is activated and dependencies installed |

### Performance Issues

| Problem | Cause | Solution |
|---------|-------|----------|
| **Poor FC correlation** | Wrong mode or bad frequencies | Check cooperative vs competitive mode settings |
| **NaN errors or FC=0.0000** | Usually sigma=0.0 without matlab_burnin | Use `sigma > 0` or enable `matlab_burnin` |
| **Optimization stops too early** | MATLAB aggressive mode with noisy data | Try increasing `max_patience` |
| **L1 regularization too strong** | alphaL1 value too high | Use values ≤ 0.01, try 0.001 first |
| **Plots close too fast** | Automatic figure closing | Comment out `close(gcf)` in visualization functions |
