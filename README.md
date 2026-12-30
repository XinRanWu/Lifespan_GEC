# Lifespan_GEC

**Generative effective connectivity reveals selective erosion of competitive interactions in human brain and cognitive aging**

This repository contains the C++17 whole-brain Hopf generative effective connectivity (GEC) modeling engine, population-scale statistical and genetic analysis pipelines, *in silico* perturbation engines (virtual ablation, exact-budget virtual enhancement, four-way dynamical decoupling, and 360-ROI micro-perturbation), and publication figure scripts supporting our UK Biobank brain-aging study ($N = 36,521$ baseline; $N = 2,494$ 2.31-year longitudinal rescans; UK Biobank Application `19542`).

> **Data Governance & Participant Anonymization Notice**
> In strict compliance with the UK Biobank Material Transfer Agreement, **no individual-level UK Biobank data, participant identifiers (`eid`), genotype files, or neuroimaging derivatives are included in this repository**. All subject-level simulation source tables accompanying the manuscript use sequential anonymized identifiers (`Subj_Y001–Subj_Y500`, `Subj_O001–Subj_O200`), and all hardcoded local/HPC paths in scripts have been replaced with portable placeholders (`/path/to/Lifespan_GEC`, `/path/to/UKBiobank`, `/path/to/hpc_home`).

---

## Repository Structure

```text
Lifespan_GEC/
├── environment/                           # Conda & pip environment specifications
│   ├── hopf_env_minimal.yml
│   ├── hopf_env_full.yml
│   └── requirements.txt
├── hopf_engine/                           # Production C++17 + pybind11 Hopf GEC engine
│   ├── README.md
│   └── cpp/
│       ├── hopf_config.hpp                # Core model & optimization parameters (a=-0.02, MAX_C=0.15)
│       ├── hopf_simulation.hpp            # Diffusive Stuart-Landau Euler-Maruyama simulator
│       ├── hopf_optimization.hpp          # Signed (W+/W-) & cooperative-only (W>=0) GEC inversion
│       ├── hopf_python_interface.cpp      # pybind11 bindings
│       └── build_hopf.py                  # Extension build script (requires Eigen3)
├── pipeline/
│   ├── 01_gec_fitting_and_extraction/     # Full-cohort GEC fitting, extraction, fingerprinting, neuromaps, Schaefer-200
│   ├── 02_aging_and_validation/           # Cross-sectional/longitudinal aging, collider-free audit, ground-truth recovery
│   ├── 03_phenome_survival_omics/         # 161-trait phenome, cognition, 9-disease Cox PH, proteomics, non-circular sMRI/dMRI
│   ├── 04_genetics_prs_exposome/          # KING-pruned unrelated GWAS (PLINK 2.0), LDSC, MAGMA, 36 PRS, 128 exposome
│   ├── 05_insilico_perturbations/         # Virtual ablation (Fig. 7), budget_v2 enhancement (Fig. 8), a_eff decoupling, 360-ROI
│   ├── 06_plotting/                       # Main Figures 1–8 and Supplementary Figures 1–15
│   └── anonymize_subject_tables.py        # Subject-level table anonymization & zero-eid verification utility
├── slurm_templates/                       # Sanitized SLURM batch submission templates for HPC clusters
├── LICENSE                                # MIT License
└── .gitignore
```

---

## Core Modeling & Analysis Components

1. **Whole-Brain Hopf GEC Engine (`hopf_engine/cpp/`)**
   - Models $N = 376$ coupled Stuart–Landau oscillators (Glasser-360 cortex + Tian Scale-1 16 subcortical nuclei) driven by SIFT2 Fibre Bundle Capacity (FBC, `Field 31022`) and resting-state fMRI (`Field 31016`, `TR = 0.735 s`, ICA-FIX denoised without global signal regression).
   - Fits both signed competitive–cooperative (`cooperative_only = 0`, $C_{ij} \in \mathbb{R}$) and cooperative-only (`cooperative_only = 1`, $C_{ij} \ge 0$) effective connectivity matrices via empirical static FC and lag-1 FC optimization (`dt = 0.03675 s`, `a = -0.02`, `sigma = 0.001`, `alpha_L1 = 0.0002`, `MAX_C = 0.15`).
   - Adapted from the competitive-interactions Hopf framework of Luppi et al. (*Nature Neuroscience* **29**, 915–933, 2026).

2. **Aging, Longitudinal & Methodological Validity Audits (`pipeline/02_aging_and_validation/`)**
   - Cross-sectional natural cubic spline quantile curves (`compute_fig3_stats.py`) and exact-date 2.31-year longitudinal models (`recompute_longitudinal_and_fig8_audit.py`).
   - Full-cohort collider-free covariate audit (`run_collider_free_sensitivity_audit.py`) removing model-derived (`r_comp`, `sc_max`) and anthropometric (`BMI`, `eTIV`) covariates.
   - Cooperative-only ($W \ge 0$) ground-truth false-negative audit and $-30\%$ known-competitive recovery under HRF/SNR/duration mismatch (`run_siyuan_ground_truth_recovery.py`, `run_review_validity_analysis.py`).

3. **Clinical Survival, Multi-Omics & Genetics (`pipeline/03_phenome_survival_omics/`, `pipeline/04_genetics_prs_exposome/`)**
   - Unified single-predictor and joint `Comp − Coop` Wald Cox PH models across 9 incident diseases (`rebuild_fig4_clean.py`) using official regional UK Biobank inpatient cutoffs (England `2022-10-31`, Scotland `2022-08-31`, Wales `2022-05-31`) plus synchronized `2021-09-30` sensitivity.
   - Leak-free 5-fold cross-validation (`RidgeCV`, `PC1–10 + Array` in common baseline, 2,000 paired bootstraps; `run_review_revisions_part1.py`).
   - KING-pruned (`--king-cutoff 0.0442`) unrelated European GWAS in PLINK 2.0 (`unrelated_gwas/`), LDSC v3.0.1 $h^2 / r_g$, MAGMA v1.10 gene tests, and *APOE* haplotype (`rs429358` / `rs7412`) sensitivity.

4. **Individualized *In Silico* Perturbations & Dynamical Decoupling (`pipeline/05_insilico_perturbations/`)**
   - Weight-matched virtual ablation across 5 perturbation pairs in younger brains (`run_fig7_complete500_clean.py`) with strictly held-out FC brain-age scoring (`run_fig7_heldout_brainage.py`).
   - Exact-budget (`budget_v2`) virtual competitive enhancement across 6 spatial targeting strategies in older brains (`run_fig8_intervention_200.py`, `run_fig8_lifestyle_blk28_siyuan.py`).
   - Four-way diffusive Hopf $a_{\text{eff},i} = a - \sum_j C_{ij}$ decoupling control (`run_hopf_aeff_decoupling_control.py`) separating off-diagonal competitive coupling from local supercritical phase-locking.
   - Exploratory 360-ROI single-node micro-perturbation (`run_roi_pilot100.py`).

---

## Quick Start

### 1. Environment Setup
```bash
conda env create -f environment/hopf_env_minimal.yml
conda activate hopf_gec
pip install -r environment/requirements.txt
```

### 2. Compile the C++17 Hopf Extension
Install [Eigen3](https://eigen.tuxfamily.org/) (`conda install -c conda-forge eigen` or place Eigen headers under `hopf_engine/cpp/Eigen`), then build:
```bash
cd hopf_engine/cpp
python build_hopf.py build_ext --inplace
```

### 3. Configure Paths
Set your local UK Biobank data and output paths in the target pipeline scripts (replacing `/path/to/Lifespan_GEC` and `/path/to/UKBiobank`) before running.

---

## Data Availability & Ethics
This research was conducted using the UK Biobank Resource under **Application Number `19542`** (ethical approval: North West Multi-centre Research Ethics Committee, **REC reference `16/NW/0274`**). UK Biobank data are available to qualified researchers via approved application at https://www.ukbiobank.ac.uk/enable-your-research/apply-for-access.

## License
Code in this repository is released under the [MIT License](LICENSE).
