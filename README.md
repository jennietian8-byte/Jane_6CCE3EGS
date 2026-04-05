# EGS Individual Coursework

This repository contains the code used for my `EGS` individual coursework submission.

## Chosen Case

- Base case: `Case A - Smart Home Energy Management (PV + Battery)`
- Extensions:
  - `EV integration`
  - `Battery degradation`

## Main File

- [caseA_coursework_analysis.py]
This script:

- loads the provided Case A datasets,
- implements the rule-based and optimisation-based dispatch models,
- applies EV charging constraints,
- adds a throughput-based battery degradation cost,
- runs verification checks,
- generates summary tables and figures for the report.

## Input Data

The script uses the coursework dataset files in:

- `Individual CW datasets/caseA_smart_home_30min_summer.csv`
- `Individual CW datasets/caseA_ev_events.csv`

## How To Run

Run:

```bash
python3 caseA_coursework_analysis.py
```

## Outputs

Running the script generates:

- `caseA_coursework_report.md`
- `caseA_outputs/scenario_summary.csv`
- `caseA_outputs/ev_event_summary.csv`
- `caseA_outputs/verification_summary.json`
- figure files in `caseA_outputs/`
