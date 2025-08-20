# Threat Propagation Simulation — Quick Report

**Graph size:** 90 nodes across layers IT/OT/ID  
**Simulation horizon:** 72.0 hours  
**Seeds:** 3

## Scenario KPIs
| Scenario   |   Compromised |   Detected |   Contained |   R_like |   Avg_Dwell_hrs |   Business_Impact |
|:-----------|--------------:|-----------:|------------:|---------:|----------------:|------------------:|
| Baseline   |            45 |         43 |          41 |        1 |            5.86 |            126.2  |
| ZeroTrust  |            13 |         13 |          13 |        1 |            3.56 |             36.19 |

## Outputs
- Network (Baseline): ./tps_outputs/network_baseline.png
- Network (Zero Trust): ./tps_outputs/network_zt.png
- Cascade Curves: ./tps_outputs/cascade.png
- Technique Usage: ./tps_outputs/technique_usage.png
- Layer Flow (Baseline): ./tps_outputs/sankey_baseline.png
- Layer Flow (Zero Trust): ./tps_outputs/sankey_zt.png

## Files
- KPI CSV: ./tps_outputs/tps_summary.csv

**Notes:**  
Risk propagation uses a propagation-net–inspired mapping driven by neighbor influence, 
vulnerability, value, layer symmetry, and edge conductance. Attack progression is simulated 
as a discrete-event process with detection and containment queues. Zero Trust scenario reduces 
cross-segment conductance, strengthens authentication for Valid Accounts, and improves 
detection/containment.
