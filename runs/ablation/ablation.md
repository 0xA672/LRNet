| variant | stage | top1(%) | params | MFLOPs | peak act (KB) | CPU ms | int8 MB |
|---|---|---:|---:|---:|---:|---:|---:|
| A_ce_only | reparam_deploy | 79.69 | 26,554 | 10.323 | 64.0 | 0.291 | 0.0253 |
| B_plus_kd | reparam_deploy | 78.91 | 26,554 | 10.323 | 64.0 | 0.337 | 0.0253 |
| C_plus_ssl | reparam_deploy | 71.09 | 26,554 | 10.323 | 64.0 | 0.387 | 0.0253 |
| D_plus_prune | pruned | 78.91 | 19,342 | 7.522 | 64.0 | 0.355 | 0.0184 |
| E_plus_qat | int8_qat | 82.03 | 19,342 | 7.522 | 64.0 | 0.695 | 0.0184 |
| F_plus_ptq | int8_ptq | 71.88 | 26,554 | 10.323 | 64.0 | 0.711 | 0.0253 |
