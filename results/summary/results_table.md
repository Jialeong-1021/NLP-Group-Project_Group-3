# Belebele Evaluation Results

## Accuracy (%) ± 95% Margin of Error (Chance = 25.0%)

| Config | Description | Malay | English | Chinese | Tamil |
|---|---|---|---|---|---|
| C1 | Model A (Qwen2.5-7B-Instruct) zero-shot baseline | 81.24% ± 2.57% | 91.12% ± 1.87% | 88.09% ± 2.13% | 52.25% ± 3.28% |
| C2 | Model A (Qwen2.5-7B-Instruct) few-shot prompting (5 examples) | 83.37% ± 2.45% | 91.91% ± 1.79% | 89.66% ± 2.00% | 52.47% ± 3.28% |
| C3 | Model B (Qwen2.5-1.5B-Instruct) zero-shot baseline | 55.51% ± 3.26% | 76.74% ± 2.78% | 71.12% ± 2.98% | 35.28% ± 3.14% |
| C4 | Model B (Qwen2.5-1.5B-Instruct) few-shot prompting (5 examples) | 56.74% ± 3.25% | 72.70% ± 2.93% | 71.24% ± 2.97% | 28.65% ± 2.97% |
| C5 | Model B (Qwen2.5-1.5B-Instruct) + English QLoRA adapter, zero-shot | 65.62% ± 3.12% | 82.36% ± 2.50% | 79.10% ± 2.67% | 37.53% ± 3.18% |

## Computational & Invalid-Output Summary

| Config | Language | N | Accuracy (%) | Invalid Rate (%) | Mean Input Tokens | Mean Sec/Q |
|---|---|---:|---:|---:|---:|---:|
| C1 | Malay (zsm_Latn) | 890 | 81.24% | 0.00% | 299.8 | 2.042 |
| C1 | English (eng_Latn) | 890 | 91.12% | 0.00% | 218.0 | 1.485 |
| C1 | Chinese (zho_Hans) | 890 | 88.09% | 0.00% | 227.0 | 1.559 |
| C1 | Tamil (tam_Taml) | 890 | 52.25% | 0.00% | 916.8 | 6.224 |
| C2 | Malay (zsm_Latn) | 890 | 83.37% | 0.00% | 1525.8 | 8.939 |
| C2 | English (eng_Latn) | 890 | 91.91% | 0.00% | 1030.0 | 6.075 |
| C2 | Chinese (zho_Hans) | 890 | 89.66% | 0.00% | 1082.0 | 6.373 |
| C2 | Tamil (tam_Taml) | 890 | 52.47% | 0.00% | 4932.8 | 29.744 |
| C3 | Malay (zsm_Latn) | 890 | 55.51% | 0.00% | 299.8 | 0.488 |
| C3 | English (eng_Latn) | 890 | 76.74% | 0.00% | 218.0 | 0.359 |
| C3 | Chinese (zho_Hans) | 890 | 71.12% | 0.00% | 227.0 | 0.381 |
| C3 | Tamil (tam_Taml) | 890 | 35.28% | 0.00% | 916.8 | 1.555 |
| C4 | Malay (zsm_Latn) | 890 | 56.74% | 0.00% | 1525.8 | 2.110 |
| C4 | English (eng_Latn) | 890 | 72.70% | 0.00% | 1030.0 | 1.425 |
| C4 | Chinese (zho_Hans) | 890 | 71.24% | 0.00% | 1082.0 | 1.501 |
| C4 | Tamil (tam_Taml) | 890 | 28.65% | 0.00% | 4932.8 | 7.179 |
| C5 | Malay (zsm_Latn) | 890 | 65.62% | 0.00% | 299.8 | 0.505 |
| C5 | English (eng_Latn) | 890 | 82.36% | 0.00% | 218.0 | 0.360 |
| C5 | Chinese (zho_Hans) | 890 | 79.10% | 0.00% | 227.0 | 0.382 |
| C5 | Tamil (tam_Taml) | 890 | 37.53% | 0.00% | 916.8 | 1.592 |
