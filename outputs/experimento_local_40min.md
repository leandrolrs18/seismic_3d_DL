# Treino local limitado a 40 minutos

## Execução

- Modelo: U-Net 3D, 0,63 milhão de parâmetros (largura base 8).
- Ambiente: CPU; CUDA e Apple MPS indisponíveis.
- Protocolo: fold espacial 0, 55 épocas, até 240 cubos 32³ por época, stride 32, aumento por espelhamento e loss Dice + cross-entropy.
- Inferência: faixa completa do fold de validação (27.585.900 voxels).
- Orçamento: o controlador monotônico do script registrou 35,7 minutos, abaixo do limite solicitado de 40 minutos.
- Configuração: `configs/f3_local_40min_unet3d.json`.
- Script: `pipelines/run_40min_best.py`.

## Resultado

| Métrica | Resultado |
|---|---:|
| Dice macro | 5,75% |
| Acurácia voxel | 20,64% |
| Descontinuidade inline | 0,043% |
| Dice intervalo 1 | 0,00% |
| Dice intervalo 2 | 0,34% |
| Dice intervalo 3 | 0,00% |
| Dice intervalo 4 | 0,00% |
| Dice intervalo 5 | 0,00% |
| Dice intervalo 6 | 34,17% |

O modelo quase sempre previu o intervalo 6. Apesar de a perda de treino cair de 1,339 para 0,926, a generalização espacial ficou pior que no piloto U-Net 3D de cinco épocas e 48 cubos (Dice 11,23%, acurácia 24,22%). Mais épocas, por si só, não elevaram a acurácia.

## Limitações

O resultado mede um fold, usa amostragem de até 240 cubos de um total de 3.496 e cubos menores que os 128³ da referência. Além disso, os alvos locais são intervalos derivados de horizontes, não as seis fácies interpretadas usadas pelo benchmark. Portanto, este experimento não demonstra alta acurácia nem é comparável diretamente ao resultado publicado.

Os arquivos de saída ficam em `outputs/runs/local_40min_unet3d/`: `execution_summary.json`, `summary_results.json`, `fold_0/fold_metrics.json`, `fold_0/last_model.pt` e `fold_0/val_sample_slices.npz`.

O relógio de parede do processo reportou saltos nos tempos por época. Por isso, esses campos foram removidos dos históricos salvos e o tempo total foi registrado pelo controlador externo usando `time.monotonic()`. O código `src/trainer.py` também foi ajustado para usar relógio monotônico em execuções futuras.
