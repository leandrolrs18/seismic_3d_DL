# Comparativo exploratório — intervalos sísmicos do Bloco F3

> **Leitura cuidadosa:** métricas calculadas em um fold espacial e amostragem limitada, portanto são diagnósticas e não uma estimativa estável de generalização. Os rótulos locais são intervalos derivados de horizontes, não fácies interpretadas.

## 1. Experimentos Locais (Dados Reais F3_Demo_2023.zip)

| Modelo | Parâmetros (M) | Dice Médio (%) | Acurácia Voxel (%) | Descontinuidade Inline (%) | I1 | I2 | I3 | I4 | I5 | I6 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2D_UNet** | 0.21 | **17.19** | 23.70 | 31.677 | 36.6 | 15.6 | 19.3 | 0.0 | 0.0 | 31.6 |
| **3D_UNet** | 0.63 | **11.23** | 24.22 | 2.370 | 0.0 | 30.9 | 1.5 | 0.0 | 0.0 | 35.0 |
| **3D_UNETR** | 4.68 | **8.45** | 13.35 | 6.015 | 0.0 | 0.0 | 7.5 | 16.9 | 0.1 | 26.1 |
| **3D_UNet estendida (55 épocas)** | 0.63 | **5.75** | 20.64 | 0.043 | 0.0 | 0.3 | 0.0 | 0.0 | 0.0 | 34.2 |

### Configuração de cada execução

| Modelo | Épocas | Patches de treino | Recorte avaliado (inline × crossline × tempo) | Folds |
| :--- | ---: | ---: | :---: | :---: |
| 2D_UNet | 5 | 48 | faixa completa | 0 |
| 3D_UNet | 5 | 48 | faixa completa | 0 |
| 3D_UNETR | 5 | 48 | faixa completa | 0 |
| 3D_UNet estendida | 55 | até 240 cubos/época | faixa completa | 0 |

## 2. Referência externa (outro protocolo; não comparar diretamente)

Pham et al. (arXiv:2608.14058, Tabela II-a).

| Modelo (Literatura F3 5-Fold) | Parâmetros (M) | Dice Médio (%) | C1 | C2 | C3 | C4 | C5 | C6 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 3D U-Net (Pham et al., 2026) | 2.51 | **87.69** | 96.67 | 88.02 | 96.40 | 88.09 | 77.07 | 79.06 |
| SegMamba (Pham et al., 2026) | 67.36 | **84.21** | 96.05 | 75.94 | 95.97 | 80.29 | 75.43 | 81.57 |
| UNETR (Pham et al., 2026) | 146.60 | **83.16** | 93.08 | 73.08 | 95.40 | 88.84 | 75.80 | 72.72 |
