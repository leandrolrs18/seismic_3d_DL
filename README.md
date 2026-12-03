# Intervalos estratigráficos em sísmica 3D

Projeto de trabalho final em Geofísica: preparar um cubo sísmico F3, construir alvos derivados de horizontes e comparar segmentação 2D e 3D com U-Net e UNETR.

> **Estado do experimento:** pipeline local reproduzível e apresentação prontos. O melhor ensaio longo executado em CPU teve Dice macro de 5,75% e acurácia voxel de 20,64%; ainda não é um modelo de alta acurácia. Os rótulos são intervalos entre horizontes, não as fácies interpretadas do benchmark publicado.

## O que este repositório contém

- ETL e inspeção do volume F3.
- U-Net 2D, U-Net 3D e UNETR 3D em PyTorch.
- Datasets de fatias 2D e cubos 3D, validação espacial por faixa e métricas por classe.
- Configurações JSON para separar hiperparâmetros do código executável.
- Notebook de exploração, resultados e apresentação do experimento.

## Estrutura

```text
configs/       parâmetros dos modelos e experimentos (.json)
data/          dados processados localmente; volumes não são versionados
notebooks/     exploração e fluxo alternativo para Colab
pipelines/     comandos ETL, EDA, treino, avaliação e limite de 40 min
src/           datasets, arquiteturas, treino, perdas e métricas (.py)
outputs/       métricas leves, figuras, relatórios e slides
```

Os JSONs **não contêm os modelos**: são apenas parâmetros. As arquiteturas estão em [`src/models.py`](src/models.py), a leitura e amostragem dos dados em [`src/dataset.py`](src/dataset.py), o treino em [`src/trainer.py`](src/trainer.py), e o comando de treino limitado em [`pipelines/run_40min_best.py`](pipelines/run_40min_best.py).

## Dados

O experimento usa o levantamento **F3 Demo 2023**, disponibilizado pela [TerraNubis](https://terranubis.com/datainfo/F3-Demo-2023). Baixe o arquivo de dados seguindo a licença e instruções da fonte; o ZIP de vários gigabytes não é armazenado neste repositório.

O ETL produz localmente `data/processed/f3_seismic.npy`, `f3_labels.npy`, `f3_horizons_idx.npy` e `f3_metadata.json`. Os arrays `.npy` são ignorados pelo Git por serem grandes. Em particular, o alvo deste projeto divide o volume pelos cinco horizontes disponíveis em seis intervalos cronológicos simplificados.

## Instalação

Requer Python 3.10 ou superior. Em macOS ou Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Prepare o arquivo F3 no local esperado pelo `zip_path` da configuração e extraia os arrays:

```bash
python pipelines/01_extract_f3_data.py
python pipelines/02_eda_inspection.py
```

## Executar o treino local com limite de 40 minutos

```bash
.venv/bin/python pipelines/run_40min_best.py --budget-minutes 40
```

O comando seleciona automaticamente CUDA, Apple MPS ou CPU, reserva tempo para inferência e grava tudo em `outputs/runs/local_40min_unet3d/`. Para reproduzir exatamente o ensaio registrado, os parâmetros usados estão em [`configs/f3_local_40min_unet3d.json`](configs/f3_local_40min_unet3d.json): U-Net 3D, fold espacial 0, 55 épocas, até 240 cubos 32³ por época e validação sobre a faixa completa do fold.

Treino de outros modelos:

```bash
.venv/bin/python pipelines/03_train_pipeline.py --config configs/f3_unet2d.json
.venv/bin/python pipelines/03_train_pipeline.py --config configs/f3_unet3d.json
.venv/bin/python pipelines/03_train_pipeline.py --config configs/f3_unetr3d.json
```

Cada execução usa o arquivo Python como pipeline e o JSON indicado para hiperparâmetros, caminhos e orçamento. Confira `--help` no pipeline para sobrescrever opções pela linha de comando.

## Resultados locais

O ensaio estendido foi feito em CPU, em um único fold espacial. A avaliação cobriu 27.585.900 voxels do bloco de validação.

| Ensaio | Épocas | Amostras de treino por época | Dice macro | Acurácia voxel |
|---|---:|---:|---:|---:|
| U-Net 2D, piloto | 5 | 48 | 17,19% | 23,70% |
| U-Net 3D, piloto | 5 | 48 | 11,23% | 24,22% |
| UNETR 3D, piloto | 5 | 48 | 8,45% | 13,35% |
| U-Net 3D, ensaio de 40 min | 55 | até 240 | 5,75% | 20,64% |

No último ensaio, o Dice por intervalo foi **0,00%, 0,34%, 0,00%, 0,00%, 0,00% e 34,17%**. A previsão se concentrou quase toda no intervalo 6. A perda de treino caiu, mas a generalização espacial piorou em relação ao piloto curto. Portanto, mais épocas não foram suficientes para aumentar a acurácia.

Consulte [`outputs/experimento_local_40min.md`](outputs/experimento_local_40min.md) para o protocolo e as limitações e [`outputs/comparativo_resultados.md`](outputs/comparativo_resultados.md) para a tabela completa. As saídas numéricas estão em `outputs/runs/`; pesos de modelo e dados volumosos ficam apenas na máquina local.

## O que precisa melhorar

1. Conferir a construção e o balanceamento dos rótulos por intervalo.
2. Amostrar cubos de treino para cobrir as seis classes e avaliar loss com pesos por classe.
3. Aumentar o contexto espacial dos cubos e comparar configurações sob o mesmo orçamento.
4. Monitorar métricas de validação por época e repetir em mais de um fold antes de concluir.
5. Se a comparação for com a literatura, usar rótulos de fácies interpretadas equivalentes aos do benchmark.

Estas são ações propostas; ainda não foram testadas no resultado acima.

## Slides

A apresentação editada preserva os 19 slides existentes, atualiza o slide de resultados e acrescenta uma análise das causas prováveis e dos próximos ajustes. O arquivo principal é [`Intervalos estratigráficos em sísmica 3D.pptx`](<Intervalos estratigráficos em sísmica 3D.pptx>).

## GitHub

Dados sísmicos brutos, volumes processados, ambientes virtuais, caches e checkpoints não devem ser enviados ao Git. O `.gitignore` mantém esses arquivos fora do repositório; o README, código, configurações, métricas leves, figuras e apresentação ficam versionáveis.

## Referências

- TerraNubis. [F3 Demo 2023](https://terranubis.com/datainfo/F3-Demo-2023).
- Pham et al. Resultados de referência do dataset F3 conforme resumidos na apresentação-base fornecida para o projeto. A comparação não é direta porque os rótulos locais são derivados de horizontes.
