# ABCChem 2026 — Risk Inference in Dynamic Chemical Systems

Pipeline computacional modular para modelagem de cascatas de degradação ambiental, predição de ecotoxicidade aguda ($\text{LC}_{50}/\text{EC}_{50}$ 48 h em *Daphnia magna*), quantificação bayesiana de incerteza e exploração visual de grafos de transformação química.

> Trabalho submetido à **ABCChem 2026**: *"Risk inference in dynamic chemical systems: computational modeling of environmental transformations and emerging ecotoxicity"*.

## Arquitetura e Componentes

1. **Engenharia de Dados Offline (`src/abcchem_ecotox/data_engineering/`):**
   - **US EPA ECOTOX:** filtragem configurável de `ecotox_daphnia_magna_LC50_EC50.csv` (48 h, `LC50` e `EC50` rastreados separadamente), padronização física para `conc_mg_L` e `pLC50 = -log10(mol/L)` e relatório estruturado de auditoria.
   - **US EPA CompTox / DSSTox:** streaming de `DSSToxCCDdump.csv` para resolução `CASRN` $\leftrightarrow$ `DTXSID` $\leftrightarrow$ `SMILES`/`QSAR_READY_SMILES`/`InChIKey`/`AVERAGE_MASS` e ingestão do lote piloto `CCD-Batch-Search*.xlsx`.
   - **US EPA CTS (offline):** ingestão de exportações `pchemprop_*.csv` (propriedades físico-químicas de 20 compostos-piloto) e `gentrans*.csv` (rotas e produtos de transformação ambiental).
   - **ECHA:** cruzamento regulatório via `toxval_all_res_toxval_v97_0_ECHA_IUCLID.xlsx`, ingestão de identificadores `EC number` de exportações `Search_results_*.xlsx` (ECHA CHEM) e suporte a extratos aquáticos adicionais.
   - **PubChem e OPERA (offline):** leitura de caches locais do PubChem e datasets físico-químicos do OPERA (`LogP`, `WS`, `HL`, `BP`, `MP`, `VP`).
2. **Motor Determinístico SMARTS/SMIRKS (`src/abcchem_ecotox/transformation/`):**
   - Matriz aquosa superficial (`surface_water`), até 2 gerações de metabólitos, deduplicação por `InChIKey` e poda configurável por probabilidade, limite de nós e massa molar mínima.
   - **631 regras ativas:** `299` `ENVMICRO`, `116` de hidrólise e `184` de oxidação extraídas localmente do BioTransformer (`scripts/extract_biotransformer_rules.py`), somadas a **`32` regras de fotólise direta** extraídas e validadas no RDKit a partir dos arquivos locais do US EPA CTS ([`rules/photolysis/photolysis_rules.json`](rules/photolysis/photolysis_rules.json)).
3. **Modelagem QSAR e Inferência Bayesiana (`src/abcchem_ecotox/models/`):**
   - Comitê comparativo combinando **GNN** (PyTorch Geometric), **DNN** (PyTorch), **Random Forest** e **Gradient Boosting (LightGBM)** com meta-modelo `BayesianRidge`.
   - **Inferência Bayesiana dupla:** modelo Beta-Binomial + propagação Monte Carlo para probabilidade/incerteza das rotas no grafo e quantificação de incerteza epistêmica/aleatória (MC Dropout + variância de ensemble calibrada) para `pLC50` / `LC50`.
4. **Grafos de Transformação e Interface Visual (`src/abcchem_ecotox/graph/`, `app/streamlit_app.py`):**
   - Exportação em JSON e GraphML com atributos físico-químicos, toxicológicos, incerteza e classificação de risco segundo limiares agudos **GHS / US EPA** (`CRITICAL`, `HIGH`, `MODERATE`, `LOW`, `UNDETERMINED`).
   - Painel interativo em **Streamlit + PyVis + Plotly**.

## Resultados da Versão 1 (Benchmark Held-Out, *Daphnia magna* 48 h)

Dataset curado offline: **1.679 compostos únicos** (`6.095` registros: `3.585` `EC50` + `2.510` `LC50`, $n_{\text{test}} = 336$).

| Modelo | RMSE | MAE | $R^2$ | PICP (IC 95%) | MPIW |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Bayesian Ridge (meta) | 1,201 | 0,861 | 0,582 | 0,949 | 4,447 |
| Gradient Boosting (LightGBM) | 1,210 | 0,874 | 0,576 | 0,518 | 1,477 |
| Random Forest | 1,219 | 0,859 | 0,570 | 0,943 | 4,165 |
| Comitê Bayesiano Calibrado | 1,279 | 0,912 | 0,526 | 0,938 | 4,735 |
| DNN (PyTorch + MC Dropout) | 1,397 | 0,991 | 0,435 | 0,619 | 1,941 |
| GNN (PyTorch Geometric + MC Dropout) | 1,701 | 1,299 | 0,163 | 0,420 | 1,807 |

## Instalação e Execução Local (Offline)

1. **Criar ambiente Python:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   pip install -e .
   ```
   Ou via Conda:
   ```bash
   conda env create -f environment.yml
   conda activate abcchem-ecotox
   pip install -e .
   ```

2. **Configurar caminhos locais em `.env`:**
   ```bash
   cp .env.example .env
   ```

3. **Extrair regras locais (BioTransformer e US EPA CTS):**
   ```bash
   python scripts/extract_biotransformer_rules.py
   python scripts/extract_cts_photolysis_rules.py
   ```

4. **Executar ETL offline, treino do comitê e geração dos grafos:**
   ```bash
   python scripts/run_offline_etl.py --include-ec50
   python scripts/run_pipeline.py
   ```

5. **Executar interface visual e testes unitários:**
   ```bash
   streamlit run app/streamlit_app.py
   pytest -v
   ```

## Segurança e Organização de Dados

Dumps de bases externas, arquivos `.env`, ambientes virtuais (`.venv/`), PDFs de literatura, binários de terceiros e artefatos gerados permanecem fora do controle de versão via [`.gitignore`](.gitignore). Consulte [`SECURITY.md`](SECURITY.md) e [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md).
