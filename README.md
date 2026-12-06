# ABCChem 2026 — Risk Inference in Dynamic Chemical Systems

Pipeline computacional modular para modelagem de cascatas de degradação ambiental, predição de ecotoxicidade aguda ($\text{LC}_{50}/\text{EC}_{50}$ 48 h em *Daphnia magna*), quantificação bayesiana de incerteza e exploração visual de grafos de transformação química.

> Trabalho submetido à **ABCChem 2026**: *"Risk inference in dynamic chemical systems: computational modeling of environmental transformations and emerging ecotoxicity"*.

---

## Galeria Visual de Resultados (Versão 1)

### 1. Desempenho Preditivo e Calibração Bayesiana de Incerteza (Comitê QSAR)

![Benchmark do Comitê QSAR e Calibração Bayesiana](docs/figures/qsar_committee_benchmark.png)

*Comparação real no conjunto de teste held-out ($n_{\text{test}} = 336$, alvo $\text{pLC}_{50}$ em *Daphnia magna* 48 h, 1.679 compostos únicos do US EPA ECOTOX padronizados via DSSTox). **(a)** Métricas de regressão (RMSE, MAE e $R^2$) para Bayesian Ridge (meta), Gradient Boosting (LightGBM), Random Forest, Comitê Bayesiano Calibrado, DNN (MC Dropout) e GNN (MC Dropout). **(b)** Cobertura empírica do intervalo de credibilidade de 95% (PICP) frente ao alvo nominal de 0,95 e largura média do intervalo (MPIW).*

### 2. Escalada de Ecotoxicidade Secundária e Concordância Externa (US EPA T.E.S.T.)

![Escalada de Ecotoxicidade Secundária e Concordância Externa](docs/figures/secondary_toxicity_and_external_concordance.png)

*Avaliação direta da hipótese central do estudo sobre a coorte piloto. **(a)** Comparação pareada entre o composto precursor (G0) e o metabólito de maior toxicidade aguda predita ($\Delta\text{pLC}_{50} = \max\text{pLC}_{50,\text{TP}} - \text{pLC}_{50,\text{G0}}$) nos 18 compostos-piloto com produtos gerados: 8 compostos escalam de classe de risco GHS/EPA após transformação ambiental (destaque para Diclofenac `+1,81`, 2,4-D `+1,51`, Ibuprofen `+1,03`, Carbamazepine `+0,87` e Sulfamethoxazole `+0,81`). **(b)** Concordância externa entre o Comitê Bayesiano Calibrado ($\pm 1\sigma$) e as predições oficiais do US EPA T.E.S.T. 48 h para *Daphnia magna* nos 18 compostos-piloto com valor disponível ($r = 0,925$, $\text{RMSE} = 0,577$, $\text{MAE} = 0,458$, com 17/18 = 94,4% dentro do IC de 95%).*

### 3. Cascatas de Transformação Química e Estruturas 2D (6PPD e Diclofenac)

![Cascatas de Transformação Química — 6PPD e Diclofenac](docs/figures/transformation_cascade_case_studies.png)

*Estudos de caso gerados deterministicamente via regras SMARTS/SMIRKS (631 regras ativas: hidrólise, oxidação, ENVMICRO e 32 regras de fotólise direta validadas no RDKit a partir do US EPA CTS), com estruturas 2D geradas pelo RDKit, predições de $\text{pLC}_{50} \pm \sigma$ / $\text{LC}_{50}$ (mg/L), probabilidade bayesiana acumulada por rota e classificação de risco agudo GHS/EPA. **(a)** Cascata completa de 2 gerações do 6PPD (6 nós, 5 arestas). **(b)** Escalada de risco ecotoxicológico nos produtos de fotólise direta do Diclofenac, passando do precursor `MODERATE` (39,52 mg/L) para metabólitos `HIGH` (1,60–1,91 mg/L) e `CRITICAL` (0,52 mg/L).*

### 4. Panorama da Coorte Piloto (20 Compostos — Perfil de Risco e Vias Ativas)

![Panorama da Coorte Piloto de 20 Compostos](docs/figures/pilot_degradation_risk_overview.png)

*Distribuição do número total de nós (G0 + G1 + G2) e classes de risco agudo aquático (GHS/EPA) para os 20 compostos-piloto selecionados via US EPA CompTox/DSSTox, detalhando o número de arestas por mecanismo ativo (`Photo`, `Hydro`, `Oxid`, `EnvMicro`; total de 106 arestas de fotólise na coorte).*

---

## Resumo Metodológico e Arquitetura

1. **Engenharia de Dados Offline (`src/abcchem_ecotox/data_engineering/`):**
   - **US EPA ECOTOX + DSSTox:** filtragem de *Daphnia magna* 48 h (`LC50` e `EC50` rastreados separadamente), resolução `CASRN` $\leftrightarrow$ `DTXSID`/`SMILES`/`InChIKey`/`AVERAGE_MASS`, padronização física para `conc_mg_L` e `pLC50 = -log10(mol/L)` (**6.095 registros válidos** agregados em **1.679 compostos únicos**).
   - **US EPA CTS (`pchemprop` e `gentrans`):** ingestão de propriedades físico-químicas dos 20 compostos-piloto e extração/validação de rotas de fotólise direta.
   - **ECHA, PubChem e OPERA (offline):** cruzamento de metadados regulatórios (ECHA IUCLID), identificadores `EC number` (ECHA CHEM), cache local do PubChem e descritores físico-químicos do OPERA (`LogP`, `WS`, `HL`, `BP`, `MP`, `VP`).
2. **Motor Determinístico SMARTS/SMIRKS (`src/abcchem_ecotox/transformation/`):**
   - Matriz aquosa superficial (`surface_water`), profundidade máxima de 2 gerações, deduplicação por `InChIKey` e poda configurável por probabilidade, número de nós e massa molar mínima.
   - **631 regras ativas:** `299` `ENVMICRO`, `116` de hidrólise e `184` de oxidação extraídas localmente do BioTransformer, integradas a **`32` regras de fotólise direta** ([`rules/photolysis/photolysis_rules.json`](rules/photolysis/photolysis_rules.json)) com *priors* empíricos derivados do US EPA CTS.
3. **Comitê QSAR e Inferência Bayesiana (`src/abcchem_ecotox/models/`):**
   - Benchmark comparativo entre **GNN** (PyTorch Geometric), **DNN** (PyTorch), **Random Forest**, **Gradient Boosting (LightGBM)**, meta-modelo **Bayesian Ridge** e **Comitê Bayesiano Calibrado**.
   - **Inferência Bayesiana dupla:** modelo Beta-Binomial + propagação Monte Carlo para incerteza de ramificação/rotas no grafo e calibração de variância total (epistêmica + intra-modelo) para $\text{pLC}_{50}/\text{LC}_{50}$.
4. **Grafos de Transformação e Interface Interativa (`src/abcchem_ecotox/graph/`, `app/streamlit_app.py`):**
   - Exportação em JSON e GraphML com atributos físico-químicos, toxicológicos, incerteza e risco segundo limiares agudos **GHS / US EPA** (`CRITICAL` $\le 1$, `HIGH` $\le 10$, `MODERATE` $\le 100$, `LOW` $> 100$ mg/L).
   - Painel interativo em **Streamlit + PyVis + Plotly**.

## Métricas Held-Out da Versão 1 ($n_{\text{test}} = 336$)

| Modelo | RMSE | MAE | $R^2$ | PICP (IC 95%) | MPIW |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Bayesian Ridge (meta) | 1,201 | 0,861 | 0,582 | 0,949 | 4,447 |
| Gradient Boosting (LightGBM) | 1,210 | 0,874 | 0,576 | 0,518 | 1,477 |
| Random Forest | 1,219 | 0,859 | 0,570 | 0,943 | 4,165 |
| Comitê Bayesiano Calibrado | 1,279 | 0,912 | 0,526 | 0,938 | 4,735 |
| DNN (PyTorch + MC Dropout) | 1,397 | 0,991 | 0,435 | 0,619 | 1,941 |
| GNN (PyTorch Geometric + MC Dropout) | 1,701 | 1,299 | 0,163 | 0,420 | 1,807 |

## Estrutura do Repositório

```text
abcchem-ecotox-pipeline/
├── app/
│   └── streamlit_app.py                    (Painel interativo Streamlit + PyVis + Plotly)
├── configs/
│   └── pipeline.yaml                       (Parâmetros do pipeline, poda, modelos e limiares GHS/EPA)
├── docs/
│   ├── ARCHITECTURE_DECISIONS.md           (Decisões arquiteturais da versão 1)
│   ├── DATA_PROVENANCE.md                  (Proveniência e inventário das bases locais)
│   └── figures/                            (Figuras estáticas 300 DPI geradas pelo pipeline)
├── rules/
│   ├── photolysis/photolysis_rules.json    (32 regras SMARTS/SMIRKS de fotólise direta — US EPA CTS)
│   └── README.md
├── scripts/
│   ├── extract_biotransformer_rules.py     (Extração local de hidrólise, oxidação e ENVMICRO)
│   ├── extract_cts_photolysis_rules.py     (Extração e validação RDKit de regras de fotólise do CTS)
│   ├── run_offline_etl.py                  (ETL offline e auditoria de dados)
│   ├── run_pipeline.py                     (Treino do comitê QSAR e geração dos grafos)
│   └── export_figures.py                   (Geração das figuras estáticas em docs/figures/)
├── src/abcchem_ecotox/
│   ├── data_engineering/                   (Leitores ECOTOX, DSSTox, ECHA, PubChem, OPERA, CTS)
│   ├── transformation/                     (Motor determinístico SMARTS/SMIRKS)
│   ├── models/                             (GNN, DNN, RF, GBM, Bayesian UQ e comitê)
│   ├── graph/                              (Construção JSON/GraphML e classificação de risco GHS/EPA)
│   └── evaluation/                         (Métricas de regressão e calibração de incerteza)
├── tests/
│   └── test_offline_pipeline_core.py       (Testes unitários offline)
├── .env.example
├── .gitignore
├── environment.yml
├── pyproject.toml
├── requirements.txt
└── SECURITY.md
```

## Instalação e Execução Local

1. **Criar e ativar o ambiente isolado:**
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

2. **Configurar os caminhos das bases locais em `.env` (não versionado):**
   ```bash
   cp .env.example .env
   ```

3. **Extrair regras locais, executar ETL offline e rodar o pipeline completo:**
   ```bash
   python scripts/extract_biotransformer_rules.py
   python scripts/extract_cts_photolysis_rules.py
   python scripts/run_offline_etl.py --include-ec50
   python scripts/run_pipeline.py
   python scripts/export_figures.py
   ```

4. **Executar a interface visual interativa e os testes automatizados:**
   ```bash
   streamlit run app/streamlit_app.py
   pytest -v
   ```

## Segurança e Organização de Dados

Dumps de bases externas, arquivos `.env`, ambientes virtuais (`.venv/`), PDFs, binários de terceiros e artefatos brutos de `outputs/` permanecem fora do controle de versão via [`.gitignore`](.gitignore). Consulte [`SECURITY.md`](SECURITY.md) e [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md).
