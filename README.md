# ABCChem 2026 — Risk Inference in Dynamic Chemical Systems

Pipeline computacional modular para modelagem de cascatas de degradação ambiental, predição de ecotoxicidade aguda ($\text{LC}_{50}/\text{EC}_{50}$ 48 h em *Daphnia magna*), quantificação bayesiana de incerteza e exploração visual de grafos de transformação química.

> Trabalho submetido à **ABCChem 2026**: *"Risk inference in dynamic chemical systems: computational modeling of environmental transformations and emerging ecotoxicity"*.
>
> **Branch isolada (`feat/nn-training-predictability`):** esta branch estende a linha de base congelada em `main` (tag `v1-baseline`) com treinamento visível por época para **GNN (`GINEConv`)** e **DNN (`PyTorch`)**, divisão livre de vazamento por `InChIKey` (`0` sobreposição treino/validação/teste), **Domínio de Aplicabilidade (AD) quantitativo por Tanimoto** e modo de inferência/previsibilidade em compostos e produtos de transformação.
>
> **Painel HTML Interativo Autocontido (sem precisar de Python/Streamlit):** [`docs/interactive_dashboard.html`](docs/interactive_dashboard.html) — basta baixar/clonar o repositório e abrir o arquivo diretamente em qualquer navegador moderno (100% offline, com gráficos SVG interativos, estruturas 2D RDKit e filtro por coorte `Todas` / `Piloto CompTox` / `Expansão CTS`).

---

## Diferenças desta Branch (`feat/nn-training-predictability`) vs. `main` (`v1-baseline`)

| Aspecto | `main` (`v1-baseline`) | `feat/nn-training-predictability` |
| :--- | :--- | :--- |
| **GNN (PyTorch Geometric)** | `GCNConv` baseline (7 features atômicas, sem atributos de ligação, $R^2 = 0,248$) | **`GINEConv` residual + `LayerNorm`** (19 features atômicas + 6 de ligação + readout físico-químico global + normalização de alvo + `AdamW` + `ReduceLROnPlateau`), alcançando **$R^2 = 0,561$ ($\text{RMSE} = 1,128$)** |
| **Visibilidade do Treinamento** | Loop silencioso de 50 épocas sem histórico salvo | Logs visíveis por época (`train_rmse`, `val_rmse`, `val_r2`, `lr`), restauração do melhor checkpoint (`best_epoch`) e histórico completo em [`outputs/reports/nn_training_predictability_report.json`](outputs/reports/nn_training_predictability_report.json) |
| **Divisão Sem Vazamento** | `train_test_split` aleatório | **`GroupShuffleSplit` por `InChIKey`** (`0` sobreposição entre treino, validação e teste) |
| **Previsibilidade & Domínio de Aplicabilidade (AD)** | Sem avaliação quantitativa de AD por molécula | [`TanimotoApplicabilityDomain`](src/abcchem_ecotox/models/applicability_domain.py) ajustado estritamente no treino (`IN_DOMAIN`, `BORDERLINE`, `OUT_OF_DOMAIN`) + consulta CLI [`scripts/train_nn_predictability.py`](scripts/train_nn_predictability.py) |

### Diagnósticos de Treinamento Neural e Previsibilidade por Domínio de Aplicabilidade

![Convergência de Treinamento GNN e DNN](docs/figures/nn_training_convergence.png)

*Curvas reais de convergência por época no conjunto de treino ($n = 1.178$) e validação ($n = 165$) sem vazamento por `InChIKey`, sobre os `1.681` compostos válidos de *Daphnia magna* 48 h (ECOTOX). **(a)** DNN (`PyTorch + LayerNorm/SiLU`, `best_epoch = 3`). **(b)** GNN (`PyTorch Geometric GINEConv`, `best_epoch = 38`, $R^2_{\text{test}} = 0,561$, superando Random Forest $0,548$ e LightGBM $0,531$ como modelo individual). **(c)** Comparativo held-out ($n_{\text{test}} = 338$) destacando o **Comitê Bayesiano Calibrado** como melhor acurácia geral ($\text{RMSE} = 1,105$, $\text{MAE} = 0,807$, $R^2 = 0,579$, $\text{PICP}_{95\%} = 0,929$).*

![Previsibilidade Held-Out e Domínio de Aplicabilidade](docs/figures/nn_predictability_and_ad.png)

*Avaliação de previsibilidade com quantificação bayesiana de incerteza estratificada por **Domínio de Aplicabilidade (AD)**. **(a)** Predito vs. observado ($\pm 1\sigma$) no teste held-out ($n = 338$), colorido por classe de AD. **(b)** Desempenho estratificado por AD: dentro do domínio (`IN_DOMAIN`, $n = 228$, Tanimoto $\ge 0,40$) o erro cai para **$\text{RMSE} = 1,009$ ($R^2 = 0,665$, $\text{PICP} = 0,939$)**; em `BORDERLINE` ($n = 82$) $\text{RMSE} = 1,293$ ($R^2 = 0,415$); fora do domínio (`OUT_OF_DOMAIN`, $n = 28$, Tanimoto $< 0,25$) os intervalos bayesianos ampliam automaticamente ($\text{MPIW} = 4,974$) preservando cobertura ($\text{PICP} = 0,964$). Na coorte ampliada (326 nós avaliados entre precursores e metabólitos), `79,8%` estão em `IN_DOMAIN`, `17,8%` em `BORDERLINE` e `2,5%` em `OUT_OF_DOMAIN`, todos sinalizados explicitamente junto a compostos sem produtos de transformação (`Bisphenol A`).*

### Execução do Treinamento Visível e Modo de Previsibilidade

```bash
python scripts/train_nn_predictability.py --log-every 10
python scripts/train_nn_predictability.py --predict-smiles "CN1C=NC2=C1C(=O)N(C)C(=O)N2C" --predict-smiles "CC(C)(C1=CC=C(O)C=C1)C1=CC=C(O)C=C1"
python scripts/export_nn_diagnostics.py
```

---

## Galeria Visual de Resultados

### 1. Desempenho Preditivo e Calibração Bayesiana de Incerteza (Comitê QSAR)

![Benchmark do Comitê QSAR e Calibração Bayesiana](docs/figures/qsar_committee_benchmark.png)

*Comparação real no conjunto de teste held-out ($n_{\text{test}} = 340$, alvo $\text{pLC}_{50}$ em *Daphnia magna* 48 h, 1.698 compostos únicos integrados do US EPA ECOTOX CSV + Aquatic-Export XLSX e padronizados via DSSTox). **(a)** Métricas de regressão (RMSE, MAE e $R^2$) para Bayesian Ridge (meta), Gradient Boosting (LightGBM), Random Forest, Comitê Bayesiano Calibrado, DNN (MC Dropout) e GNN (MC Dropout). **(b)** Cobertura empírica do intervalo de credibilidade de 95% (PICP) frente ao alvo nominal de 0,95 e largura média do intervalo (MPIW).*

### 2. Escalada de Ecotoxicidade Secundária e Paridade Externa / Experimental

![Escalada de Ecotoxicidade Secundária e Paridade](docs/figures/secondary_toxicity_and_external_concordance.png)

*Avaliação direta da hipótese central sobre a coorte ampliada (27 compostos: 20 pilotos CompTox CCD + 7 compostos de expansão do US EPA CTS). **(a)** Comparação pareada entre o precursor (G0) e o metabólito de maior toxicidade predita ($\Delta\text{pLC}_{50} = \max\text{pLC}_{50,\text{TP}} - \text{pLC}_{50,\text{G0}}$) nos 26 compostos com transformação (excluindo Bisphenol A, que permanece estritamente em 1 nó / 0 arestas): **10 compostos** escalam de classe de risco GHS/EPA (destaque para Sulfamethoxazole `+1,84`, Carbamazepine `+1,69`, 2,4-D `+1,60`, Diclofenac `+1,53`, Acetaminophen `+0,98`, Caffeine `+0,79`, Ibuprofen `+0,61` e (+)-(S)-Naproxen `+0,60`). **(b)** Paridade do Comitê Bayesiano Calibrado ($\pm 1\sigma$) frente ao benchmark externo independente **US EPA T.E.S.T.** ($n = 18$, $r = 0,891$, $\text{RMSE} = 0,679$, 17/18 = 94,4% no IC 95%) e aos valores experimentais do **US EPA ECOTOX** disponíveis para a coorte ($n = 24$, $r = 0,934$, $\text{RMSE} = 0,701$, 23/24 = 95,8% no IC 95%).*

### 3. Cascatas Reais: Caffeine (Hidrólise de Imida + Fotólise) e Expansão (Acetaminophen e Naproxen)

![Cascatas de Caffeine e Coorte de Expansão](docs/figures/caffeine_and_expansion_cascades.png)

*Cascatas determinísticas geradas a partir das regras SMARTS/SMIRKS validadas no RDKit sobre os novos arquivos locais do US EPA CTS. **(a)** Cascata real de 2 gerações da **Caffeine** (6 nós, 5 arestas): a abertura hidrolítica do anel (`CTS_HYDRO_001`, *Imide Hydrolysis*, $p = 0,99$) desbloqueia fotodescarboxilação direta (`CTS_PHOTO_034` / `CTS_PHOTO_035`) e clivagem microbiana (`ENVMICRO`), elevando o risco de `MODERATE` (30,43 mg/L) para `HIGH` (4,63 mg/L, $+0,79$ $\text{pLC}_{50}$); no painel lateral, registra-se o contraste factual com o **Bisphenol A** (exportação CTS com 1 linha apenas do precursor, mantido rigorosamente em 1 nó / 0 arestas). **(b)** Destaques da coorte de expansão CTS: **Acetaminophen** (`MODERATE` 10,24 mg/L $\to$ 4-aminofenol `CRITICAL` 0,78 mg/L via fotohidrólise de amida $N$-arílica) e **(+)-(S)-Naproxen** (`MODERATE` 11,99 mg/L $\to$ produtos de foto-rearranjo e fotodescarboxilação `HIGH` 2,42–7,12 mg/L).*

### 4. Estudos de Caso Clássicos: 6PPD e Diclofenac

![Cascatas de Transformação Química — 6PPD e Diclofenac](docs/figures/transformation_cascade_case_studies.png)

*Estruturas 2D (RDKit), predições $\text{pLC}_{50} \pm \sigma$ / $\text{LC}_{50}$ (mg/L), probabilidades bayesianas acumuladas e classificação GHS/EPA. **(a)** Cascata completa de 2 gerações do **6PPD** (6 nós, 5 arestas). **(b)** Escalada de toxicidade aguda nos produtos de fotólise direta do **Diclofenac**, passando do precursor `MODERATE` (37,19 mg/L) para metabólitos G1 `HIGH` (1,05–8,34 mg/L) e G2 `CRITICAL` (0,80 mg/L).*

### 5. Panorama da Coorte Ampliada (27 Compostos — Perfil de Risco e Vias Ativas)

![Panorama da Coorte Ampliada de 27 Compostos](docs/figures/pilot_degradation_risk_overview.png)

*Distribuição de nós (G0 + G1 + G2) e classes de risco agudo aquático (GHS/EPA) para todos os **27 compostos** (20 pilotos CompTox CCD + 7 compostos de expansão marcados com `EXP`), detalhando arestas por mecanismo (`Photo`, `Hydro`, `Oxid`, `EnvMicro`) sob as **645 regras SMARTS/SMIRKS ativas**.*

### 6. Análise Comparativa de Vias de Transformação e Espaço Físico-Químico (321 Moléculas, 539 Arestas)

![Análise de Vias de Transformação e Espaço Físico-Químico](docs/figures/pathway_and_property_analysis.png)

*Síntese estrutural e mecanística sobre todo o espaço químico gerado pelas 27 cascatas (321 nós únicos: 27 G0, 144 G1, 150 G2; 539 arestas dirigidas). **(a)** Distribuição das 539 arestas por mecanismo (`ENVMICRO`: 311, `Direct Photolysis`: 171 [31,7%], `Oxidation`: 33, `Hydrolysis`: 24), geração (G1/G2) e classe de risco GHS/EPA do produto formado. **(b)** Espaço físico-químico ($\text{LogP}$ vs. massa molar) comparando precursores G0 (média MW = 253,6 Da, LogP = 2,79) e produtos de transformação G1/G2 (média MW = 212,1 Da, LogP = 1,85).*

---

## Resumo Metodológico e Arquitetura

1. **Engenharia de Dados Offline (`src/abcchem_ecotox/data_engineering/`):**
   - **US EPA ECOTOX (CSV + Aquatic-Export XLSX) + DSSTox:** filtragem de *Daphnia magna* 48 h (`LC50` e `EC50` rastreados separadamente), exclusão de operadores censurados (`>`, `<`, `>=`, `<=`), normalização de CAS (incluindo notação científica de planilhas Excel), deduplicação entre fontes e padronização física para `conc_mg_L` e `pLC50 = -log10(mol/L)` (**5.964 registros únicos deduplicados** agregados em **1.698 compostos únicos**, `1.682` InChIKeys).
   - **US EPA CTS (`pchemprop` e `gentrans`):** ingestão de propriedades físico-químicas (20/20 pilotos CCD) e extração/validação RDKit de rotas ambientais a partir de **46 arquivos `gentrans_*.csv`** (26 compostos-pai únicos, incluindo Caffeine, Bisphenol A e 7 compostos de expansão resolvidos offline via DSSTox: Acetaminophen, (+)-(S)-Naproxen, Trimethoprim, Venlafaxine, Ciprofloxacin, Fluoxetine e 2-Hydroxy-4-methoxybenzophenone).
   - **ECHA, PubChem e OPERA (offline):** metadados regulatórios ECHA IUCLID (`463` compostos vinculados), identificadores `EC number` ECHA CHEM (20/20 pilotos), cache local do PubChem e descritores físico-químicos do OPERA.
2. **Motor Determinístico SMARTS/SMIRKS (`src/abcchem_ecotox/transformation/`):**
   - Matriz aquosa superficial (`surface_water`), profundidade máxima de 2 gerações, validação de sanidade química com round-trip SMILES/InChIKey, deduplicação por `InChIKey` e poda configurável.
   - **645 regras ativas:** `299` `ENVMICRO`, `116` de hidrólise e `184` de oxidação extraídas localmente do BioTransformer, integradas a **`41` regras de fotólise direta** ([`rules/photolysis/photolysis_rules.json`](rules/photolysis/photolysis_rules.json)) e **`5` regras de hidrólise ambiental** ([`rules/hydrolysis/cts_hydrolysis_rules.json`](rules/hydrolysis/cts_hydrolysis_rules.json)) com *priors* empíricos derivados do US EPA CTS.
3. **Comitê QSAR e Inferência Bayesiana (`src/abcchem_ecotox/models/`):**
   - Benchmark comparativo entre **GNN** (PyTorch Geometric), **DNN** (PyTorch), **Random Forest**, **Gradient Boosting (LightGBM)**, meta-modelo **Bayesian Ridge** e **Comitê Bayesiano Calibrado**.
   - **Inferência Bayesiana dupla:** modelo Beta-Binomial + propagação Monte Carlo para incerteza de rotas no grafo e calibração de variância total (epistêmica + intra-modelo) para $\text{pLC}_{50}/\text{LC}_{50}$.
4. **Grafos de Transformação e Painel Interativo (`src/abcchem_ecotox/graph/`, `app/streamlit_app.py`):**
   - Exportação em JSON (versionados em `outputs/graphs/*.json` para visualização imediata) e GraphML (gerados localmente) com atributos físico-químicos, toxicológicos, incerteza e risco segundo limiares agudos **GHS / US EPA** (`CRITICAL` $\le 1$, `HIGH` $\le 10$, `MODERATE` $\le 100$, `LOW` $> 100$ mg/L).
   - Painel interativo em **Streamlit + PyVis + Plotly** com 4 abas (`Grafo de Transformação`, `Visão Geral da Coorte`, `Benchmark QSAR & Paridade` e `Auditoria de Dados Locais`), filtro funcional por coorte (`Todos` / `Piloto CompTox` / `Expansão CTS`), fallback seguro caso `pyvis` ou `plotly` não estejam instalados e aviso explícito para compostos sem produtos de transformação (ex.: `Bisphenol A`, mantido em 1 nó / 0 arestas).

## Métricas Held-Out Atualizadas ($n_{\text{total}} = 1.698$, $n_{\text{test}} = 340$)

| Modelo | RMSE | MAE | $R^2$ | PICP (IC 95%) | MPIW |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Bayesian Ridge (meta) | 1,110 | 0,773 | 0,616 | 0,974 | 5,049 |
| Gradient Boosting (LightGBM) | 1,131 | 0,783 | 0,602 | 0,553 | 1,427 |
| Comitê Bayesiano Calibrado | 1,144 | 0,806 | 0,593 | 0,979 | 6,070 |
| Random Forest | 1,146 | 0,787 | 0,591 | 0,956 | 4,162 |
| DNN (PyTorch + MC Dropout) | 1,176 | 0,844 | 0,570 | 0,662 | 1,911 |
| GNN (PyTorch Geometric + MC Dropout) | 1,555 | 1,173 | 0,248 | 0,521 | 1,901 |

## Estrutura do Repositório

```text
abcchem-ecotox-pipeline/
├── app/
│   └── streamlit_app.py                       (Painel interativo Streamlit + PyVis + Plotly, 4 abas)
├── configs/
│   └── pipeline.yaml                          (Parâmetros do pipeline, poda, modelos e limiares GHS/EPA)
├── data/
│   └── processed/pilot_compounds.json         (Metadados leves da coorte de 27 compostos para o painel)
├── docs/
│   ├── ARCHITECTURE_DECISIONS.md              (Decisões arquiteturais)
│   ├── DATA_PROVENANCE.md                     (Proveniência e inventário das bases locais)
│   ├── interactive_dashboard.html             (Painel HTML autocontido 100% offline para navegador)
│   └── figures/                               (6 figuras estáticas 300 DPI geradas pelo pipeline)
├── outputs/
│   ├── graphs/*.json                          (27 grafos de transformação em JSON para o painel interativo)
│   └── reports/*.json                         (Relatórios JSON de benchmark QSAR, regras e auditoria)
├── rules/
│   ├── hydrolysis/cts_hydrolysis_rules.json   (5 regras SMARTS/SMIRKS de hidrólise — US EPA CTS)
│   ├── photolysis/photolysis_rules.json       (41 regras SMARTS/SMIRKS de fotólise direta — US EPA CTS)
│   └── README.md
├── scripts/
│   ├── extract_biotransformer_rules.py        (Extração local de hidrólise, oxidação e ENVMICRO)
│   ├── extract_cts_photolysis_rules.py        (Extração e validação RDKit de fotólise e hidrólise do CTS)
│   ├── run_offline_etl.py                     (ETL offline e auditoria de dados)
│   ├── run_pipeline.py                        (Treino do comitê QSAR e geração dos 27 grafos)
│   ├── export_figures.py                      (Geração das 6 figuras estáticas em docs/figures/)
│   └── build_interactive_html.py              (Geração de docs/interactive_dashboard.html a partir de outputs/)
├── src/abcchem_ecotox/
│   ├── data_engineering/                      (Leitores ECOTOX CSV/XLSX, DSSTox, ECHA, PubChem, OPERA, CTS)
│   ├── transformation/                        (Motor determinístico SMARTS/SMIRKS com validação química)
│   ├── models/                                (GNN, DNN, RF, GBM, Bayesian UQ e comitê)
│   ├── graph/                                 (Construção JSON/GraphML e classificação de risco GHS/EPA)
│   └── evaluation/                            (Métricas de regressão e calibração de incerteza)
├── tests/
│   └── test_offline_pipeline_core.py          (Testes unitários offline)
├── .env.example
├── .gitignore
├── environment.yml
├── pyproject.toml
├── requirements.txt
└── SECURITY.md
```

## Instalação e Execução Local

1. **Explorar os resultados imediatamente no navegador (sem Python/Streamlit):**
   Abra [`docs/interactive_dashboard.html`](docs/interactive_dashboard.html) diretamente no navegador (ex.: `xdg-open docs/interactive_dashboard.html` no Linux, `open docs/interactive_dashboard.html` no macOS ou clique duplo no explorador de arquivos).

2. **Criar e ativar o ambiente isolado (para Streamlit, testes ou reprocessamento):**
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

3. **Executar o painel Streamlit interativo e os testes automatizados:**
   ```bash
   streamlit run app/streamlit_app.py
   pytest -v
   ```

4. **Reprocessar o pipeline completo e regenerar figuras + HTML interativo (opcional, requer `.env` apontando para os dumps locais):**
   ```bash
   cp .env.example .env
   python scripts/extract_biotransformer_rules.py
   python scripts/extract_cts_photolysis_rules.py
   python scripts/run_offline_etl.py --include-ec50
   python scripts/run_pipeline.py
   python scripts/export_figures.py
   python scripts/build_interactive_html.py
   ```

## Segurança e Organização de Dados

Dumps de bases externas, arquivos `.env`, ambientes virtuais (`.venv/`), PDFs, planilhas `.xlsx`, binários de terceiros, regras do BioTransformer (`rules/**/biotransformer_*.json`), o dataset QSAR bruto (`data/processed/daphnia_qsar_dataset.csv`) e exportações `.graphml` permanecem fora do controle de versão via [`.gitignore`](.gitignore). Apenas os resumos JSON leves (`outputs/graphs/*.json`, `outputs/reports/*.json` e `data/processed/pilot_compounds.json`) e as figuras em `docs/figures/` são versionados para reprodutibilidade e execução imediata do painel. Consulte [`SECURITY.md`](SECURITY.md) e [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md).
