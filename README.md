# ABCChem 2026 — Risk Inference in Dynamic Chemical Systems

Pipeline computacional modular para modelagem de cascatas de degradação ambiental, predição de ecotoxicidade aguda ($\text{LC}_{50}/\text{EC}_{50}$ 48 h em *Daphnia magna*), quantificação bayesiana de incerteza, avaliação de Domínio de Aplicabilidade (AD) e atualização incremental em lote com cache local.

> Trabalho submetido à **ABCChem 2026**: *"Risk inference in dynamic chemical systems: computational modeling of environmental transformations and emerging ecotoxicity"*.
>
> **Isolamento de versões no Git:** o protótipo inicial consolidado permanece intacto na branch [`main`](../../tree/main) (tags `v1-baseline` e `v1-prototype`). Esta branch (`feat/incremental-self-improving-pipeline`) adiciona a arquitetura incremental em lote (`data/target_compounds.csv` com **39 novos compostos prioritários**), conectores com cache local (`allow_online=False` por padrão), orquestrador de re-treino com log de evolução antes/depois ([`outputs/reports/model_evolution_log.json`](outputs/reports/model_evolution_log.json)) e a coorte expandida de **66 compostos** (**680 nós**, **1.064 arestas dirigidas**).
>
> **Painel HTML Interativo Autocontido Bilíngue (`PT` / `EN`, base unificada de 66 compostos + exploração 3D):** [`docs/interactive_dashboard.html`](docs/interactive_dashboard.html) (versões anteriores preservadas em [`docs/interactive_dashboard_base.html`](docs/interactive_dashboard_base.html), [`docs/interactive_dashboard_v4.html`](docs/interactive_dashboard_v4.html) e [`docs/interactive_dashboard_v5.html`](docs/interactive_dashboard_v5.html)) — basta baixar/clonar o repositório e abrir diretamente no navegador (100% offline, com seletor dinâmico `PT | EN` salvo localmente, **Modo Apresentação** e **exportação direta `.svg`** de qualquer gráfico no idioma ativo, sem rótulos de origem de busca). Inclui **7 abas interativas**: (1) **Resumo Executivo & Comitê QSAR** (desempenho held-out, calibração bayesiana, **Sinergia do Comitê Híbrido GNN/DNN/RF/GBM + Calibração Bayesiana + AD** e evolução do modelo); (2) **Exploração 3D Interativa em *Daphnia magna* (48 h)** em Canvas 3D nativo com filtros por geração ($G_0$, $G_1$, $G_2$), classe GHS/EPA e AD (`IN_DOMAIN`, `BORDERLINE`, `OUT_OF_DOMAIN`), toggle de ligações pai–filho, leitura de coordenadas ativas e ficha técnica 2D; (3) **Explorador de Cascatas** (66 compostos, **Roteiro de Casos-Chave em 1 clique** [Diclofenac, Carbamazepine, Chlorpyrifos, Bisphenol A], **rastreamento de rota ancestral $G_0 \to G_1 \to G_2$**, destaque de **hubs convergentes multi-via**, foco rápido no metabólito de pico, cópia de SMILES/InChIKey e exportação CSV/SVG); (4) **Comparador Interativo de Moléculas** (até 3 precursores ou metabólitos lado a lado com estrutura 2D, propriedades, AD, ECOTOX experimental e CSV); (5) **Panorama Analítico** (Matriz de Transição $G_0 \to$ Pico, Potência de Pico vs. Ponderada, Simulador de Limiar $\text{LC}_{50}$, Análise Mecanística de Bioativação, Ranking SMARTS/SMIRKS, Dinâmica Geracional $G_0 \to G_1 \to G_2$, Quadrante $P \times \text{pLC}_{50}$, Hubs Multi-Via, $\sigma$ vs. $\text{pLC}_{50}$, Predito vs. Experimental ECOTOX e CSV filtrado); (6) **Risco Cumulativo, Misturas & Decisão Regulatória** (**Convergência Inter-Cascatas por `InChIKey`**, **Avaliador de Misturas Co-ocorrentes** com 3 cenários pré-definidos, **Simulador de Unidades Tóxicas $\sum \text{TU}$** em *Daphnia magna* 48 h e **Matriz de Priorização Experimental VoI — Risco vs. Incerteza Bayesiana**); e (7) **Auditoria & Rastreabilidade** (preservando transparentemente os 7 compostos com `0` produtos de transformação / `0` arestas).

---

## Estrutura de Versões (`main` vs. `feat/incremental-self-improving-pipeline`)

| Aspecto | `main` (`v1-prototype`) | `feat/incremental-self-improving-pipeline` |
| :--- | :--- | :--- |
| **Coorte Avaliada** | 27 compostos (20 Piloto CompTox + 7 Expansão CTS) | **66 compostos** (20 Piloto CompTox + 7 Expansão CTS + **39 Expansão Incremental** em [`data/target_compounds.csv`](data/target_compounds.csv)) |
| **Coleta e Cache Incremental** | Apenas ETL offline | Conectores modulares em [`online_connectors.py`](src/abcchem_ecotox/data_engineering/online_connectors.py) com **`allow_online=False` por padrão**, cache em disco gitignored (`data/cache/online/`), isolamento de falhas por item e enriquecimento local-first (DSSTox + ECOTOX) |
| **Orquestração e Evolução** | Execução pontual (`run_pipeline.py`) | [`scripts/run_incremental_cycle.py`](scripts/run_incremental_cycle.py) com validação SMILES, deduplicação por `InChIKey`/`CASRN`, re-treino com `seed=42`, auditoria por composto ([`incremental_batch_report.json`](outputs/reports/incremental_batch_report.json)) e histórico antes vs. depois ([`model_evolution_log.json`](outputs/reports/model_evolution_log.json)) |
| **GNN, DNN e Domínio de Aplicabilidade** | `GCNConv` baseline sem AD quantitativo | **`GINEConv` residual + `LayerNorm`** + `DNN` com curvas de convergência visíveis, `GroupShuffleSplit` por `InChIKey` (`0` vazamento) e [`TanimotoApplicabilityDomain`](src/abcchem_ecotox/models/applicability_domain.py) |

---

## Resultado do Lote Incremental (39 Novos Compostos Prioritários)

Processado via `scripts/run_incremental_cycle.py --allow-online` (com cache local populado e validação química estrita via RDKit + DSSTox + ECOTOX + PubChem PUG-REST/PUG-View + US EPA CTS REST):

| Categoria de Status | Quantidade | Detalhamento Factual |
| :--- | ---: | :--- |
| **Compostos consultados (`data/target_compounds.csv`)** | **39** | 18 agroquímicos/pesticidas, 13 fármacos/antibióticos, 8 industriais/plastificantes/benzotriazóis (0 sobreposição com os 27 anteriores) |
| **`com_rotas` (cascatas ativas, $\ge 1$ TP)** | **33** | Todos com SMILES válidos e produtos de transformação gerados sob as 645 regras SMARTS/SMIRKS ativas (**16 escaladas de classe GHS/EPA**, destaque para MCPA, Thiamethoxam, Pendimethalin, Imidacloprid, Clothianidin, Tetracycline, Ofloxacin, Norfloxacin e macrolídeos) |
| **`apenas_precursor` (0 TPs / 0 arestas)** | **6** | `Glyphosate`, `Bisphenol S`, `Bisphenol F`, `4-Nonylphenol`, `4-tert-Octylphenol` e `1H-Benzotriazole` — mantidos estritamente em `1 nó / 0 arestas`, sem invenção de rotas |
| **`com_dados_ecotox` (48 h *Daphnia magna*)** | **31** | Resolvidos no US EPA ECOTOX local e **deduplicados** contra o dataset acumulado (`0` duplicatas injetadas) |
| **`sem_dados_ecotox` (sem 48 h *Daphnia magna*)** | **8** | `Bentazone`, `Azithromycin` (apenas 24 h), `Clarithromycin` (apenas 24 h), `Ofloxacin` (apenas 24 h), `Lorazepam`, `Bisphenol S`, `Bisphenol F` e `4-Nonylphenol` — sinalizados explicitamente sem imputação |
| **`erro_consulta` (falha fatal / SMILES inválido)** | **0** | 39/39 resolvidos com SMILES canônicos válidos no PubChem/DSSTox (US EPA CTS REST registrou indisponibilidade externa do backend ChemAxon/gentrans, auditada fielmente sem fabricação) |

---

## Evolução de Métricas do Comitê QSAR (`model_evolution_log.json`)

Avaliação rigorosa no mesmo split livre de vazamento por `InChIKey` (`1.681` compostos válidos de *Daphnia magna* 48 h após rejeição de `17` SMILES Markush/inválidos; $n_{\text{train}} = 1.178$, $n_{\text{val}} = 165$, $n_{\text{test}} = 338$, `0` sobreposição entre partições, `seed = 42`, `epochs = 80`). Como os 31 novos compostos com dados 48 h já estavam presentes no dump ECOTOX consolidado e foram deduplicados (`+0` linhas duplicadas) e os 8 restantes não possuem registro 48 h não-censurado, o comparativo confirma estabilidade estatística sem vazamento:

| Modelo | RMSE (Antes $\to$ Depois / $\Delta$) | MAE (Antes $\to$ Depois / $\Delta$) | $R^2$ (Antes $\to$ Depois / $\Delta$) | PICP 95% (Antes $\to$ Depois / $\Delta$) | MPIW (Antes $\to$ Depois / $\Delta$) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Comitê Bayesiano Calibrado** | 1,105 $\to$ **1,109** (+0,004) | 0,807 $\to$ **0,797** (-0,011) | 0,579 $\to$ **0,575** (-0,003) | 0,929 $\to$ **0,929** (0,000) | 4,411 $\to$ **4,361** (-0,050) |
| Bayesian Ridge (meta) | 1,114 $\to$ 1,114 (+0,001) | 0,825 $\to$ 0,812 (-0,014) | 0,572 $\to$ 0,571 (0,000) | 0,896 $\to$ 0,894 (-0,003) | 3,736 $\to$ 3,679 (-0,057) |
| Random Forest | 1,145 $\to$ 1,145 (0,000) | 0,862 $\to$ 0,862 (0,000) | 0,548 $\to$ 0,548 (0,000) | 0,932 $\to$ 0,932 (0,000) | 4,240 $\to$ 4,240 (0,000) |
| GNN (`GINEConv` + MC Dropout) | 1,128 $\to$ 1,153 (+0,025) | 0,844 $\to$ 0,840 (-0,004) | 0,561 $\to$ 0,541 (-0,020) | 0,394 $\to$ 0,441 (+0,047) | 1,043 $\to$ 1,110 (+0,067) |
| Gradient Boosting (LightGBM) | 1,165 $\to$ 1,165 (0,000) | 0,867 $\to$ 0,867 (0,000) | 0,531 $\to$ 0,531 (0,000) | 0,556 $\to$ 0,556 (0,000) | 1,504 $\to$ 1,504 (0,000) |
| DNN (`PyTorch` + MC Dropout) | 1,325 $\to$ 1,325 (0,000) | 0,971 $\to$ 0,971 (0,000) | 0,394 $\to$ 0,394 (0,000) | 0,536 $\to$ 0,536 (0,000) | 1,617 $\to$ 1,617 (0,000) |

Estratificação por **Domínio de Aplicabilidade (AD)** no teste held-out ($n_{\text{test}} = 338$):
- **`IN_DOMAIN` ($n = 228$, Tanimoto $\ge 0,40$):** $\text{RMSE} = 1,004$, $\text{MAE} = 0,723$, **$R^2 = 0,668$**, $\text{PICP}_{95\%} = 0,939$, $\text{MPIW} = 4,217$.
- **`BORDERLINE` ($n = 82$, $0,25 \le \text{Tanimoto} < 0,40$):** $\text{RMSE} = 1,301$, $\text{MAE} = 0,935$, $R^2 = 0,408$, $\text{PICP}_{95\%} = 0,890$.
- **`OUT_OF_DOMAIN` ($n = 28$, Tanimoto $< 0,25$):** $\text{RMSE} = 1,300$, $\text{MAE} = 0,987$, $\text{PICP}_{95\%} = 0,964$ (intervalo ampliado para $\text{MPIW} = 5,014$).

---

## Galeria Visual de Resultados (Coorte Expandida de 66 Compostos)

### 1. Convergência de Treinamento Neural (GNN `GINEConv` e DNN)

![Convergência de Treinamento GNN e DNN](docs/figures/nn_training_convergence.png)

### 2. Previsibilidade Held-Out e Domínio de Aplicabilidade (66 Compostos, 680 Nós)

![Previsibilidade Held-Out e Domínio de Aplicabilidade](docs/figures/nn_predictability_and_ad.png)

*Na coorte expandida de 66 compostos (680 nós totais entre precursores e metabólitos), `73,1%` (`497` nós) estão em `IN_DOMAIN`, `21,9%` (`149`) em `BORDERLINE` e `5,0%` (`34`) em `OUT_OF_DOMAIN`.*

### 3. Desempenho Preditivo e Calibração Bayesiana de Incerteza (Comitê QSAR)

![Benchmark do Comitê QSAR e Calibração Bayesiana](docs/figures/qsar_committee_benchmark.png)

### 4. Panorama da Coorte Expandida (66 Compostos — Perfil de Risco e Vias Ativas)

![Panorama da Coorte Expandida de 66 Compostos](docs/figures/pilot_degradation_risk_overview.png)

*Todos os **66 compostos** (20 Piloto CompTox + 7 Expansão CTS [`EXP`] + 39 Lote Incremental [`INC`]), detalhando nós, arestas e vias ativas (`Ph`, `Hy`, `Ox`, `EM`) sob as **645 regras SMARTS/SMIRKS ativas** — preservando explicitamente os **7 compostos com 0 TPs** (`Bisphenol A`, `Bisphenol F`, `Bisphenol S`, `4-Nonylphenol`, `4-tert-Octylphenol`, `1H-Benzotriazole` e `Glyphosate`).*

### 5. Escalada de Ecotoxicidade Secundária e Paridade Externa / Experimental

![Escalada de Ecotoxicidade Secundária e Paridade](docs/figures/secondary_toxicity_and_external_concordance.png)

*Top 28 de 59 compostos com transformação ordenados por $\Delta\text{pLC}_{50}$ (**32 escaladas de classe GHS/EPA** na coorte completa) e paridade do Comitê Bayesiano ($\pm 1\sigma$) frente ao **US EPA T.E.S.T.** ($n = 18$, $r = 0,924$, $\text{RMSE} = 0,616$, 18/18 no IC 95%) e ao **US EPA ECOTOX experimental** ($n = 55$, $r = 0,878$, $\text{RMSE} = 0,696$, 55/55 no IC 95%).*

### 6. Análise de Vias de Transformação e Espaço Físico-Químico (680 Moléculas, 1.064 Arestas)

![Análise de Vias de Transformação e Espaço Físico-Químico](docs/figures/pathway_and_property_analysis.png)

*Espaço químico consolidado das 66 cascatas (`680` nós únicos: `66` G0, `280` G1, `334` G2; `1.064` arestas dirigidas: `621` ENVMICRO, `291` Direct Photolysis [27,3%], `112` Oxidation, `40` Hydrolysis).*

### 7. Estudos de Caso: 6PPD, Diclofenac, Caffeine, Bisphenol A, Acetaminophen e Naproxen

![Cascatas de Transformação Química — 6PPD e Diclofenac](docs/figures/transformation_cascade_case_studies.png)

![Cascatas de Caffeine e Coorte de Expansão](docs/figures/caffeine_and_expansion_cascades.png)

---

## Execução Local e Ciclo Incremental

1. **Explorar imediatamente no navegador (100% offline, bilíngue `PT` / `EN`):**
   Abra [`docs/interactive_dashboard.html`](docs/interactive_dashboard.html) (ou regenere a partir de `outputs/` com `python scripts/build_interactive_html.py`).

2. **Executar painel Streamlit e suíte de testes offline (`allow_online=False`):**
   ```bash
   source .venv/bin/activate
   pytest -v
   streamlit run app/streamlit_app.py
   ```

3. **Executar ciclo incremental (offline por padrão usando cache local; `--allow-online` somente quando autorizado):**
   ```bash
   python scripts/run_incremental_cycle.py
   python scripts/run_incremental_cycle.py --allow-online --fetch-only
   python scripts/run_incremental_cycle.py --epochs 80 --seed 42
   ```

## Segurança e Organização de Dados

Dumps locais, `.env`, `.venv/`, cache online bruto (`data/cache/`), PDFs, `.xlsx`, regras do BioTransformer (`rules/**/biotransformer_*.json`), datasets QSAR tabulares (`data/processed/daphnia_qsar_dataset*.csv`) e `.graphml` permanecem fora do versionamento via [`.gitignore`](.gitignore). Consulte [`SECURITY.md`](SECURITY.md) e [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md).
