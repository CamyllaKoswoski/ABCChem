# Decisões Arquiteturais — Versão 1

## 1. Escopo Químico das Cascatas de Degradação
- **Matriz ambiental:** água superficial (`surface_water`).
- **Profundidade máxima:** `2` gerações de metabólitos (`max_generations: 2`).
- **Geração determinística:** regras SMARTS/SMIRKS executadas em ordem determinística via RDKit com canonicalização de SMILES.
- **Critérios de poda:** deduplicação por `InChIKey` e limites configuráveis (`max_nodes_per_generation: 25`, `max_total_nodes: 60`, `min_pathway_probability: 0.05`, `min_molecular_weight: 30.0`).
- **Bibliotecas de regras:**
  - Hidrólise (`116`), oxidação (`184`) e `ENVMICRO` (`299`) extraídas localmente do BioTransformer.
  - Fotólise direta (`32`) extraída e validada no RDKit a partir dos 31 arquivos `gentrans*.csv` locais do US EPA CTS.

## 2. Inferência Bayesiana
1. **Ramificação e probabilidade de rotas (`models/bayesian/pathway_uncertainty.py`):** modelo conjugado Beta-Binomial por regra com atualização por evidência (`update_evidence`) e propagação Monte Carlo de probabilidades acumuladas e intervalos de credibilidade (95%).
2. **Incerteza preditiva em $\text{LC}_{50}/\text{pLC}_{50}$ (`models/bayesian/prediction_uncertainty.py`):** `BayesianRidge`, `MC Dropout` (GNN/DNN), dispersão entre árvores (RF), bootstrap (GBM) e calibração de variância total do comitê em conjunto de validação.

## 3. Comitê QSAR e Padronização do Alvo
- **Arquitetura:** benchmark comparativo entre GNN (PyTorch Geometric), DNN (PyTorch), Random Forest, Gradient Boosting (LightGBM), meta-modelo `BayesianRidge` e Comitê Bayesiano Calibrado.
- **Alvo:** *Daphnia magna* 48 h (`LC50` e `EC50` habilitados e rastreados separadamente), convertido para `pLC50 = -log10(mol/L)` com preservação de `conc_mg_L` e unidade original, agregado por mediana por composto.

## 4. Saídas, Classificação de Risco e Interface Visual
- **Exportação:** grafos em JSON e GraphML (`outputs/graphs/`) com atributos físico-químicos, toxicológicos e de incerteza por nó.
- **Classificação de risco (`graph/risk.py`):** limiares regulatórios **GHS / US EPA** para toxicidade aquática aguda em `mg/L` (`CRITICAL` $\le 1$, `HIGH` $\le 10$, `MODERATE` $\le 100$, `LOW` $> 100$, `UNDETERMINED` quando indisponível).
- **Interface visual (`app/streamlit_app.py`):** painel offline em Streamlit + PyVis (`cdn_resources="in_line"`) + Plotly.
