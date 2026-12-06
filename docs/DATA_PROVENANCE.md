# Proveniência e Inventário das Bases Locais

Resumo das fontes de dados locais utilizadas no pipeline offline (não versionadas no GitHub conforme `.gitignore`).

## 1. Toxicidade Aquática e Identificação Química

| Base | Arquivo Local | Conteúdo Utilizado | Observações |
| :--- | :--- | :--- | :--- |
| **US EPA ECOTOX (CSV + XLSX)** | `ecotox_daphnia_magna_LC50_EC50.csv`, `ECOTOX-Aquatic-Export_20261205_170511.xlsx` e `ECOTOX-Aquatic-Export_20261206_002557.xlsx` | `11.629` linhas no CSV (`6.101` válidas em 48 h) + `12.922` linhas nas duas planilhas `Aquatic-Export` (`8.709` válidas em 48 h, excluindo `914` registros censurados `>`/`<`/`>=`/`<=`). Após deduplicação (`8.846` duplicatas removidas): **`5.964` registros únicos válidos** agregados em **`1.698` compostos únicos** (`1.682` `InChIKey`). | Registros fora de 48 h, censurados, sem SMILES/MW ou com unidades não conversíveis são contabilizados no relatório de auditoria. |
| **US EPA CompTox / DSSTox** | `DSSToxCCDdump.csv` (dump 12/2025) | Mapeamento offline `CASRN` e `INCHIKEY` $\to$ `DTXSID`, `SMILES`, `QSAR_READY_SMILES` e `AVERAGE_MASS` (`2.284` de `2.285` CAS únicos + `7/7` compostos de expansão CTS resolvidos). | Mantido apenas localmente devido ao tamanho (>600 MB). |
| **US EPA CompTox (Lote Piloto + Expansão CTS)** | `CCD-Batch-Search_2026-12-05_10_15_06.xlsx` + `gentrans_*.csv` | **20 compostos-piloto** (CompTox CCD) + **7 compostos de expansão** extraídos dos novos `gentrans_*.csv` e resolvidos no DSSTox (Acetaminophen, (+)-(S)-Naproxen, Trimethoprim, Venlafaxine, Ciprofloxacin, Fluoxetine e 2-Hydroxy-4-methoxybenzophenone) = **27 compostos** no total. | Usado para expansão das cascatas, geração dos grafos e visualização no painel. |
| **ECHA IUCLID (ToxValDB v9.7.0)** | `toxval_all_res_toxval_v97_0_ECHA_IUCLID.xlsx` | `71.242` registros (`71.204` mamíferos, `38` aves; `0` registros de *Daphnia magna*). Utilizado como cruzamento de metadados regulatórios (`463` compostos vinculados). | O leitor suporta extratos aquáticos adicionais colocados na pasta `ECHA_DATA_DIR`. |
| **ECHA CHEM (Substance Search)** | `Search_results_*.xlsx` (20 arquivos) | Números `EC` e nomes regulatórios oficiais para os **20/20 compostos-piloto**. | Apenas identificação regulatória (sem endpoints aquáticos). |
| **PubChem (Cache Local)** | `amostra_pubchem.csv` e `CSV.csv` | 4 compostos em cache local (`CID`, `SMILES`, `InChIKey`, `XLogP`, `TPSA`). | O carregador aceita CSVs adicionais em `PUBCHEM_LOCAL_DIR` sem chamadas online. |

## 2. Transformação Ambiental e Propriedades Físico-Químicas

| Base | Arquivo Local | Conteúdo Utilizado | Observações |
| :--- | :--- | :--- | :--- |
| **BioTransformer 3.0** | `database/metabolicReactions.json`, `ENVMICRO/metabolicReactions.json` e `biosystemsReactionORatios.json` | Extração local de `116` regras de hidrólise, `184` de oxidação e `299` `ENVMICRO`. | Regras extraídas mantidas fora do Git devido às licenças LGPL-2.1 / CC-BY-NC-SA 4.0. |
| **US EPA CTS (`gentrans`)** | `gentrans_likely_*.csv` (20 arquivos) e `gentrans_20*.csv` (26 arquivos) | **46 arquivos** cobrindo `26` compostos-pai únicos (`374` registros de produtos, `310` reações fotoquímicas). Origem das **41 regras de fotólise direta** (`rules/photolysis/photolysis_rules.json`) e **5 regras de hidrólise ambiental** (`rules/hydrolysis/cts_hydrolysis_rules.json`), todas validadas no RDKit. | Priors empíricos calculados da coluna `production` do CTS. `Bisphenol A` possui apenas 1 linha (precursor sem produtos), preservado sem invenção de arestas. |
| **US EPA CTS (`pchemprop`)** | `pchemprop_*.csv` (22 arquivos não vazios) | Propriedades físico-químicas cobrindo **20/20 compostos-piloto** (`water_sol`, `kow_no_ph`, `mol_diss`, etc.). | Células em carregamento (`<img`) ou `error` são descartadas automaticamente. |
| **OPERA** | `OPERA_Data/*.csv` | Enriquecimento offline de `LogP`, `WS`, `HL`, `BP`, `MP` e `VP`. | `pKa_QR.sdf` disponível em formato SDF. |
