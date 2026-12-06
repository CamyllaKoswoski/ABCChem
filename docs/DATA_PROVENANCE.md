# Proveniência e Inventário das Bases Locais

Resumo das fontes de dados locais utilizadas no pipeline offline (não versionadas no GitHub conforme `.gitignore`).

## 1. Toxicidade Aquática e Identificação Química

| Base | Arquivo Local | Conteúdo Utilizado | Observações |
| :--- | :--- | :--- | :--- |
| **US EPA ECOTOX** | `ecotox_daphnia_magna_LC50_EC50.csv` (derivado do dump `ecotox_ascii_09_15_2026`) | `11.629` registros de *Daphnia magna* (`2.283` CAS únicos). Após filtro 48 h (`LC50` + `EC50`), padronização física e vínculo com DSSTox: **`6.095` registros válidos** (`3.585` `EC50` + `2.510` `LC50`) agregados em **`1.679` compostos únicos** (`1.663` `InChIKey`). | Registros sem duração de 48 h, sem SMILES/MW ou com unidades não conversíveis são contabilizados no relatório de auditoria. |
| **US EPA CompTox / DSSTox** | `DSSToxCCDdump.csv` (dump 12/2025) | Mapeamento offline `CASRN` $\to$ `DTXSID`, `INCHIKEY`, `SMILES`, `QSAR_READY_SMILES` e `AVERAGE_MASS` (`2.282` de `2.283` CAS únicos resolvidos). | Mantido apenas localmente devido ao tamanho (>600 MB). |
| **US EPA CompTox (Lote Piloto)** | `CCD-Batch-Search_2026-12-05_10_15_06.xlsx` | **20 compostos-piloto** com SMILES, predições `OPERA`, `48HR_DAPHNIA_LC50_MOL/L_TEST_PRED` e `ToxPrints`. | Usado para expansão das cascatas, geração dos grafos e visualização no painel. |
| **ECHA IUCLID (ToxValDB v9.7.0)** | `toxval_all_res_toxval_v97_0_ECHA_IUCLID.xlsx` | `71.242` registros (`71.204` mamíferos, `38` aves; `0` registros de *Daphnia magna*). Utilizado como cruzamento de metadados regulatórios (`455` compostos vinculados). | O leitor suporta extratos aquáticos adicionais colocados na pasta `ECHA_DATA_DIR`. |
| **ECHA CHEM (Substance Search)** | `Search_results_*.xlsx` (20 arquivos) | Números `EC` e nomes regulatórios oficiais para os **20/20 compostos-piloto**. | Apenas identificação regulatória (sem endpoints aquáticos). |
| **PubChem (Cache Local)** | `amostra_pubchem.csv` e `CSV.csv` | 4 compostos em cache local (`CID`, `SMILES`, `InChIKey`, `XLogP`, `TPSA`). | O carregador aceita CSVs adicionais em `PUBCHEM_LOCAL_DIR` sem chamadas online. |

## 2. Transformação Ambiental e Propriedades Físico-Químicas

| Base | Arquivo Local | Conteúdo Utilizado | Observações |
| :--- | :--- | :--- | :--- |
| **BioTransformer 3.0** | `database/metabolicReactions.json`, `ENVMICRO/metabolicReactions.json` e `biosystemsReactionORatios.json` | Extração local de `116` regras de hidrólise, `184` de oxidação e `299` `ENVMICRO`. | Regras extraídas mantidas fora do Git devido às licenças LGPL-2.1 / CC-BY-NC-SA 4.0. |
| **US EPA CTS (`gentrans`)** | `gentrans_likely_*.csv` (19 arquivos) e `gentrans_20*.csv` (12 arquivos) | `223` registros de produtos de transformação (`173` fotoquímicos, `18` compostos-piloto). Origem das **32 regras de fotólise direta** validadas no RDKit em `rules/photolysis/photolysis_rules.json`. | Priors empíricos calculados diretamente da coluna `production` do CTS. |
| **US EPA CTS (`pchemprop`)** | `pchemprop_*.csv` (22 arquivos não vazios) | Propriedades físico-químicas cobrindo **20/20 compostos-piloto** (`water_sol`, `kow_no_ph`, `mol_diss`, etc.). | Células em carregamento (`<img`) ou `error` são descartadas automaticamente. |
| **OPERA** | `OPERA_Data/*.csv` | Enriquecimento offline de `LogP`, `WS`, `HL`, `BP`, `MP` e `VP` (`1.581` chaves enriquecidas). | `pKa_QR.sdf` disponível em formato SDF. |
