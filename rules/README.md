# Regras SMARTS/SMIRKS de Transformação Ambiental

Este diretório organiza as bibliotecas determinísticas de transformação química por via mecanicista:

- `hydrolysis/`: regras de hidrólise extraídas localmente do BioTransformer (`scripts/extract_biotransformer_rules.py`, 116 regras; ignoradas no Git para respeitar a licença LGPL-2.1).
- `oxidation/`: regras de oxidação, hidroxilação, epoxidação e dealquilação extraídas localmente do BioTransformer (184 regras; ignoradas no Git).
- `envmicro/`: regras ambientais microbianas (`ENVMICRO`, Eawag-BBD/PPS) extraídas localmente do BioTransformer (299 regras; ignoradas no Git sob CC-BY-NC-SA 4.0).
- `photolysis/photolysis_rules.json`: **32 regras de fotólise direta** extraídas e validadas no RDKit a partir dos arquivos locais `gentrans*.csv` do US EPA CTS (`scripts/extract_cts_photolysis_rules.py`), com `prior_probability` empírico derivado da coluna `production` do CTS.

## Reprodução local das extrações

Com as variáveis de `.env` preenchidas:

```bash
python scripts/extract_biotransformer_rules.py
python scripts/extract_cts_photolysis_rules.py
```
