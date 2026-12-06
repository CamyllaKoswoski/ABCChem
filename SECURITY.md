# Política de Segurança do Repositório Público

Este repositório é mantido com separação estrita entre código-fonte versionável e dados locais, credenciais ou arquivos de terceiros.

## Diretrizes antes de commits e publicações

1. **Credenciais e caminhos locais:** não versionar `.env`, chaves de API, tokens, senhas ou caminhos absolutos de estações locais. Utilize `.env` (ignorado pelo `.gitignore`) a partir de `.env.example`.
2. **Arquivos temporários e de bloqueio:** arquivos como `.~lock.*.xlsx#`, `~$*.xlsx`, caches Python e diretórios temporários de interface (`lib/`) são bloqueados no `.gitignore`.
3. **Propriedade intelectual e metadados:** PDFs de artigos científicos com direitos autorais e comprovantes de submissão em conferências não devem ser adicionados ao repositório público.
4. **Dumps massivos e binários de terceiros:** dumps completos de bases externas (DSSTox, ECOTOX, OPERA, VEGA `.jar`, BioTransformer `.zip`) e regras derivadas sob licenças restritivas (`biotransformer_*.json`) permanecem apenas localmente e são recriados via scripts em `scripts/`.
5. **Execução offline:** o pipeline opera estritamente sobre arquivos locais configurados em `.env`, sem requisições automáticas a APIs externas.
