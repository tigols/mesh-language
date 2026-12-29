# Registro de dados

Toda fonte usada ou avaliada aparece aqui. Fonte nova entra por pull request.

## Fontes

| Fonte | Link | Licença | Conferência | Uso permitido | Tokens usados |
|---|---|---|---|---|---|
| GigaVerbo v2, config `edu_high` (~320 bilhões de tokens no total) | [Polygl0t/gigaverbo-v2](https://huggingface.co/datasets/Polygl0t/gigaverbo-v2) | licença a conferir: o Hub marca como `other`; ler o cartão e a licença de cada fonte na coluna `source` | pendente | treino do piloto; pesos só são publicados depois da conferência | a preencher |
| Wikipedia em português | [pt.wikipedia.org](https://pt.wikipedia.org/) | a conferir | pendente | a definir; conferir se já está no GigaVerbo, na coluna `source` | a preencher |
| Corpus Carolina (USP) | [Carolina](https://sites.usp.br/corpuscarolina/) | CC BY-NC-SA 4.0 (não comercial) | a conferir na página oficial | fora do treino; só avaliação | 0 no treino |

O config do GigaVerbo tem as colunas `text`, `id`, `source`, `subset`, `token_count`, `edu_score` e `toxic_score`. A versão do dataset é fixada em `hf_revision`, no arquivo de config.

**Metas de tokens:** piloto de 20M com 0,4 bilhão. Modelo de 125M com 5 bilhões se houver computação e no mínimo 2,5 bilhões. O config atual do modelo de 125M usa 2,5 bilhões.

## Filtros

| Filtro | Situação | Como funciona |
|---|---|---|
| Deduplicação exata | aplicado | documentos com texto idêntico entram uma vez só |
| E-mail | aplicado | regex; o trecho vira `<EMAIL>` |
| CPF | aplicado | regex; o trecho vira `<CPF>`. Onze dígitos sem pontuação só são trocados se o dígito verificador for válido |
| Telefone | aplicado | regex para formatos brasileiros; o trecho vira `<TELEFONE>` |
| `toxic_score` | **planejado, ainda não implementado** | cortar documentos acima de um limite a definir em RFC |

Os filtros estão em [`mesh/data.py`](mesh/data.py). Nenhum filtro é perfeito. Quem encontrar dado pessoal abre uma issue.

## Proveniência: `manifest.json`

O comando `python -m mesh.data --config CFG` gera `manifest.json` na pasta `data/` da corrida (por exemplo, `runs/piloto-20m/data/manifest.json`). Ele registra:

- o pedido: `source`, `hf_config`, `hf_split`, `hf_revision`, `shuffle_buffer`, `seed`, metas de tokens e o hash do tokenizer (`tokenizer_sha256`);
- os totais: `train_tokens`, `val_tokens`, `train_documents`, `val_documents`;
- os filtros: `duplicates_removed` e `pii_replacements`;
- `sources`: para cada valor da coluna `source`, o número de `documents` e de `tokens` (treino e validação somados).

Para cada corrida publicada, guardem o `manifest.json` junto do resultado. A coluna "Tokens usados" acima sai dele. A lista em `sources` é também o roteiro da conferência de licenças.
