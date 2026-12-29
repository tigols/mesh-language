# Semanas 1 e 2

Meta: rodar o teste de fumaça nas máquinas, rodar o piloto no Kaggle e saber o tempo por bilhão de tokens.

## Já feito no repositório

- [x] Estrutura: `mesh/`, `configs/`, `scripts/`, `setup/`, `notebooks/`, `tests/`, `docs/`.
- [x] Código base: dados, tokenizer, treino, avaliação e detecção de hardware.
- [x] Configs: teste em CPU, piloto de 20M e modelo de 125M.
- [x] Documentos: [CELL.md](../CELL.md), [CONTRIBUTING.md](../CONTRIBUTING.md), [DATA.md](../DATA.md), [EXPERIMENTS.md](../EXPERIMENTS.md), [rascunho do acordo](acordo-dos-fundadores.md) e [RFC 0001](decisao-base-de-codigo.md).
- [x] Notebook do Kaggle: `notebooks/piloto-kaggle.ipynb`.
- [x] Instalação por máquina: [setup/README.md](../setup/README.md).

O notebook ainda não foi rodado no Kaggle e o treino ainda não foi rodado nas GPUs de vocês.

## Só vocês podem fazer

Tudo aqui é gratuito. O teto é R$ 0.

| Feito | Item | Quem | Seu tempo | Terminou quando |
|---|---|---|---|---|
| [ ] | Preencher e assinar o [acordo](acordo-dos-fundadores.md), incluindo quem é F1 e F2 (e os nomes no CELL.md) | ambos | 1 a 2 h | os dois assinaram |
| [ ] | Aprovar ou recusar a [RFC 0001](decisao-base-de-codigo.md) | F1 | 20 min | o status mudou e tem data e porquê |
| [ ] | Decidir se o repositório vira público e se passa para uma organização no GitHub. O notebook clona o repositório sem senha, então precisa dele público | ambos | 30 min | decisão registrada numa issue e o link abre sem login |
| [ ] | Se mudar de organização, atualizar os links `tigols/mesh-language` | F2 | 30 min | nenhum link antigo no repositório |
| [ ] | Criar conta ou organização no Hugging Face e gerar um token de escrita | F2 | 20 min | `hf auth whoami` mostra a conta certa |
| [ ] | Criar conta no Kaggle com telefone verificado | ambos | 15 min | as opções GPU T4 x2 e Internet aparecem no notebook |
| [ ] | Adicionar o token como Secret `HF_TOKEN` no Kaggle | F2 | 10 min | o notebook imprime "HF_TOKEN encontrado nos Secrets." |
| [ ] | Confirmar o modelo exato da RTX | quem tem a máquina | 5 min | modelo anotado no E003 |
| [ ] | Instalar e rodar `python -m mesh.hardware` na GTX 1080 e colar a saída numa issue ([guia](../setup/README.md)) | quem tem a máquina | 1 h | issue com a saída; esperado `precisão: fp32` |
| [ ] | O mesmo na RTX | quem tem a máquina | 1 h | issue com a saída; esperado `bf16` (série 30 ou mais nova) |
| [ ] | Rodar o teste de fumaça nas duas máquinas (`configs/teste-cpu.yaml`; comandos no [guia](../setup/README.md)) | quem tem cada máquina | 30 min por máquina | aparece o "relatório de reprodução" e o E000 está preenchido |
| [ ] | Rodar o notebook do Kaggle com T4 x2 | F1 | 15 min, mais a espera | relatório colado numa issue e E001 preenchido |
| [ ] | Pedir acesso ao cluster de GPU da universidade | F1 ou F2, quem tiver vínculo | 30 min, mais a resposta deles | pedido enviado; resposta (GPUs, horas, regras de publicação) anotada numa issue |

## Ordem sugerida

1. Acordo, RFC 0001 e repositório público.
2. Contas no Hugging Face e no Kaggle.
3. `mesh.hardware` e teste de fumaça nas duas máquinas.
4. Notebook do Kaggle.

O pedido ao cluster pode sair no primeiro dia, porque a resposta demora.
