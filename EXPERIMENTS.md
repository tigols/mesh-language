# Diário de experimentos

Uma entrada por experimento, mesmo quando dá errado. Antes de rodar, escreva a hipótese. Depois, o resultado. O ciclo está no [CELL.md](CELL.md).

**O número que decide o cronograma é o tempo por bilhão de tokens.**

Os tokens por segundo aparecem no log do treino e em `metrics.jsonl`, na pasta da corrida. No Windows sem WSL, troque `run.sh` pelos comandos do [setup/README.md](setup/README.md).

`horas por bilhão = 1.000.000.000 / tokens por segundo / 3600`

## Resumo

| ID | Máquina | Precisão | Tokens/s | Horas por bilhão de tokens | Situação |
|---|---|---|---|---|---|
| E000 | CPU | fp32 | | | planejado |
| E001 | Kaggle T4 x2 | fp16 | 30,21 | 80 min | concluído |
| E002 | GTX 1080 8 GB | fp32 | | | planejado |
| E003 | RTX 16 GB | bf16 | | | planejado |

## E000 · Teste de fumaça em CPU (exemplo)

- **Hipótese:** o caminho preparar dados → treinar → avaliar roda até o fim em CPU, sem erro, e a perda cai.
- **Config:** `configs/teste-cpu.yaml`
- **Semente:** 42
- **Commit:** ______
- **Comando:** `bash scripts/run.sh --config configs/teste-cpu.yaml`
- **Resultado:** a preencher. Perda inicial: ____ · perda final: ____ · tempo: ____
- **Conclusão:** a preencher.

## E001 · Piloto 20M no Kaggle T4 x2

- **Hipótese:** o piloto de ~20M treina em uma sessão do Kaggle com fp16, sem perda `NaN`.
- **Config:** `configs/piloto-20m.yaml` · **Semente:** 42 · **Commit:** 2a0f7ff
- **Comando:** `notebooks/piloto-kaggle.ipynb`, com **Save & Run All**
- **Tokens treinados:** 400M (configurados) · **Tokens/s:** ~83 mil (estimado a partir do tempo)
- **Tempo de treino:** 80 min (relatório) · sessão inteira, com preparação: ~100 min
- **Tempo por bilhão de tokens:** ~3,3 h (estimado)
- **Perplexidade no texto separado:** 30,21
- **Conclusão:** hipótese confirmada. O fp16 com GradScaler e o DDP em 2 GPUs funcionaram de primeira, e uma sessão de 12 h comporta com folga o piloto. Esta é a referência para o E002: a GTX precisa chegar a menos de 2% de 30,21 (entre 29,6 e 30,8).

## E002 · Piloto 20M na GTX 1080 (fp32)

- **Hipótese:** o piloto cabe em 8 GB em fp32, com perplexidade a menos de 2% da obtida no E001.
- **Config:** `configs/piloto-20m.yaml` · **Semente:** 42 · **Commit:** ______
- **Comando:** `bash scripts/run.sh --config configs/piloto-20m.yaml`
- **Tokens treinados:** ______ · **Tokens/s:** ______ · **Memória de pico:** ______
- **Tempo por bilhão de tokens:** ______ h
- **Perplexidade no texto separado:** ______
- **Conclusão:** a preencher.

## E003 · Piloto 20M na RTX (bf16)

- **Hipótese:** com bf16, a RTX é a máquina local mais rápida por bilhão de tokens.
- **Modelo exato da GPU:** ______ (bf16 pede série 30 ou mais nova; na série 20 o código usa fp16)
- **Config:** `configs/piloto-20m.yaml` · **Semente:** 42 · **Commit:** ______
- **Comando:** `bash scripts/run.sh --config configs/piloto-20m.yaml`
- **Tokens treinados:** ______ · **Tokens/s:** ______ · **Memória de pico:** ______
- **Tempo por bilhão de tokens:** ______ h
- **Perplexidade no texto separado:** ______
- **Conclusão:** a preencher.
