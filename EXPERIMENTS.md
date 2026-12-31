# Diário de experimentos

Uma entrada por experimento, mesmo quando dá errado. Antes de rodar, escreva a hipótese. Depois, o resultado. O ciclo está no [CELL.md](CELL.md).

**O número que decide o cronograma é o tempo por bilhão de tokens.**

Os tokens por segundo aparecem no log do treino e em `metrics.jsonl`, na pasta da corrida. No Windows sem WSL, troque `run.sh` pelos comandos do [setup/README.md](setup/README.md).

`horas por bilhão = 1.000.000.000 / tokens por segundo / 3600`

## Resumo

| ID | Máquina | Precisão | Tokens/s | Horas por bilhão de tokens | Situação |
|---|---|---|---|---|---|
| E000 | CPU | fp32 | | | planejado |
| E001 | Kaggle T4 x2 | fp16 | ~83 mil (estimado) | ~3,3 h | concluído, perplexidade 30,21 |
| E002 | GTX 1080 8 GB | fp32 | ~24.400 | ~11,7 h | concluído, perplexidade 30,23 |
| E003 | GTX 1650 4 GB | fp32 | | | planejado |
| E004 | RTX 3060 sozinha, só a parte dela | bf16 | | | planejado |
| E005 | DiLoCo, GTX 1080 + RTX 3060 | fp32 e bf16 | | | planejado |
| E006 | Velocidade no 125M: GTX 1080 e RTX 3060 | fp32 e bf16 | 4.482 + 16.071 tokens/s | | concluído |
| E007 | DiLoCo do 125M, GTX 1080 + RTX 3060 | fp32 e bf16 | | | planejado |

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
- **Config:** `configs/piloto-20m.yaml` · **Semente:** 42 · **Commit:** não anotado (a corrida foi retomada de checkpoint, com correções até o 66634d2)
- **Comando:** `scripts/run.ps1 -Config configs\piloto-20m.yaml` (Windows)
- **Tokens treinados:** 400M (configurados) · **Tokens/s:** ~24.400 (medido no `metrics.jsonl`, passos 3010 a 3050) · **Memória de pico:** não medida
- **Tempo de treino:** 280 min (relatório)
- **Tempo por bilhão de tokens:** ~11,4 h
- **Perplexidade no texto separado:** 30,23
- **Conclusão:** reprodução bem-sucedida. A diferença para o E001 é de 0,02 (menos de 0,1%), dentro da faixa de 29,6 a 30,8, em outra máquina, outro sistema e outra precisão. A placa caiu uma vez quando um jogo disputou a memória, e a corrida foi retomada.

## E003 · Piloto 20M na GTX 1650 (fp32)

- **Hipótese:** o piloto cabe em 4 GB em fp32, sem `NaN`, a cerca de um terço da velocidade da GTX 1080 (estimativa pela ficha técnica).
- **Modelo da GPU:** GTX 1650, 4 GB
- **Config:** `configs/piloto-20m.yaml` · **Semente:** 42 · **Commit:** ______
- **Opcional, deixar rodando:** `scripts/run.ps1` ou `scripts/run.sh` até o fim (estimativa de 14 h; se cair, o mesmo comando retoma). Não trava os outros experimentos.
- **Tokens treinados:** ______ · **Tokens/s:** ______ · **Memória de pico:** ______
- **Tempo por bilhão de tokens:** ______ h
- **Perplexidade no texto separado:** ______
- **Conclusão:** a preencher.

## E004 · Controle: a RTX 3060 sozinha com a parte dela

- **Hipótese:** treinando só a parte dos tokens que lhe cabe no E005, a RTX 3060 fica com perplexidade pior que a do E005.
- **Comando:** `python -m mesh.diloco --config configs/piloto-20m.yaml --solo TOKENS` ([guia](setup/diloco.md))
- **Commit:** ______ · **Tokens:** ______ · **Perplexidade:** ______
- **Conclusão:** a preencher.

## E005 · DiLoCo entre duas máquinas

- **Hipótese:** duas máquinas, trocando pesos só a cada rodada, treinam o piloto com perplexidade até 5% pior que a do E001.
- **Comando:** `python -m mesh.diloco` com `--worker 0` e `--worker 1` ([guia](setup/diloco.md))
- **Régua, fixada antes de rodar:**
  - **Sucesso:** perplexidade até 31,7, melhor que o E004, as duas máquinas contribuem e menos de 10% do tempo parado (envio e espera).
  - **Parcial:** termina e cumpre só parte do sucesso: fica até 31,7 sem ganhar do E004, ou ganha do E004 mas passa de 31,7, fica 10% ou mais parado ou precisa de conserto na mão.
  - **Fracasso:** não termina em 3 tentativas, ou passa de 31,7 sem ganhar do E004. Publicar mesmo assim.
- **Commit:** ______ · **Passos por rodada:** ______ e ______ · **Rodadas:** ______
- **Perplexidade:** ______ · **Tempo:** ______ · **Parado:** ______ %
- **Conclusão:** a preencher.

## E006 · Velocidade no 125M: GTX 1080 e RTX 3060

- **Hipótese:** somadas, as duas placas passam de 10.500 tokens/s no 125M, o mínimo para 2,5 bilhões de tokens em menos de 72 h com folga de 10%.
- **Config:** `configs/medir-125m.yaml` (20 passos) · **Commit:** ______
- **No piloto de 20M (não vale para a meta):** RTX 3060 com 58.736 tokens/s no passo 30, em bf16 (30/12/2026). GTX 1080 com ~24.400, medido no E002.
- **Tokens/s no 125M:** 1080 4.482 (fp32) · 3060 16.071 (bf16), ambos no passo 20, em 30/12/2026 · **Soma:** 20.553
- **Horas previstas, juntas:** 34 sem parar, 38 com 10% parado · **só a 3060:** 43
- **Conclusão:** hipótese original confirmada (mais de 10.500) e o novo mínimo de 18.000 também. O ganho esperado sobre a 3060 sozinha é pequeno, entre 1,15 e 1,25 vez.

## E007 · O 125M em duas máquinas (teste da MESH funcionando)

- **Hipótese:** com DiLoCo, a GTX 1080 e a RTX 3060 treinam o 125M (2,5 bilhões de tokens) em menos de 72 h.
- **Comando:** `scripts/diloco.ps1` com `--half` ([guia](setup/diloco.md), seção 7)
- **Régua, fixada antes de rodar:**
  - **Sucesso:** termina em menos de 72 h de relógio, as duas máquinas contribuem, chegam a pesos idênticos e gastam menos tempo do que a 3060 sozinha gastaria (pela velocidade do E006).
  - **Parcial:** termina, mas em mais de 72 h ou com conserto na mão.
  - **Fracasso:** não termina, ou demora mais que a 3060 sozinha.
  - **O que este teste não mede:** a perda de qualidade do DiLoCo no 125M, porque não há corrida de uma máquina só para comparar. A qualidade é conferida no piloto (E005). O critério de publicação do [CELL.md](CELL.md) continua valendo.
- **Commit:** ______ · **Passos por rodada:** ______ e ______ · **Rodadas:** ______
- **Horas de relógio:** ______ · **Parado:** ______ % · **Perplexidade:** ______
- **Conclusão:** a preencher.

## E008 · 125M em rodadas por tempo, com convidado (31/12/2026)

- **Montagem:** GTX 1080 como base (`scripts/viagem.ps1`, rodadas de 30 min) e o notebook entrando de vez em quando, em CPU ([guia](setup/rodadas.md)).
- **Régua, fixada antes de rodar:**
  - **Sucesso:** 3 dias sem ninguém mexer, com rodadas fechando até o fim, e pelo menos uma entrega do notebook aceita.
  - **Parcial:** precisou de conserto, parou antes mas retomou do ponto certo, ou nenhuma entrega foi aceita.
  - **Fracasso:** perdeu o progresso ou não retoma.
- **Esperado:** cerca de 1,1 bilhão dos 2,5 bilhões de tokens (a 1080 sozinha levaria 155 h). A contribuição do notebook é simbólica.
- **O que não mede:** ganho de velocidade nem qualidade do DiLoCo.
- **Rodadas:** ______ · **Tokens:** ______ · **Entregas do convidado:** ______ · **Perda final:** ______
- **Conclusão:** a preencher.

