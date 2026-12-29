# RFC 0001 · Base de código do treino

**Status:** proposta, aguardando aprovação de F1.

## Problema

Precisamos treinar um piloto de ~20M e depois um modelo de ~125M parâmetros em GPUs modestas: 2x T4 no Kaggle, uma GTX 1080 de 8 GB, uma RTX de 16 GB e, se houver acesso, o cluster da universidade. O orçamento é R$ 0.

## Proposta

Um laço de treino próprio e pequeno, inspirado no nanoGPT, usando `transformers.LlamaForCausalLM` como arquitetura.

## Motivos

- A nanochat foi feita para 8x H100, com bf16, otimizador Muon e `torch.compile`. A GTX 1080 não tem bf16 e a T4, na prática, só tem fp16. Seriam muitas mudanças.
- O nanoGPT é simples, mas a arquitetura é GPT-2 e não exporta direto para o formato Llama.
- `LlamaForCausalLM` já traz RoPE, RMSNorm e SwiGLU. É compatível com Hugging Face, transformers.js, llama.cpp/GGUF e Ollama, que o [MODEL_CARD.md](../MODEL_CARD.md) promete.

## Riscos

- Pode ser um pouco mais lento que código otimizado. Vamos medir o tempo por bilhão de tokens no [EXPERIMENTS.md](../EXPERIMENTS.md).
- Passamos a depender do `transformers`. Fixamos a versão e testamos antes de atualizar.

## Alternativas consideradas

| Alternativa | Por que não |
|---|---|
| nanochat direto | Feita para hardware que não temos. Adaptar custa mais que escrever o laço. |
| nanoGPT direto | Arquitetura GPT-2. Precisaríamos trocar o modelo e a exportação. |
| Arquitetura Llama escrita do zero | Mais código para testar e um conversor para manter. |

## Decisão

A preencher por F1. Data: ____/____/______. Porquê: ______________________.
