---
language:
- pt
license: apache-2.0
library_name: transformers
pipeline_tag: text-generation
tags:
- portuguese
- brazilian-portuguese
- from-scratch
- mesh
---

# MESH Language-001

**Um modelo de linguagem pequeno, aberto e em português, treinado do zero e de forma reproduzível.**

[Código e dados](https://github.com/tigols/mesh-language) · [Como participar](https://github.com/tigols/mesh-language#readme)

## Em uma frase

Você escreve o começo de um texto em português e o modelo continua. Ele não conversa e não segue instruções.

## Experimente em 3 jeitos

| Jeito | Precisa de | Tempo até o primeiro texto |
|---|---|---|
| **No navegador** | Nada, só abrir o link | Cerca de 1 minuto (baixa ~130 MB na primeira vez) |
| **Ollama ou LM Studio** | Um desses programas instalado | Cerca de 2 minutos |
| **Python** | Python com `transformers` | Cerca de 5 minutos |

```bash
ollama run hf.co/ORG/mesh-language-001-GGUF
```

```python
from transformers import pipeline
gerar = pipeline("text-generation", model="ORG/mesh-language-001")
print(gerar("O Brasil é um país", max_new_tokens=60)[0]["generated_text"])
```

## Bom para e não use para

| ✅ Bom para | ❌ Não use para |
|---|---|
| Aulas sobre como um modelo de linguagem funciona | Conversar ou seguir instruções |
| Teses que precisam de um modelo aberto e reproduzível | Buscar fatos: ele inventa com frequência |
| Ponto de partida para ajuste fino num domínio | Decisões médicas, jurídicas ou financeiras |
| Rodar sem internet num notebook comum | Textos em outras línguas |

## Ficha técnica

| Item | Valor |
|---|---|
| Arquitetura | Decoder-only no estilo Llama (RoPE, RMSNorm, SwiGLU), 12 camadas, dimensão 768 |
| Parâmetros | ~125 milhões |
| Tokenizer | BPE de 32 mil tokens, treinado no próprio corpus |
| Contexto | 1.024 tokens |
| Dados | Recorte de ~5 bilhões de tokens do GigaVerbo e Wikipedia em português ([DATA.md](https://github.com/tigols/mesh-language/blob/HEAD/DATA.md)) |
| Licença dos pesos | Apache 2.0, inclusive para uso comercial |

## Resultados

| Benchmark | MESH Language-001 | Tucano-160m (linha de base) |
|---|---|---|
| Perplexidade em texto separado | a medir | a medir |
| Benchmarks em português | a medir | a medir |

Toda corrida pode ser reproduzida com `scripts/run.sh`. Reproduções feitas por outras pessoas ficam listadas em [CONTRIBUTORS.md](https://github.com/tigols/mesh-language/blob/HEAD/CONTRIBUTORS.md).

## Limitações e riscos

O modelo é pequeno e aprende o que estava nos dados, inclusive vieses. Os dados passaram por filtros de CPF, e-mail e telefone, mas nenhum filtro é perfeito. Se encontrar um dado pessoal ou um texto ofensivo, [conte no GitHub](https://github.com/tigols/mesh-language/issues): respondemos em até 48 horas.

## Quem fez

Treinado por dois fundadores no Brasil e pelos colaboradores listados em [CONTRIBUTORS.md](https://github.com/tigols/mesh-language/blob/HEAD/CONTRIBUTORS.md). Quer entrar nessa lista? [Veja como participar](https://github.com/tigols/mesh-language#readme).

## Como citar

```bibtex
@misc{mesh_language_001,
  title  = {MESH Language-001: um modelo de linguagem aberto em português},
  author = {MESH contributors},
  year   = {2027},
  url    = {https://huggingface.co/ORG/mesh-language-001}
}
```
