<div align="center">

# MESH Language-001

**Um modelo de linguagem aberto, em português, construído junto.**

Intelligence is better when built together.

[Leia o manifesto da MESH](MANIFESTO.md)

![Status](https://img.shields.io/badge/fase-piloto%2020M-2f6bff)
![Licença](https://img.shields.io/badge/licen%C3%A7a-Apache%202.0-0b1640)
![Custo para você](https://img.shields.io/badge/custo%20para%20voc%C3%AA-R%24%200-1f9d55)
![Resposta](https://img.shields.io/badge/resposta-at%C3%A9%2048h-7b5cff)

</div>

---

## Você chegou. E agora?

Você acabou de aceitar os termos no site da MESH. Este é o seu passo a passo.
Leva **cerca de 30 minutos do seu tempo**, não precisa de GPU, não precisa saber git e não custa nada.

```mermaid
flowchart LR
    A["1. Escolha<br/>uma tarefa"] --> B["2. Abra o<br/>notebook pronto"]
    B --> C["3. Clique em<br/>Save & Run All"]
    C --> D["4. Cole o resultado<br/>no formulário"]
    D --> E["5. Receba resposta<br/>em até 48h"]
    E --> F["6. Seu nome no<br/>modelo publicado"]
    style A fill:#2f6bff,color:#fff,stroke:none
    style F fill:#7b5cff,color:#fff,stroke:none
```

---

## O que você fornece, o que você clica, o que você recebe

| | Você fornece | Você clica | Você recebe |
|---|---|---|---|
| **Antes** | Uma conta no GitHub e uma no Kaggle (gratuitas) | — | — |
| **Durante** | 30 minutos de atenção | **Save & Run All** no notebook | Um relatório pronto para copiar |
| **Depois** | O relatório colado no formulário | **Enviar** no formulário | Resposta de um fundador em até 48h |
| **No fim** | — | — | Seu nome no `CONTRIBUTORS.md` e na página do modelo no Hugging Face |

> **O que a MESH não pede:** dinheiro, seu cartão, seu computador ligado à noite ou dados pessoais além do seu usuário do GitHub.
>
> **O que a MESH ainda não oferece:** pagamento. Hoje oferecemos aprendizado, trabalho real num modelo real e crédito público.

---

## Passo 1 · Escolha sua tarefa

Escolha **uma**. Se estiver em dúvida, fique com a recomendada.

| Tarefa | Seu tempo | Precisa de | Começar |
|---|---|---|---|
| ⭐ **Reproduzir o piloto** (recomendada) | 20 min + 1 a 2 h de espera | GitHub + Kaggle com telefone verificado | [Abrir tarefa](https://github.com/tigols/mesh-language/issues?q=label%3Areproducao) |
| Conferir a licença de uma fonte de dados | 30 min | GitHub | [Abrir tarefa](https://github.com/tigols/mesh-language/issues?q=label%3Adados) |
| Avaliar 20 textos gerados pelo modelo | 30 min | GitHub + português fluente | [Abrir tarefa](https://github.com/tigols/mesh-language/issues?q=label%3Aavaliacao) |

## Passo 2 · Abra o notebook

**[→ Abrir o notebook no Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/tigols/mesh-language/blob/main/notebooks/piloto-kaggle.ipynb)**

Se o notebook não aparecer, crie um notebook no Kaggle e use **File → Import Notebook → GitHub** com `tigols/mesh-language`. Você não instala nada.

## Passo 3 · Rode

1. No painel da direita, em **Accelerator**, escolha **GPU T4 x2**.
2. Clique em **Save Version** → **Save & Run All (Commit)**.
3. Pode fechar o navegador. O Kaggle avisa quando terminar.

## Passo 4 · Envie o resultado

No fim do notebook aparece um bloco assim:

```text
MESH · relatório de reprodução
modelo: language-001-piloto-20m
perplexidade: 00.00
tempo: 00 min
gpu: T4 x2
```

Copie esse bloco e cole no formulário:

**[→ Enviar minha reprodução](https://github.com/tigols/mesh-language/issues/new?template=reproducao.yml)**

Travou no meio? Use o mesmo formulário e escolha **"Travei e preciso de ajuda"**. Isso também conta como contribuição.

## Passo 5 · Receba a resposta

Um dos fundadores responde **em até 48 horas**, com uma de duas notícias:

- ✅ **Confirmado:** sua perplexidade ficou a menos de 2% da corrida oficial.
- 🔍 **Diferença encontrada:** vamos investigar juntos. Você recebe o crédito do mesmo jeito.

## Passo 6 · Seu nome no modelo

Você entra no [`CONTRIBUTORS.md`](CONTRIBUTORS.md) e na página do modelo no Hugging Face, com o tipo da sua contribuição e o link para ela.

---

<div align="center">

**Gostou?** A resposta do passo 5 já vem com uma sugestão de próxima tarefa.

[Contribuidores](CONTRIBUTORS.md) · [Licença Apache 2.0](LICENSE)

</div>
