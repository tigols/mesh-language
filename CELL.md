# Cell Charter · Language-001

A MESH é uma rede de comunidades, chamadas Cells, que treinam modelos de IA abertos. Esta é a primeira Cell.

## Missão

Treinar do zero um modelo de linguagem pequeno, aberto e em português, de um jeito que outra pessoa consiga reproduzir.

Plano: um piloto de cerca de 20 milhões de parâmetros. Depois, um modelo de cerca de 125 milhões de parâmetros, com 5 bilhões de tokens se houver computação e no mínimo 2,5 bilhões.

## Leads

| Papel | Área | Nome |
|---|---|---|
| F1 | Modelo e pesquisa | ________________ |
| F2 | Infraestrutura e avaliação | ________________ |

Os dois fundadores definem entre si quem é F1 e quem é F2.

## Critério de publicação

O modelo é publicado quando as duas condições valem:

1. Supera o [Tucano-160m](https://huggingface.co/TucanoBR/Tucano-160m) (Apache 2.0) em pelo menos um benchmark em português.
2. Outra pessoa reproduziu a corrida, com perplexidade a menos de 2% da oficial.

## Dados permitidos

- Só entram no treino fontes cuja licença permite distribuir os pesos sob Apache 2.0, inclusive para uso comercial.
- Fonte com licença não conferida fica marcada no [DATA.md](DATA.md). Ela precisa ser conferida antes da publicação dos pesos.
- Fontes não comerciais ficam fora do treino. Exemplo: o Corpus Carolina (CC BY-NC-SA 4.0).
- Dados pessoais são filtrados. O que o filtro deixar passar é removido quando alguém avisar.

## Como decidimos

1. Mudança relevante vira uma RFC curta em [`docs/rfcs/`](docs/rfcs/): problema, proposta, alternativas.
2. Há um prazo para comentários.
3. Quem lidera a área decide. Temas de missão exigem os dois fundadores.
4. O porquê da decisão fica escrito na própria RFC, inclusive quando a proposta é recusada.

A primeira é a RFC 0001, sobre a [base de código](docs/decisao-base-de-codigo.md).

## Contribuições

Toda contribuição de código usa o DCO (Developer Certificate of Origin). Não há CLA. Código e pesos usam Apache 2.0. Veja o [CONTRIBUTING.md](CONTRIBUTING.md).

Para quem não programa, as tarefas estão no [README.md](README.md). Os créditos ficam no [CONTRIBUTORS.md](CONTRIBUTORS.md).

## Fork e saída

Qualquer pessoa pode copiar o projeto e seguir outro caminho, nos termos da Apache 2.0. Não é preciso pedir permissão. O nome MESH não vem junto com a licença.

Qualquer pessoa pode sair quando quiser. O que ela já contribuiu continua no projeto sob a mesma licença, e o crédito permanece.

## Ciclo de trabalho (2 semanas)

1. **Hipótese:** uma issue diz o que esperamos e como medir.
2. **Experimento:** config versionado no repositório e semente fixa.
3. **Resultado:** registrado no [EXPERIMENTS.md](EXPERIMENTS.md), com o comando e o commit usados.
4. **Revisão:** outra pessoa lê e questiona.
5. **Destino:** entra na receita ou fica registrado como resultado negativo.
