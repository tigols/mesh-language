# Treinar em duas casas com DiLoCo

Cada máquina treina sozinha por alguns minutos (uma rodada). Depois as duas trocam o que mudou, fazem a mesma conta e recomeçam do mesmo ponto. Ninguém coordena ninguém. A cada rodada cada casa envia e baixa cerca de 80 MB (piloto de 20M).

Rode tudo na pasta do repositório, com o ambiente do [guia de instalação](README.md) ativo.

## 1. Antes, uma vez só

1. Cada casa roda o piloto sozinha até o fim (`scripts/run.ps1` ou `scripts/run.sh`). Isso prepara os dados e mostra a velocidade: o `tokens_per_sec` das últimas linhas de `runs/piloto-20m/metrics.jsonl`.
2. Criem uma **organização** gratuita no Hugging Face e entrem os dois nela. Repositório pessoal não aceita um segundo colaborador.
3. Em cada casa: `hf auth login`, com um token de escrita. Nunca colem o token em issues ou conversas.

Nos comandos abaixo, `SHARE` é `hf://SUA-ORG/mesh-rodadas`. O repositório é criado sozinho e é público: os pesos de cada rodada ficam disponíveis para qualquer pessoa conferir.

## 2. O mesmo tokenizer nas duas casas

A casa 0 publica:

```
python -m mesh.diloco --config configs/piloto-20m.yaml --share SHARE --run e005 --tokenizer publish
```

A casa 1 baixa e refaz a tokenização:

```
python -m mesh.diloco --config configs/piloto-20m.yaml --share SHARE --run e005 --tokenizer fetch
python -m mesh.data --config configs/piloto-20m.yaml --stage tokenize
```

## 3. Quantos passos cada casa dá por rodada

A casa mais lenta (GTX 1650) usa `--steps 50`. A mais rápida (GTX 1080) usa `50 × (velocidade dela ÷ velocidade da lenta)`, arredondado. Pela ficha técnica a 1080 deve ser umas 3 vezes mais rápida, o que dá `--steps 150`, mas usem a velocidade medida.

A parte da casa rápida nos 400 milhões de tokens é `400.000.000 × passos dela ÷ soma dos passos`. No exemplo, 300.000.000.

## 4. E004, o controle

A casa rápida treina sozinha só a parte dela:

```
python -m mesh.diloco --config configs/piloto-20m.yaml --solo 300000000
```

## 5. Ensaio de 15 minutos

Façam um ensaio com o modelo minúsculo antes do teste de verdade. Preparem os dados de `configs/teste-cpu.yaml` nas duas casas e rodem, na casa 0 e na casa 1:

```
python -m mesh.diloco --config configs/teste-cpu.yaml --share SHARE --run ensaio --worker 0 --steps 20
python -m mesh.diloco --config configs/teste-cpu.yaml --share SHARE --run ensaio --worker 1 --steps 20
```

No meio, fechem o terminal de uma casa e rodem o mesmo comando de novo. A outra deve esperar e as duas devem terminar com a mesma perplexidade.

## 6. E005, o teste de verdade

Casa 0 (a mais lenta):

```
python -m mesh.diloco --config configs/piloto-20m.yaml --share SHARE --run e005 --worker 0 --steps 50
```

Casa 1:

```
python -m mesh.diloco --config configs/piloto-20m.yaml --share SHARE --run e005 --worker 1 --steps 150
```

No fim, cada casa mostra o relatório e o grava em `runs/piloto-20m/diloco/e005/worker*/relatorio.txt`. As duas perplexidades devem ser iguais ou quase iguais (a avaliação pode variar um pouco entre placas).

## Se algo der errado

- **Caiu a luz ou a internet:** rode o mesmo comando. Ele continua da última rodada terminada.
- **"está com ... diferente":** as casas não estão no mesmo commit, config ou tokenizer. Corrijam e usem um `--run` novo (`e005b`).
- **"chegou a pesos diferentes":** o programa para por segurança. Abram uma issue com as duas mensagens.
- **Disco:** cada rodada deixa cerca de 160 MB no cache do Hugging Face. Com 30 rodadas, separem 6 GB.

## Segurança

Só entrem na organização pessoas em quem vocês confiam: quem escreve no repositório influencia o modelo. Os pesos trocados usam o formato `safetensors`, que não executa código, e o programa recusa formato errado, NaN e infinito. Isso não protege contra um participante mal-intencionado. Antes de abrir para desconhecidos, falta validar as contribuições.
