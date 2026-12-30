# Treinar em várias máquinas com DiLoCo

Cada máquina treina sozinha por alguns minutos (uma rodada). Depois todas trocam o que mudou, fazem a mesma conta e recomeçam do mesmo ponto. Ninguém coordena ninguém. No primeiro teste são duas máquinas:

| `--worker` | Placa | Precisão | `--steps` (a confirmar pela velocidade medida) |
|---|---|---|---|
| 0 | GTX 1080 8 GB | fp32 | 50 |
| 1 | RTX 3060 12 GB | bf16 | 120 |

Cada uma envia e baixa cerca de 80 MB por rodada no piloto de 20M. O programa aceita mais máquinas (`--workers`), mas **todas esperam por todas**: só entre no DiLoCo quem puder olhar o computador e rodar de novo se cair. Quem só pode deixar rodando ajuda melhor com o piloto sozinho (E003), que não trava ninguém.

## 1. Antes, uma vez só

1. Cada máquina prepara os dados e mede a velocidade: rode o piloto (inteiro, ou só com `mesh.train --max-steps 30`) e anote o `tokens_per_sec` das últimas linhas de `runs/piloto-20m/metrics.jsonl`.
2. Criem uma **organização** gratuita no Hugging Face. Cada pessoa cria a própria conta e é convidada com papel **write**. Repositório pessoal não aceita outros colaboradores.
3. Em cada máquina: `hf auth login`, com um token de escrita. Nunca colem o token em issues ou conversas.

Nos comandos abaixo, `SHARE` é `hf://SUA-ORG/mesh-rodadas`. O repositório é criado sozinho e é público: os pesos de cada rodada ficam disponíveis para qualquer pessoa conferir.

## 2. O mesmo tokenizer em todas

A casa 0 publica:

```
python -m mesh.diloco --config configs/piloto-20m.yaml --share SHARE --run e005 --tokenizer publish
```

As outras baixam e refazem a tokenização:

```
python -m mesh.diloco --config configs/piloto-20m.yaml --share SHARE --run e005 --tokenizer fetch
python -m mesh.data --config configs/piloto-20m.yaml --stage tokenize
```

## 3. Quantos passos cada máquina dá por rodada

A mais lenta (GTX 1080) usa `--steps 50`. A mais rápida usa `50 × (velocidade dela ÷ velocidade da lenta)`, arredondado. O 120 da tabela vem das velocidades medidas no piloto: cerca de 58.800 tokens/s na 3060 e 24.400 na 1080.

A parte de uma máquina nos 400 milhões de tokens é `400.000.000 × passos dela ÷ soma dos passos`. No exemplo, a RTX 3060 faz `400.000.000 × 120 ÷ 170`, cerca de 282.000.000.

## 4. E004, o controle

A máquina mais rápida (RTX 3060) treina sozinha só a parte dela:

```
python -m mesh.diloco --config configs/piloto-20m.yaml --solo 282000000
```

## 5. Ensaio de 15 minutos

Façam um ensaio com o modelo minúsculo antes do teste de verdade. Preparem os dados de `configs/teste-cpu.yaml` em todas e rodem, cada uma com o seu número:

```
python -m mesh.diloco --config configs/teste-cpu.yaml --share SHARE --run ensaio --worker N --steps 20
```

No meio, fechem o terminal de uma máquina e rodem o mesmo comando de novo. As outras devem esperar e todas devem terminar com a mesma perplexidade.

## 6. E005, o teste de verdade

Cada máquina roda o seu comando:

```
python -m mesh.diloco --config configs/piloto-20m.yaml --share SHARE --run e005 --worker 0 --steps 50
python -m mesh.diloco --config configs/piloto-20m.yaml --share SHARE --run e005 --worker 1 --steps 120
```

No fim, cada máquina mostra o relatório e o grava em `runs/piloto-20m/diloco/e005/worker*/relatorio.txt`. As perplexidades devem ser iguais ou quase iguais (a avaliação pode variar um pouco entre placas).

## Se algo der errado

- **Caiu a luz ou a internet:** rode o mesmo comando. Ele continua da última rodada terminada.
- **"está com ... diferente":** as máquinas não estão no mesmo commit, config ou tokenizer. Corrijam e usem um `--run` novo (`e005b`).
- **"chegou a pesos diferentes":** o programa para por segurança. Abram uma issue com as mensagens.
- **Disco:** cada rodada deixa cerca de 240 MB no cache do Hugging Face. Separem 6 GB.

## Segurança

Só entrem na organização pessoas em quem vocês confiam: quem escreve no repositório influencia o modelo. Os pesos trocados usam o formato `safetensors`, que não executa código, e o programa recusa formato errado, NaN e infinito. Isso não protege contra um participante mal-intencionado. Antes de abrir para desconhecidos, falta validar as contribuições.

## 7. E007: o 125M em menos de 3 dias (o teste da MESH)

A meta é treinar o modelo de 125M (2,5 bilhões de tokens) com a GTX 1080 e a RTX 3060 juntas em **menos de 72 horas de relógio**. Só comece depois do E005 dar certo.

### 7.1. Medir antes (E006)

Nas duas máquinas, rode os comandos do topo de [`configs/medir-125m.yaml`](../configs/medir-125m.yaml). Somem os `tokens_per_sec` das duas. A RTX 3060 sozinha mediu 16.071, o que já dá 43 horas. Por isso, para a corrida a duas valer a pena, **a soma precisa passar de 18.000** (ser mais rápida que a 3060 sozinha, mesmo com 10% do tempo parado).

### 7.2. Preparar

Cada máquina precisa de uns 20 GB livres e de 1 a 3 horas para preparar os dados. Igualem o tokenizer (seção 2), com `--config configs/language-001-125m.yaml --run e007`, e só então tokenizem.

### 7.3. Rodar

Desliguem a suspensão (`powercfg /change standby-timeout-ac 0`), fechem jogos e usem o script, que reinicia sozinho se o programa cair:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\diloco.ps1 --config configs\language-001-125m.yaml --share SHARE --run e007 --worker 0 --steps 25 --half
powershell -ExecutionPolicy Bypass -File scripts\diloco.ps1 --config configs\language-001-125m.yaml --share SHARE --run e007 --worker 1 --steps 90 --half
```

A primeira linha é a da 1080 e a segunda a da 3060. O 90 vem das velocidades medidas no E006: `25 × (16.071 ÷ 4.482)`. O `--half` tem de estar nas duas.

Cada rodada deve levar perto de 50 minutos, são umas 42 rodadas, e cada máquina envia cerca de 250 MB por rodada. Uma queda perde no máximo a rodada em curso.

### 7.4. Depois

O relatório mostra a linha `relógio`, que é o número que vale. Quando **as duas** máquinas terminarem, apaguem os pesos das rodadas para liberar o espaço no Hugging Face (não tem volta):

```
python -m mesh.diloco --config configs/language-001-125m.yaml --share SHARE --run e007 --cleanup
```
