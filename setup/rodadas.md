# Rodadas por tempo: um computador fica ligado, outros entram quando quiserem

O computador **base** treina em rodadas de 30 minutos e nunca espera ninguém. Um **convidado** baixa os pesos mais recentes, treina alguns minutos, entrega a diferença e repete. Pode ser fechado a qualquer momento.

A junção é a média das mudanças, ponderada pelos tokens de cada máquina (DiLoCo com taxa externa 1 e sem momentum externo). Numa rodada sem convidados, o resultado é o treino comum. Para corridas com máquinas fixas, veja [diloco.md](diloco.md).

## Base (o computador que fica ligado)

Precisa de 25 GB livres, `hf auth login` com permissão de escrita na organização e a suspensão desligada.

```powershell
powercfg /change standby-timeout-ac 0
powershell -ExecutionPolicy Bypass -File scripts\viagem.ps1
```

Para parar, Ctrl+C. O mesmo comando continua da última rodada fechada.

## Convidado (notebook)

Instale como no [README](README.md) (PyTorch atual em CPU), rode `hf auth login` e, depois que a base tiver começado:

```powershell
python -m mesh.diloco --config configs/convidado-125m.yaml --share hf://mesh-network/mesh-rodadas --run viagem --tokenizer fetch
python -m mesh.data --config configs/convidado-125m.yaml --stage tokenize
python -m mesh.rodadas --config configs/convidado-125m.yaml --share hf://mesh-network/mesh-rodadas --run viagem --entrar notebook --cpu
```

Cada ciclo baixa e envia cerca de 250 MB em cada sentido. Use Wi-Fi.

Com uma placa de 12 GB ou mais (RTX 3060, por exemplo), troque o config por `configs/convidado-gpu-125m.yaml`, use um nome próprio em `--entrar` e tire o `--cpu`.

## Onde ver

Em qualquer máquina com o repositório, sem precisar de token:

```bash
python -m mesh.status
```

Mostra o modelo, a barra de progresso, a rodada em andamento e as entregas que esperam a junção. Os participantes da última rodada aparecem quando o computador base roda com esta versão do código.

- Na base: a linha `Rodada N fechada com notebook` e o arquivo `runs\language-001-125m\rodadas\viagem\base\rodadas.jsonl`.
- No Hugging Face: o repositório `mesh-network/mesh-rodadas` (público).
