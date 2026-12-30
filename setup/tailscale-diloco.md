# Conectar as duas casas com Tailscale

Preparação para o experimento de treino distribuído das **semanas 5 a 7**. O código DiLoCo está em `mesh/diloco.py` e troca as rodadas pelo Hugging Face, sem precisar do Tailscale: veja o [guia](diloco.md). Este guia é a alternativa de conexão direta e a medição da rede.

O DiLoCo treina cada máquina separadamente por muitos passos e sincroniza os pesos de tempos em tempos. Por isso dá para tentar pela internet de casa, e a banda de **upload** pesa bastante.

## 1. Instalar

Nas duas máquinas:

- Windows: instalador em [tailscale.com/download](https://tailscale.com/download).
- Linux: `curl -fsSL https://tailscale.com/install.sh | sh` e depois `sudo tailscale up`.

O plano gratuito pessoal é suficiente para duas máquinas. Cada pessoa entra com a própria conta. Quem for dono de uma máquina a compartilha com a outra pessoa em [login.tailscale.com/admin/machines](https://login.tailscale.com/admin/machines), opção **Share**. Não compartilhe senhas nem chaves.

## 2. Ver os IPs

```bash
tailscale ip -4
tailscale status
```

Os endereços começam com `100.`. Nos comandos abaixo, `100.x.y.z` é o IP da **outra** máquina. Não publique os IPs em issues.

## 3. Latência

```bash
ping 100.x.y.z
tailscale ping 100.x.y.z
```

No Linux, use `ping -c 20`. No `tailscale ping`, veja se a resposta diz `via` um endereço IP (conexão direta) ou `via DERP` (passa por um servidor intermediário e é mais lenta). Se ficar em DERP, anote isso.

## 4. Banda

Instale o `iperf3` nas duas máquinas. No Ubuntu: `sudo apt install iperf3`. No Windows: `winget search iperf3` e instale o pacote listado.

Na máquina A (servidor):

```bash
iperf3 -s
```

Na máquina B:

```bash
iperf3 -c 100.x.y.z -t 30        # B envia para A (upload de B)
iperf3 -c 100.x.y.z -t 30 -R     # A envia para B (upload de A)
```

Se o Windows perguntar sobre o firewall, permita o `iperf3` nas redes privadas. Com WSL2, faça o teste direto no Windows, onde o Tailscale está instalado.

Meça com as duas casas sem downloads ou chamadas de vídeo em andamento e repita em outro horário.

## 5. Anotar no EXPERIMENTS.md

Se o arquivo ainda não existir, crie na raiz do repositório.

```markdown
## Rede Tailscale: GTX 1080 e GTX 1650

| Data e hora | Conexão (direta ou DERP) | Latência média (ms) | Upload 1080 (Mbit/s) | Upload 1650 (Mbit/s) | Observação |
|---|---|---|---|---|---|
| | | | | | |
```

## Referência para os números

Um checkpoint só com os pesos do modelo de 125M em fp32 tem cerca de 500 MB, ou 4.000 Mbit. A 300 Mbit/s, cada envio leva uns 13 segundos no melhor caso. Use o valor medido para escolher de quantos em quantos passos sincronizar.
