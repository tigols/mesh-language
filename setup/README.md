# Instalação por máquina

Escolha a seção da sua máquina. Todos os comandos são executados na pasta do repositório.

| Máquina | Para que serve | Precisão | PyTorch |
|---|---|---|---|
| GTX 1080, 8 GB | treino e experimentos | fp32 | 2.14 com CUDA 12.6 |
| GTX 1650, 4 GB | treino do piloto | fp32 | 2.14 com CUDA 12.6 |
| RTX 3060, 12 GB | piloto e 125M | bf16 | 2.14 com CUDA 12.6 |
| Notebook com GPU de 2 GB | desenvolvimento e testes | fp32 em CPU | qualquer versão atual |

## Antes de começar

- Instale o [Git](https://git-scm.com/downloads) e o [Python 3.11 ou 3.12](https://www.python.org/downloads/). No Windows, marque "Add python.exe to PATH".
- Clone o repositório:

```bash
git clone https://github.com/tigols/mesh-language
cd mesh-language
```

## A. GTX 1080

### Por que uma versão fixa do PyTorch

A GTX 1080 é da geração Pascal. O PyTorch 2.14 é a última versão com pacotes prontos para ela (CUDA 12.6). A partir da 2.15, o `cu126` deixou de ser publicado. Não atualize o PyTorch nesta máquina. Fonte: [aviso oficial](https://dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15-drops-maxwell-pascal-volta/3432).

A GTX 1080 não tem bf16 e o fp16 é lento nela, por isso o treino usa fp32.

### A1. Windows nativo

1. Instale o driver NVIDIA mais recente disponível para a sua placa, pelo [site da NVIDIA](https://www.nvidia.com/drivers). Não é preciso instalar o CUDA Toolkit.
2. No PowerShell, confira que a placa aparece com `nvidia-smi`.
3. Crie o ambiente e instale:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch==2.14.* --index-url https://download.pytorch.org/whl/cu126
pip install -e .
```

Se o PowerShell bloquear a ativação, rode `Set-ExecutionPolicy -Scope Process RemoteSigned` e ative de novo. Se tiver o Python 3.11, use `py -3.11`.

4. Confira:

```powershell
python setup/check_env.py
python -m mesh.hardware
```

5. Teste pequeno. O Windows não tem `bash`, então rode os módulos em sequência, um de cada vez. Se um falhar, pare ali.

```powershell
python -m mesh.data --config configs/teste-cpu.yaml --stage sample
python -m mesh.tokenizer --config configs/teste-cpu.yaml
python -m mesh.data --config configs/teste-cpu.yaml --stage tokenize
python -m mesh.train --config configs/teste-cpu.yaml --resume auto
python -m mesh.evaluate --config configs/teste-cpu.yaml
```

Se o treino parar por limite de tempo (`max_hours`), rode `mesh.train` de novo antes de avaliar.

Ou rode tudo de uma vez com o script do PowerShell, que para no primeiro erro e grava o log em `runs\<nome>\run.log`:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run.ps1 -Config configs\teste-cpu.yaml
```

Para deixar o piloto rodando a noite toda, desligue a suspensão enquanto o computador estiver na tomada e rode o script:

```powershell
powercfg /change standby-timeout-ac 0
powershell -ExecutionPolicy Bypass -File scripts\run.ps1 -Config configs\piloto-20m.yaml
```

Se cair no meio, rode o mesmo comando de novo: as etapas prontas são puladas e o treino retoma do último checkpoint.

### A2. WSL2 (Ubuntu)

1. Instale o driver NVIDIA **no Windows**. Não instale driver de GPU dentro do WSL.
2. No PowerShell como administrador: `wsl --install -d Ubuntu-24.04`. Reinicie se pedir.
3. Dentro do Ubuntu:

```bash
nvidia-smi
sudo apt update && sudo apt install -y git python3-venv python3-pip
git clone https://github.com/tigols/mesh-language
cd mesh-language
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch==2.14.* --index-url https://download.pytorch.org/whl/cu126
pip install -e .
python -m mesh.hardware
bash scripts/run.sh --config configs/teste-cpu.yaml
```

O Ubuntu 24.04 já traz o Python 3.12. Clone dentro do WSL (em `~`), não em `/mnt/c`, que é bem mais lento.

As mesmas versões também estão em [`requirements-gtx1080.txt`](requirements-gtx1080.txt).

## B. GTX 1650 (4 GB)

Siga a seção A inteira, inclusive a mesma versão do PyTorch (`torch==2.14.*` com `cu126`). Usar a mesma versão nas duas casas tira uma diferença do caminho.

A 1650 treina em fp32, porque a série GTX 16 pode gerar `NaN` em fp16 ([relato](https://github.com/pytorch/pytorch/issues/58123)). O esperado em `python -m mesh.hardware` é `precisão: fp32`, e o micro-lote do piloto fica pequeno para caber em 4 GB. O modelo de 125M não é para esta placa.

Durante o treino, feche jogos e outros programas que usem a GPU. Veja também [`requirements-gtx1650.txt`](requirements-gtx1650.txt).

## C. RTX 3060 (12 GB)

Siga a seção A, com a mesma versão do PyTorch (`torch==2.14.*` com `cu126`). O esperado em `python -m mesh.hardware` é `precisão: bf16`.

É a placa que pode treinar o modelo de 125M. Antes de planejar essa corrida, meça a velocidade com [`configs/medir-125m.yaml`](../configs/medir-125m.yaml), que tem os comandos no topo do arquivo.

## D. Notebook com GPU de 2 GB

Use só para desenvolver e testar em CPU. Não tente treinar na GPU: 2 GB não bastam.

Windows nativo:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
python -m pytest
```

Linux ou WSL2:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
python -m pytest
```

O pacote instalado pelo índice `cpu` não enxerga a GPU. Assim o teste roda em CPU sem ajuste nenhum. Depois rode o teste pequeno (`configs/teste-cpu.yaml`) como nas seções acima.

## O que colar na issue

Depois de instalar, abra uma issue e cole a saída inteira destes dois comandos:

```bash
python -m mesh.hardware
python setup/check_env.py
```

Se algo falhar, cole também o comando que você rodou e a mensagem de erro completa. Antes de enviar, apague caminhos que mostrem o seu nome de usuário e nunca cole tokens.
