"""Confere o ambiente antes de treinar. Só precisa de Python e torch.

Uso: python setup/check_env.py
"""
import platform
import sys


def recomendar(capability, bf16, nome=""):
    """Precisão sugerida a partir da compute capability (major, minor) da GPU."""
    if capability is None:
        return "fp32", "sem GPU: use CPU só para desenvolvimento e testes"
    if "GTX 16" in nome:
        return "fp32", "a série GTX 16 pode gerar NaN em fp16"
    if capability[0] < 7:
        return "fp32", "GPU Pascal ou anterior: sem bf16 e com fp16 lento"
    if capability[0] >= 8 and bf16:
        return "bf16", "GPU Ampere ou mais nova"
    return "fp16", "GPU sem bf16 nativo (ex.: T4): fp16 com GradScaler"


def main():
    print("Python:", platform.python_version())
    print("Sistema:", platform.system(), platform.release())
    try:
        import torch
    except ImportError:
        print("torch: não instalado (veja setup/README.md)")
        return 1
    print("torch:", torch.__version__)
    print("CUDA do torch:", torch.version.cuda or "nenhuma (build sem CUDA)")
    disponivel = torch.cuda.is_available()
    print("CUDA disponível:", "sim" if disponivel else "não")

    capability, bf16, nome = None, False, ""
    if disponivel:
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            cap = torch.cuda.get_device_capability(i)
            print(f"GPU {i}: {p.name}")
            print(f"  compute capability: {cap[0]}.{cap[1]}")
            print(f"  VRAM: {p.total_memory / 1024**3:.1f} GiB")
        capability = torch.cuda.get_device_capability(0)
        nome = torch.cuda.get_device_properties(0).name
        # is_bf16_supported() pode responder True em GPUs que só emulam bf16.
        bf16 = capability[0] >= 8 and torch.cuda.is_bf16_supported()
    else:
        print("GPU: nenhuma")
    print("bf16 suportado:", "sim" if bf16 else "não")

    precisao, motivo = recomendar(capability, bf16, nome)
    print(f"Recomendação: {precisao} ({motivo})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
