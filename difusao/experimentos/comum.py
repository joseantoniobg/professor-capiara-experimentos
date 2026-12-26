"""O que todos os experimentos compartilham: o modelo e onde os dados ficam.

O modelo é o Stable Diffusion 1.5, o mesmo de 2022, rodando neste Mac. Os
pesos vêm em 16 bits (2 GB) e rodam em 32, que é mais lento e sempre estável.
"""
from pathlib import Path

import torch

MODELO = "stable-diffusion-v1-5/stable-diffusion-v1-5"
DADOS = Path(__file__).resolve().parent.parent / "dados"
APARELHO = "mps" if torch.backends.mps.is_available() else "cpu"


def carregar():
    from diffusers import DDIMScheduler, StableDiffusionPipeline

    pipe = StableDiffusionPipeline.from_pretrained(MODELO, variant="fp16", torch_dtype=torch.float32, safety_checker=None)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(APARELHO)


def semente(n: int):
    # O sorteio é feito na CPU para a mesma semente dar a mesma imagem em qualquer máquina.
    return torch.Generator("cpu").manual_seed(n)
