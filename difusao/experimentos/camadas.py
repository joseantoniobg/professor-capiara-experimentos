# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["pillow", "numpy"]
# ///
"""As três camadas de cor da foto (vermelho, verde, azul), cada uma pintada na sua cor,
para a cena 3D em que a imagem se abre em 512 x 512 x 3.
uso: uv run difusao/experimentos/camadas.py"""
from pathlib import Path
import numpy as np
from PIL import Image

DADOS = Path(__file__).resolve().parent.parent / "dados"
foto = np.asarray(Image.open(DADOS / "capivara.png").convert("RGB")).astype(np.float32) / 255
(DADOS / "camadas").mkdir(exist_ok=True)
for c, nome in enumerate(["vermelho", "verde", "azul"]):
    camada = np.zeros_like(foto)
    camada[..., c] = foto[..., c]
    # Um resto das outras cores só para o azul e o vermelho puros não ficarem escuros demais na tela.
    camada += foto[..., c:c + 1] * 0.12
    Image.fromarray((camada.clip(0, 1) * 255).round().astype(np.uint8)).save(DADOS / "camadas" / f"{nome}.png")
    print(nome)
