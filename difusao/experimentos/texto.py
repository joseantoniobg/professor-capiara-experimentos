# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["torch", "diffusers", "transformers", "accelerate", "safetensors", "pillow", "numpy"]
# ///
"""Os dados do capítulo sobre o texto: de onde vem o sentido das palavras e o que muda ao trocar uma.

uso: uv run texto.py trocas            mesma semente da imagem principal, uma palavra trocada no pedido
     uv run texto.py figuras [sementes] as outras imagens do jogo de ligar (uma semente por figura)
     uv run texto.py ligar             notas do CLIP entre as imagens e as legendas, e entre palavras
     uv run texto.py espaco            onde o CLIP põe 26 palavras, em 3 dimensões

O CLIP medido aqui (openai/clip-vit-large-patch14) é o mesmo leitor de texto do
Stable Diffusion 1.5; a parte que olha imagens só existe no modelo completo.
"""
import json
import sys

import torch
from PIL import Image

from comum import APARELHO, DADOS, carregar
from gerar import FRASE, amostrar, decodificar, salvar

PASTA = DADOS / "texto"
HEROI = 22
TROCAS = {
    "chapeu": "a photo of a capybara wearing a straw hat on the beach",
    "neve": "a photo of a capybara wearing sunglasses in the snow",
}
# As figuras do jogo de ligar: nome do arquivo, pedido ao gerador, legenda do jogo e a legenda em português (só para a tela).
FIGURAS = [
    ("capivara", FRASE, "a capybara wearing sunglasses", "uma capivara de óculos escuros"),
    ("tucano", "a photo of a toucan on a branch", "a toucan on a branch", "um tucano num galho"),
    ("cafe", "a photo of a cup of coffee on a wooden table", "a cup of coffee", "uma xícara de café"),
    ("bola", "a photo of a soccer ball on the grass", "a soccer ball on the grass", "uma bola de futebol na grama"),
]
PALAVRAS = ["capybara", "rodent", "guinea pig", "hamster", "dog", "sunglasses", "beach", "car", "democracy"]


def trocas():
    pipe = carregar()
    for nome, frase in TROCAS.items():
        salvar(decodificar(pipe, amostrar(pipe, frase, HEROI)), PASTA / f"troca-{nome}.jpg")
        print(nome, flush=True)
    (PASTA / "trocas.json").write_text(json.dumps({"semente": HEROI, "original": FRASE, **TROCAS}, ensure_ascii=False, indent=2))


def figuras(sementes: list[int]):
    pipe = carregar()
    for (nome, frase, _, _), n in zip(FIGURAS[1:], sementes):
        salvar(decodificar(pipe, amostrar(pipe, frase, n)), PASTA / f"figura-{nome}.jpg")
        print(nome, n, flush=True)
    (PASTA / "figuras.json").write_text(json.dumps({nome: n for (nome, *_), n in zip(FIGURAS[1:], sementes)}, indent=2))


def vetores_de_texto(clip, entrada):
    """As coordenadas de cada texto no espaço que o CLIP divide com as imagens (antes de normalizar)."""
    return clip.text_projection(clip.text_model(input_ids=entrada["input_ids"], attention_mask=entrada["attention_mask"]).pooler_output)


@torch.no_grad()
def ligar():
    from transformers import CLIPModel, CLIPProcessor

    nome = "openai/clip-vit-large-patch14"
    clip, proc = CLIPModel.from_pretrained(nome).eval(), CLIPProcessor.from_pretrained(nome)
    imagens = [Image.open(DADOS / "amostra" / "heroi" / "final.png").convert("RGB")] + [Image.open(PASTA / f"figura-{n}.jpg").convert("RGB") for n, *_ in FIGURAS[1:]]
    legendas = [f[2] for f in FIGURAS]
    entrada = proc(text=legendas, images=imagens, return_tensors="pt", padding=True)
    saida = clip(**entrada)
    # Uma linha por imagem: a semelhança com cada legenda e, como no treino do CLIP, a aposta entre as legendas.
    cosseno = (saida.image_embeds @ saida.text_embeds.T)
    aposta = saida.logits_per_image.softmax(-1)
    t = proc(text=PALAVRAS, return_tensors="pt", padding=True)
    v = vetores_de_texto(clip, t)
    v = v / v.norm(dim=-1, keepdim=True)
    perto = (v @ v[0]).tolist()
    resultado = {
        "modelo": nome,
        "figuras": [{"arquivo": "amostra/heroi/final.png" if k == 0 else f"texto/figura-{f[0]}.jpg", "legenda": f[2], "traducao": f[3]} for k, f in enumerate(FIGURAS)],
        "cosseno": [[round(x, 4) for x in linha] for linha in cosseno.tolist()],
        "aposta": [[round(x, 4) for x in linha] for linha in aposta.tolist()],
        "palavras": [{"palavra": p, "semelhanca_com_capybara": round(s, 4)} for p, s in zip(PALAVRAS, perto)],
    }
    (PASTA / "ligar.json").write_text(json.dumps(resultado, ensure_ascii=False, indent=2))
    print(json.dumps(resultado, ensure_ascii=False))


# O mapa das palavras: grupo, palavra em inglês (como o CLIP lê) e em português (para a tela).
MAPA = {
    "roedores": [("capybara", "capivara"), ("guinea pig", "porquinho-da-índia"), ("hamster", "hamster"), ("beaver", "castor"), ("mouse", "rato"), ("squirrel", "esquilo")],
    "aves": [("toucan", "tucano"), ("parrot", "papagaio"), ("macaw", "arara"), ("hummingbird", "beija-flor"), ("owl", "coruja")],
    "praia": [("beach", "praia"), ("sand", "areia"), ("ocean wave", "onda"), ("palm tree", "coqueiro"), ("beach umbrella", "guarda-sol")],
    "comida": [("cup of coffee", "café"), ("banana", "banana"), ("cheese bread", "pão de queijo"), ("rice and beans", "arroz com feijão"), ("orange juice", "suco de laranja")],
    "rua": [("car", "carro"), ("bus", "ônibus"), ("bicycle", "bicicleta"), ("motorcycle", "moto"), ("truck", "caminhão")],
}


@torch.no_grad()
def espaco():
    """Onde o CLIP põe cada palavra: as 768 coordenadas de cada texto, achatadas nas 3 direções em que mais variam."""
    from transformers import CLIPModel, CLIPProcessor

    nome = "openai/clip-vit-large-patch14"
    clip, proc = CLIPModel.from_pretrained(nome).eval(), CLIPProcessor.from_pretrained(nome)
    itens = [(grupo, ingles, portugues) for grupo, lista in MAPA.items() for ingles, portugues in lista]
    v = vetores_de_texto(clip, proc(text=[f"a photo of a {i[1]}" for i in itens], return_tensors="pt", padding=True))
    v = v / v.norm(dim=-1, keepdim=True)
    centro = v - v.mean(0)
    _, valores, direcoes = torch.linalg.svd(centro, full_matrices=False)
    pontos = centro @ direcoes[:3].T
    pontos = pontos / pontos.abs().max()
    semelhanca = v @ v.T
    dentro, fora = [], []
    for a in range(len(itens)):
        for b in range(a + 1, len(itens)):
            (dentro if itens[a][0] == itens[b][0] else fora).append(float(semelhanca[a, b]))
    vizinhos = sorted(range(1, len(itens)), key=lambda k: -float(semelhanca[0, k]))[:5]
    resultado = {
        "modelo": nome,
        "molde": "a photo of a {palavra}",
        "variacao_nas_3_direcoes": round(float((valores[:3] ** 2).sum() / (valores**2).sum()), 3),
        "semelhanca_media_no_mesmo_grupo": round(sum(dentro) / len(dentro), 3),
        "semelhanca_media_entre_grupos": round(sum(fora) / len(fora), 3),
        "vizinhos_de_capybara": [{"palavra": itens[k][1], "traducao": itens[k][2], "semelhanca": round(float(semelhanca[0, k]), 3)} for k in vizinhos],
        "pontos": [{"grupo": g, "palavra": i, "traducao": p, "xyz": [round(float(c), 4) for c in pontos[k]]} for k, (g, i, p) in enumerate(itens)],
    }
    (PASTA / "espaco.json").write_text(json.dumps(resultado, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in resultado.items() if k != "pontos"}, ensure_ascii=False))


if __name__ == "__main__":
    PASTA.mkdir(parents=True, exist_ok=True)
    comando = sys.argv[1]
    if comando == "trocas":
        trocas()
    elif comando == "figuras":
        figuras([int(v) for v in (sys.argv[2] if len(sys.argv) > 2 else "1,1,1").split(",")])
    elif comando == "ligar":
        ligar()
    elif comando == "espaco":
        espaco()
