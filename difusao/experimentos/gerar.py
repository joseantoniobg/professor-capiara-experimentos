# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["torch", "diffusers", "transformers", "accelerate", "safetensors", "pillow", "numpy"]
# ///
"""Os dados reais que o vídeo anima. Tudo que aparece como "saída do modelo" sai daqui.

uso: uv run gerar.py foto <esquerda> <topo> <lado>   recorta a foto real em 512x512
     uv run gerar.py direto                          estraga a foto em 1000 passos (processo direto)
     uv run gerar.py explorar <frase> <sementes>     folha de sementes, para escolher
     uv run gerar.py amostras <semente> <outras>     tudo que sai do modelo: a imagem principal passo a passo,
                                                     atenção, outros sorteios, sem texto, força do texto, latente
"""
import json
import sys
import time

import numpy as np
import torch
from PIL import Image

from comum import APARELHO, DADOS, carregar, semente

# Pedaço da foto que o vídeo mostra como tabela: esquerda, topo, colunas, linhas (em pixels).
REGIAO = (153, 106, 8, 8)
FRASE = "a photo of a capybara wearing sunglasses on the beach"
PASSOS = 50
GUIA = 7.5


def para_imagem(x: torch.Tensor) -> Image.Image:
    """Tabela de -1 a 1, no formato [3, altura, largura], para imagem."""
    v = ((x.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(v)


def salvar(imagem: Image.Image, caminho, qualidade=90):
    caminho.parent.mkdir(parents=True, exist_ok=True)
    imagem.save(caminho, quality=qualidade) if caminho.suffix == ".jpg" else imagem.save(caminho)


def foto(esquerda: int, topo: int, lado: int):
    original = Image.open(DADOS / "capivara-original.jpg").convert("RGB")
    recorte = original.crop((esquerda, topo, esquerda + lado, topo + lado)).resize((512, 512), Image.LANCZOS)
    recorte.save(DADOS / "capivara.png")
    print(original.size, "->", recorte.size)


def direto():
    """O processo direto do artigo de 2020 (Ho, Jain e Abbeel): 1000 passos, beta de 0,0001 a 0,02.

    A cadeia é simulada passo a passo, como no artigo: cada passo encolhe um
    pouco a imagem e soma um ruído novo. Guarda um quadro a cada 4 passos.
    """
    x0 = torch.from_numpy(np.asarray(Image.open(DADOS / "capivara.png").convert("RGB"))).float().permute(2, 0, 1) / 127.5 - 1
    betas = torch.linspace(1e-4, 0.02, 1000, dtype=torch.float64)
    acumulado = torch.cumprod(1 - betas, 0)
    sorteio = semente(7)
    x = x0.clone()
    salvar(para_imagem(x), DADOS / "direto" / "t-0000.jpg")
    for t in range(1, 1001):
        ruido = torch.randn(x.shape, generator=sorteio)
        x = float((1 - betas[t - 1]).sqrt()) * x + float(betas[t - 1].sqrt()) * ruido
        if t % 4 == 0:
            salvar(para_imagem(x), DADOS / "direto" / f"t-{t:04d}.jpg")
        if t == 1:
            # Um pedaço da tabela, em volta do olho esquerdo: os números da foto
            # (0 a 255) e o que a primeira rodada de ruído somou a cada um.
            x_, y_, colunas, linhas = REGIAO
            antes = ((x0[:, y_ : y_ + linhas, x_ : x_ + colunas] + 1) * 127.5).round().int()
            soma = ((x - x0)[:, y_ : y_ + linhas, x_ : x_ + colunas] * 127.5).round().int()
            (DADOS / "tabelas.json").write_text(json.dumps({
                "regiao": {"x": x_, "y": y_, "colunas": colunas, "linhas": linhas},
                "pixels": antes.permute(1, 2, 0).tolist(),
                "ruido": soma.permute(1, 2, 0).tolist(),
            }))
        if t in (1, 100, 252, 500):
            # O ruído que de fato está nesta imagem: o que sobra tirando a parte da foto.
            sobra = (x - float(acumulado[t - 1].sqrt()) * x0) / float((1 - acumulado[t - 1]).sqrt())
            salvar(para_imagem(sobra / 3), DADOS / "direto" / f"ruido-{t:04d}.png")
    # Quanto da variância de cada passo ainda é imagem (o resto é ruído).
    (DADOS / "direto" / "agenda.json").write_text(json.dumps([1.0] + [round(float(a), 5) for a in acumulado]))
    meio = int((acumulado - 0.5).abs().argmin()) + 1
    print(f"metade imagem, metade ruído no passo {meio}; no 250: {float(acumulado[249]):.3f}; no 500: {float(acumulado[499]):.3f}; no 1000: {float(acumulado[999]):.6f}")
    # Sorteios puros: cada número da tabela tirado ao acaso entre 0 e 255.
    acaso = np.random.default_rng(11)
    for k in range(12):
        # Em 128x128 e ampliado sem suavizar: numa tela de vídeo, grão do tamanho de 1 pixel vira cinza liso.
        salvar(Image.fromarray(acaso.integers(0, 256, (128, 128, 3), dtype=np.uint8)), DADOS / "sorteio" / f"{k:02d}.png")


class Atencao:
    """Atenção cruzada que, além de calcular, guarda para onde cada região da imagem olhou."""

    def __init__(self, guardadas: list):
        self.guardadas = guardadas

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, **_):
        contexto = hidden_states if encoder_hidden_states is None else encoder_hidden_states
        consulta = attn.head_to_batch_dim(attn.to_q(hidden_states))
        chave = attn.head_to_batch_dim(attn.to_k(contexto))
        valor = attn.head_to_batch_dim(attn.to_v(contexto))
        pesos = attn.get_attention_scores(consulta, chave, attention_mask)
        if encoder_hidden_states is not None and pesos.shape[1] == 256:
            # Só a metade "com o texto" do lote, na grade de 16x16; média das cabeças.
            self.guardadas.append(pesos[pesos.shape[0] // 2 :].mean(0).float().cpu())
        saida = attn.batch_to_head_dim(torch.bmm(pesos, valor))
        return attn.to_out[1](attn.to_out[0](saida))


def codificar(pipe, frase: str):
    fichas = pipe.tokenizer([frase], padding="max_length", max_length=77, truncation=True, return_tensors="pt")
    with torch.no_grad():
        return pipe.text_encoder(fichas.input_ids.to(APARELHO))[0], fichas.input_ids[0]


@torch.no_grad()
def decodificar(pipe, latente: torch.Tensor) -> Image.Image:
    return para_imagem(pipe.vae.decode(latente / pipe.vae.config.scaling_factor).sample[0])


@torch.no_grad()
def amostrar(pipe, frase: str | None, n: int, guia: float = GUIA, passos: int = PASSOS, a_cada_passo=None):
    """Do sorteio à imagem. frase=None é o modelo sem texto nenhum; guia=1 é o texto sem empurrão."""
    vazio, _ = codificar(pipe, "")
    texto = vazio if frase is None else codificar(pipe, frase)[0]
    duplo = frase is not None and guia != 1
    pipe.scheduler.set_timesteps(passos)
    latente = torch.randn((1, 4, 64, 64), generator=semente(n)).to(APARELHO) * pipe.scheduler.init_noise_sigma
    for i, t in enumerate(pipe.scheduler.timesteps):
        entrada = pipe.scheduler.scale_model_input(torch.cat([latente] * 2) if duplo else latente, t)
        palpite = pipe.unet(entrada, t, encoder_hidden_states=torch.cat([vazio, texto]) if duplo else texto).sample
        if duplo:
            sem, com = palpite.chunk(2)
            palpite = sem + guia * (com - sem)
        saida = pipe.scheduler.step(palpite, t, latente)
        if a_cada_passo:
            a_cada_passo(i, int(t), latente, saida.pred_original_sample)
        latente = saida.prev_sample
    return latente


def explorar(frase: str, sementes: list[int]):
    pipe = carregar()
    folha = Image.new("RGB", (256 * 8, 256 * ((len(sementes) + 7) // 8)))
    for k, n in enumerate(sementes):
        imagem = decodificar(pipe, amostrar(pipe, frase, n))
        salvar(imagem, DADOS / "explorar" / f"{n:04d}.jpg")
        folha.paste(imagem.resize((256, 256)), ((k % 8) * 256, (k // 8) * 256))
        print(n, flush=True)
    folha.save(DADOS / "explorar.jpg", quality=88)


def canais(latente: torch.Tensor) -> Image.Image:
    """Os 4 canais de uma tabela latente de 64x64, lado a lado em tons de cinza (2x2)."""
    v = latente[0].float().cpu()
    v = ((v - v.mean()) / (v.std() * 5) + 0.5).clamp(0, 1)
    grade = torch.cat([torch.cat([v[0], v[1]], 1), torch.cat([v[2], v[3]], 1)], 0)
    return Image.fromarray((grade * 255).round().byte().numpy())


def amostras(heroi: int, outras: list[int]):
    from diffusers.models.attention_processor import AttnProcessor2_0

    pipe = carregar()
    resumo: dict = {"frase": FRASE, "passos": PASSOS, "guia": GUIA, "heroi": heroi, "outras": outras}

    # 1. Quanto tempo o modelo leva, sem nada medindo junto.
    inicio = time.time()
    final = amostrar(pipe, FRASE, heroi)
    resumo["segundos"] = round(time.time() - inicio, 1)
    salvar(decodificar(pipe, final), DADOS / "amostra" / "heroi" / "final.png")
    print("tempo da imagem principal:", resumo["segundos"], "s", flush=True)

    # 2. A mesma imagem, agora guardando cada passo: a tabela como está, o palpite
    # da rede para a imagem limpa, os 4 canais latentes e para onde a atenção olhou.
    guardadas: list = []
    padrao = dict(pipe.unet.attn_processors)
    pipe.unet.set_attn_processor({nome: Atencao(guardadas) if "attn2" in nome else AttnProcessor2_0() for nome in padrao})
    por_passo: list = []
    instantes: list = []

    def passo(i, t, latente, limpa):
        pasta = DADOS / "amostra" / "heroi"
        salvar(decodificar(pipe, latente), pasta / f"xt-{i:02d}.jpg")
        salvar(decodificar(pipe, limpa), pasta / f"x0-{i:02d}.jpg")
        salvar(canais(latente).resize((256, 256), Image.NEAREST), pasta / f"lat-{i:02d}.png")
        por_passo.append(torch.stack(guardadas).mean(0))
        guardadas.clear()
        instantes.append(t)

    conferido = amostrar(pipe, FRASE, heroi, a_cada_passo=passo)
    pipe.unet.set_attn_processor(padrao)
    resumo["instantes"] = instantes
    resumo["diferenca_com_a_atencao_medida"] = float((conferido - final).abs().max())
    salvar(canais(final).resize((256, 256), Image.NEAREST), DADOS / "amostra" / "heroi" / "lat-final.png")

    # 3. Texto: os pedaços da frase, os primeiros números de cada um e o mapa de atenção.
    texto, ids = codificar(pipe, FRASE)
    pedacos = pipe.tokenizer.convert_ids_to_tokens(ids)
    fim = pedacos.index("<|endoftext|>")
    media = torch.stack(por_passo).mean(0)  # [256 regiões, 77 pedaços]
    palavras, atual = [], None
    for k in range(1, fim):
        escrito = pedacos[k].replace("</w>", "")
        if atual is None:
            atual = {"texto": "", "pedacos": [], "indices": []}
        atual["texto"] += escrito
        atual["pedacos"].append(escrito)
        atual["indices"].append(k)
        if pedacos[k].endswith("</w>"):
            palavras.append(atual)
            atual = None
    maior = max(float(media[:, p["indices"]].sum(1).max()) for p in palavras)
    for n, palavra in enumerate(palavras):
        mapa = media[:, palavra["indices"]].sum(1).reshape(16, 16)
        palavra["forca"] = round(float(mapa.max()) / maior, 3)
        palavra["numeros"] = [round(float(v), 2) for v in texto[0, palavra["indices"][0], :6]]
        palavra["mapa"] = f"amostra/atencao/{n:02d}.png"
        # Cada mapa vai do seu mínimo ao seu máximo: mostra ONDE a palavra pesa, não quanto.
        normal = (mapa - mapa.min()) / (mapa.max() - mapa.min())
        salvar(Image.fromarray((normal * 255).round().byte().numpy()).resize((512, 512), Image.BICUBIC), DADOS / palavra["mapa"])
    resumo["palavras"] = palavras
    resumo["numeros_por_pedaco"] = int(texto.shape[-1])
    resumo["pedacos_na_entrada"] = int(texto.shape[1])

    # 4. Outros sorteios, a mesma frase.
    for n in outras:
        pasta = DADOS / "amostra" / f"semente-{n:04d}"
        ultima = amostrar(pipe, FRASE, n, a_cada_passo=lambda i, t, latente, limpa, pasta=pasta: i % 2 == 0 and salvar(decodificar(pipe, latente), pasta / f"xt-{i:02d}.jpg", 85))
        salvar(decodificar(pipe, ultima), pasta / "final.jpg", 92)
        print("semente", n, flush=True)

    # 5. Sem texto nenhum: o que a rede faz quando ninguém pede nada.
    resumo["sem_texto"] = [101, 102, 103, 104, 105, 106]
    for n in resumo["sem_texto"]:
        salvar(decodificar(pipe, amostrar(pipe, None, n)), DADOS / "amostra" / "sem-texto" / f"{n:04d}.jpg", 92)

    # 6. O mesmo sorteio da imagem principal com mais e menos empurrão do texto.
    resumo["guias"] = [1, 3, 7.5, 12, 20]
    for guia in resumo["guias"]:
        salvar(decodificar(pipe, amostrar(pipe, FRASE, heroi, guia=guia)), DADOS / "amostra" / "guia" / f"{guia}.jpg", 92)
        print("guia", guia, flush=True)

    # 7. A foto real espremida no espaço latente e trazida de volta.
    foto = torch.from_numpy(np.asarray(Image.open(DADOS / "capivara.png").convert("RGB"))).float().permute(2, 0, 1)[None] / 127.5 - 1
    with torch.no_grad():
        latente = pipe.vae.encode(foto.to(APARELHO)).latent_dist.mode() * pipe.vae.config.scaling_factor
        volta = pipe.vae.decode(latente / pipe.vae.config.scaling_factor).sample[0].cpu()
    salvar(canais(latente).resize((256, 256), Image.NEAREST), DADOS / "latente" / "canais.png")
    for c in range(4):
        v = latente[0, c].float().cpu()
        v = ((v - v.mean()) / (v.std() * 5) + 0.5).clamp(0, 1)
        salvar(Image.fromarray((v * 255).round().byte().numpy()).resize((256, 256), Image.NEAREST), DADOS / "latente" / f"canal-{c}.png")
    salvar(para_imagem(volta), DADOS / "latente" / "de-volta.png")
    erro = float(((volta.clamp(-1, 1) - foto[0]) ** 2).mean())
    resumo["latente"] = {
        "formato": list(latente.shape[1:]),
        "numeros": int(latente.numel()),
        "numeros_da_imagem": int(foto.numel()),
        "psnr_db": round(10 * float(np.log10(4 / erro)), 1),
        "amostra": [[round(float(v), 2) for v in linha[:6]] for linha in latente[0, 0, :6].cpu()],
    }
    (DADOS / "amostra" / "resumo.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in resumo.items() if k not in ("palavras", "instantes")}, ensure_ascii=False))
    print([(p["texto"], p["pedacos"], p["forca"]) for p in palavras])


if __name__ == "__main__":
    comando = sys.argv[1]
    if comando == "foto":
        foto(*(int(v) for v in sys.argv[2:5]))
    elif comando == "direto":
        direto()
    elif comando == "explorar":
        explorar(sys.argv[2], [int(v) for v in sys.argv[3].split(",")])
    elif comando == "amostras":
        amostras(int(sys.argv[2]), [int(v) for v in sys.argv[3].split(",")])
    else:
        sys.exit(__doc__)
