# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pillow"]
# ///
"""Treina de verdade a rede pequena do vídeo e guarda tudo que os quadros mostram.

uso: uv run redes/experimentos/treinar.py

A rede é a mais simples que lê algarismos escritos à mão: 784 entradas (os pixels
de uma imagem de 28 x 28), duas camadas de 16 neurônios e 10 saídas. São 13.002
parâmetros. Os dados são os da coleção MNIST (60.000 exemplos de treino, 10.000
de teste). Tudo que o vídeo mostra como medido sai daqui: o que a rede responde
antes e depois do treino, a curva do erro, os pesos e o acerto no teste.
"""
import gzip
import json
import struct
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

AQUI = Path(__file__).resolve().parent
DADOS = AQUI.parent / "dados"
GUARDADO = AQUI.parents[1] / ".cache" / "mnist"
ESPELHOS = ["https://ossci-datasets.s3.amazonaws.com/mnist/", "https://storage.googleapis.com/cvdf-datasets/mnist/"]
ARQUIVOS = {
    "treino_x": "train-images-idx3-ubyte.gz", "treino_y": "train-labels-idx1-ubyte.gz",
    "teste_x": "t10k-images-idx3-ubyte.gz", "teste_y": "t10k-labels-idx1-ubyte.gz",
}
CAMADAS = [784, 16, 16, 10]
EPOCAS = 8
LOTE = 10
TAXA = 0.05
# A cada passada pela coleção o ajuste fica um pouco mais fino.
QUEDA = 0.7
SEMENTE = 7
# Um CEP da faixa de Capivari (SP), que nos Correios vai de 13360-001 a 13369-999, escrito com algarismos
# do conjunto de teste. O endereço do envelope é inventado; o antigo CEP geral 13360-000 não vale mais.
CEP = [1, 3, 3, 6, 2, 4, 8, 5]


def baixar(nome: str) -> bytes:
    GUARDADO.mkdir(parents=True, exist_ok=True)
    destino = GUARDADO / nome
    if not destino.exists():
        for espelho in ESPELHOS:
            try:
                with urllib.request.urlopen(espelho + nome, timeout=60) as resposta:
                    destino.write_bytes(resposta.read())
                break
            except Exception as erro:  # tenta o próximo espelho
                print("falhou", espelho, erro)
    return gzip.decompress(destino.read_bytes())


def imagens(bruto: bytes) -> np.ndarray:
    _, quantas, linhas, colunas = struct.unpack(">IIII", bruto[:16])
    return np.frombuffer(bruto, np.uint8, offset=16).reshape(quantas, linhas * colunas)


def rotulos(bruto: bytes) -> np.ndarray:
    return np.frombuffer(bruto, np.uint8, offset=8)


def rodar(pesos, x):
    """A rede calculando: devolve o que cada camada respondeu."""
    (w1, b1), (w2, b2), (w3, b3) = pesos
    s1 = x @ w1 + b1
    h1 = np.maximum(s1, 0)
    s2 = h1 @ w2 + b2
    h2 = np.maximum(s2, 0)
    s3 = h2 @ w3 + b3
    e = np.exp(s3 - s3.max(axis=1, keepdims=True))
    return h1, h2, e / e.sum(axis=1, keepdims=True), s1


def medir(pesos, x, y):
    saida = rodar(pesos, x)[2]
    perda = float(-np.log(saida[np.arange(len(y)), y] + 1e-12).mean())
    return perda, float((saida.argmax(axis=1) == y).mean())


def digito_png(pixels: np.ndarray, destino: Path):
    """O algarismo em branco sobre transparente: a tinta é a opacidade."""
    a = pixels.reshape(28, 28)
    rgba = np.dstack([np.full_like(a, 245), np.full_like(a, 242), np.full_like(a, 234), a])
    Image.fromarray(rgba, "RGBA").save(destino)


def peso_png(w: np.ndarray, teto: float, destino: Path):
    """Um neurônio da primeira camada: amarelo onde a tinta conta a favor, azul onde conta contra."""
    v = np.clip(w.reshape(28, 28) / teto, -1, 1)
    forca = np.abs(v) ** 0.8
    a_favor, contra, fundo = np.array([255, 214, 10.0]), np.array([90, 169, 255.0]), np.array([20, 29, 48.0])
    cor = np.where(v[..., None] > 0, a_favor, contra)
    rgb = fundo + (cor - fundo) * forca[..., None]
    Image.fromarray(rgb.astype(np.uint8), "RGB").resize((224, 224), Image.BICUBIC).save(destino)


def lista(a, casas=3):
    return [round(float(v), casas) for v in np.asarray(a).ravel()]


def tabela(a, casas=3):
    return [lista(linha, casas) for linha in np.asarray(a)]


def main():
    treino_x = imagens(baixar(ARQUIVOS["treino_x"])).astype(np.float32) / 255
    treino_y = rotulos(baixar(ARQUIVOS["treino_y"])).astype(np.int64)
    teste_x8 = imagens(baixar(ARQUIVOS["teste_x"]))
    teste_x = teste_x8.astype(np.float32) / 255
    teste_y = rotulos(baixar(ARQUIVOS["teste_y"])).astype(np.int64)
    print("treino", treino_x.shape, "teste", teste_x.shape)

    sorteio = np.random.default_rng(SEMENTE)
    # Os pesos começam sorteados; os desvios (um por neurônio), em zero.
    pesos = [(sorteio.normal(0, np.sqrt(2 / de), (de, ate)).astype(np.float32), np.zeros(ate, np.float32)) for de, ate in zip(CAMADAS[:-1], CAMADAS[1:])]
    parametros = sum(w.size + b.size for w, b in pesos)
    inicio = [(w.copy(), b.copy()) for w, b in pesos]

    por_epoca = len(treino_x) // LOTE
    total = por_epoca * EPOCAS
    # Momentos em que a rede é fotografada: muitos no começo, quando ela muda depressa.
    marcos = sorted({0, *np.unique(np.round(np.geomspace(5, total, 46)).astype(int)).tolist(), *[por_epoca * e for e in range(1, EPOCAS + 1)]})
    fotos = []
    curva = []
    perdas = []
    passo = 0

    def fotografar():
        perda, acerto = medir(pesos, teste_x, teste_y)
        fotos.append({"passo": passo, "vistos": passo * LOTE, "perda": perda, "acerto": acerto, "pesos": [(w.copy(), b.copy()) for w, b in pesos]})
        print(f"vistos {passo * LOTE:7d}  perda {perda:.3f}  acerto {acerto * 100:.2f}%")

    fotografar()
    cronometro = time.perf_counter()
    for epoca in range(EPOCAS):
        ordem = sorteio.permutation(len(treino_x))
        taxa = TAXA * QUEDA ** epoca
        for k in range(por_epoca):
            quais = ordem[k * LOTE:(k + 1) * LOTE]
            x, y = treino_x[quais], treino_y[quais]
            (w1, b1), (w2, b2), (w3, b3) = pesos
            h1, h2, saida, _ = rodar(pesos, x)
            perdas.append(float(-np.log(saida[np.arange(LOTE), y] + 1e-12).mean()))
            # O erro volta da saída para a entrada, camada por camada (retropropagação).
            d3 = saida.copy()
            d3[np.arange(LOTE), y] -= 1
            d3 /= LOTE
            d2 = (d3 @ w3.T) * (h2 > 0)
            d1 = (d2 @ w2.T) * (h1 > 0)
            w3 -= taxa * (h2.T @ d3); b3 -= taxa * d3.sum(0)
            w2 -= taxa * (h1.T @ d2); b2 -= taxa * d2.sum(0)
            w1 -= taxa * (x.T @ d1); b1 -= taxa * d1.sum(0)
            passo += 1
            if passo in marcos:
                fotografar()
            if passo % 200 == 0:
                curva.append({"vistos": passo * LOTE, "perda": round(float(np.mean(perdas[-200:])), 4)})

    segundos = time.perf_counter() - cronometro
    final = fotos[-1]
    h1f, h2f, saida_f, _ = rodar(pesos, teste_x)
    h1i, h2i, saida_i, _ = rodar(inicio, teste_x)
    palpite_f, palpite_i = saida_f.argmax(1), saida_i.argmax(1)
    certos = palpite_f == teste_y

    (DADOS / "digitos").mkdir(parents=True, exist_ok=True)
    (DADOS / "pesos").mkdir(parents=True, exist_ok=True)

    def ficha(i: int, nome: str, com_trilha=False, com_pixels=False):
        digito_png(teste_x8[i], DADOS / "digitos" / f"{nome}.png")
        f = {
            "arquivo": f"dados/digitos/{nome}.png", "rotulo": int(teste_y[i]), "indice": int(i),
            "antes": {"h1": lista(h1i[i]), "h2": lista(h2i[i]), "saida": lista(saida_i[i], 4), "palpite": int(palpite_i[i])},
            "depois": {"h1": lista(h1f[i]), "h2": lista(h2f[i]), "saida": lista(saida_f[i], 4), "palpite": int(palpite_f[i])},
        }
        if com_trilha:
            f["trilha"] = []
            for foto in fotos:
                a, b, s, _ = rodar(foto["pesos"], teste_x[i:i + 1])
                f["trilha"].append({"h1": lista(a), "h2": lista(b), "saida": lista(s, 4)})
        if com_pixels:
            f["pixels"] = teste_x8[i].reshape(28, 28).tolist()
        return f

    # O CEP: para cada algarismo, um exemplo do teste que a rede treinada lê com folga.
    usados = set()
    cep = []
    for posicao, algarismo in enumerate(CEP):
        candidatos = [int(i) for i in np.where((teste_y == algarismo) & certos)[0] if int(i) not in usados]
        # O exemplo principal (o primeiro 3) é um que a rede sem treino erra, para o antes e depois.
        if posicao == 1:
            candidatos = [i for i in candidatos if palpite_i[i] != algarismo]
        candidatos.sort(key=lambda i: -saida_f[i, algarismo])
        # Entre os mais seguros, um diferente a cada posição.
        escolhido = candidatos[(posicao * 5) % 20]
        usados.add(escolhido)
        cep.append(ficha(escolhido, f"cep-{posicao}", com_trilha=posicao == 1, com_pixels=posicao == 1))

    # Uma fila de exemplos variados, para as cenas em que a rede vê um depois do outro.
    fila = []
    for k in range(40):
        i = int(sorteio.integers(0, len(teste_y)))
        fila.append(ficha(i, f"fila-{k:02d}", com_trilha=False))
    # Os erros da rede treinada: os que ela errou com mais certeza.
    errados = np.where(~certos)[0]
    errados = errados[np.argsort(-saida_f[errados].max(1))][:12]
    erros = [ficha(int(i), f"erro-{k:02d}") for k, i in enumerate(errados)]

    # A coleção: os primeiros exemplos de treino, numa folha só.
    colunas, linhas = 20, 8
    folha = np.zeros((linhas * 28, colunas * 28), np.uint8)
    treino_x8 = (treino_x[: colunas * linhas] * 255).astype(np.uint8)
    for k in range(colunas * linhas):
        folha[(k // colunas) * 28:(k // colunas + 1) * 28, (k % colunas) * 28:(k % colunas + 1) * 28] = treino_x8[k].reshape(28, 28)
    rgba = np.dstack([np.full_like(folha, 245), np.full_like(folha, 242), np.full_like(folha, 234), folha])
    Image.fromarray(rgba, "RGBA").save(DADOS / "colecao.png")

    # Os pesos da primeira camada, como imagens, em alguns momentos do treino.
    teto = float(np.abs(final["pesos"][0][0]).max()) * 0.75
    momentos = [0, len(fotos) // 4, len(fotos) // 2, (3 * len(fotos)) // 4, len(fotos) - 1]
    for m, qual in enumerate(momentos):
        for n in range(16):
            peso_png(fotos[qual]["pesos"][0][0][:, n], teto, DADOS / "pesos" / f"m{m}-n{n:02d}.png")

    # O neurônio da primeira camada que mais responde ao exemplo principal: a conta dele, pixel a pixel.
    principal = cep[1]
    i = principal["indice"]
    n = int(np.argmax(h1f[i]))
    w, b = pesos[0][0][:, n], float(pesos[0][1][n])
    contribuicao = teste_x[i] * w
    conta = {
        "neuronio": n, "desvio": round(b, 3), "soma": round(float(contribuicao.sum() + b), 3), "resposta": round(float(h1f[i, n]), 3),
        "arquivoPeso": f"dados/pesos/m{len(momentos) - 1}-n{n:02d}.png",
        "aFavor": round(float(contribuicao[contribuicao > 0].sum()), 3), "contra": round(float(contribuicao[contribuicao < 0].sum()), 3),
        "pesos": tabela(w.reshape(28, 28), 2),
    }

    resumo = {
        "camadas": CAMADAS, "parametros": int(parametros), "contas": [f"{de} × {ate} + {ate}" for de, ate in zip(CAMADAS[:-1], CAMADAS[1:])],
        "epocas": EPOCAS, "lote": LOTE, "taxa": TAXA, "queda": QUEDA, "exemplosDeTreino": int(len(treino_x)), "exemplosDeTeste": int(len(teste_x)), "segundosDeTreino": round(segundos, 1),
        "antes": {"perda": round(fotos[0]["perda"], 3), "acerto": round(fotos[0]["acerto"], 4)},
        "depois": {"perda": round(final["perda"], 3), "acerto": round(final["acerto"], 4), "erros": int((~certos).sum())},
        "fotos": [{"vistos": f["vistos"], "perda": round(f["perda"], 4), "acerto": round(f["acerto"], 4)} for f in fotos],
        "curva": curva,
        "momentos": [fotos[q]["vistos"] for q in momentos],
        "w2": {"antes": tabela(inicio[1][0], 2), "depois": tabela(pesos[1][0], 2)},
        "w3": {"antes": tabela(inicio[2][0], 2), "depois": tabela(pesos[2][0], 2)},
        "tetoH1": round(float(np.percentile(h1f, 99)), 3), "tetoH2": round(float(np.percentile(h2f, 99)), 3),
        "cep": cep, "fila": fila, "erros": erros, "conta": conta,
        "colecao": {"arquivo": "dados/colecao.png", "colunas": colunas, "linhas": linhas, "rotulos": treino_y[: colunas * linhas].tolist()},
    }
    (DADOS / "rede.json").write_text(json.dumps(resumo, ensure_ascii=False))
    print("parâmetros", parametros, "| antes", resumo["antes"], "| depois", resumo["depois"])
    print("CEP lido:", "".join(str(c["depois"]["palpite"]) for c in cep), "| sem treino:", "".join(str(c["antes"]["palpite"]) for c in cep))
    print("conta do neurônio", {k: v for k, v in conta.items() if k != "pesos"})


if __name__ == "__main__":
    main()
