# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["torch", "transformers<5", "numpy", "flax", "jax", "scipy"]
# ///
"""Tudo que o vídeo mostra como medido sai daqui, para `transformer/dados/medidas.json`.

uso: uv run transformer/experimentos/medir.py

Dois transformers em português, rodando neste computador:
- BERTimbau base (neuralmind/bert-base-portuguese-cased), da NeuralMind e da Unicamp: lê a frase inteira,
  cada palavra olhando para todas as outras. Dele saem a atenção do "ela" e os vetores de "manga".
- GPT-2 pequeno em português (pierreguillou/gpt2-small-portuguese): escreve, uma peça por vez.
  Dele saem as peças (tokens), as apostas para a próxima peça e os textos que ele continua.
"""
import json
from pathlib import Path

import numpy as np
import torch
from flax.serialization import msgpack_restore
from huggingface_hub import hf_hub_download
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer
from transformers.modeling_flax_pytorch_utils import load_flax_weights_in_pytorch_model

torch.set_grad_enabled(False)
BERT = "neuralmind/bert-base-portuguese-cased"
GPT = "pierreguillou/gpt2-small-portuguese"
SAIDA = Path(__file__).parent.parent / "dados" / "medidas.json"
# Camada e cabeça (contando de 1) em que o "ela" troca de dono conforme o fim da frase; achada em explorar.py.
CAMADA, CABECA = 9, 3
FRASE = "A capivara não atravessou a ponte porque ela estava muito {}."
FINAIS = ["cansada", "assustada", "faminta", "medrosa", "estreita", "bamba", "podre", "alta", "comprida", "escorregadia", "quebrada", "velha"]


def carregar(classe, nome, **config):
    """Os pesos em PyTorch desses modelos estão num formato antigo (pickle), que pode rodar código ao abrir.
    O arquivo do Flax é só dados (msgpack): lê dele e copia para o modelo em PyTorch."""
    modelo = classe.from_config(AutoConfig.from_pretrained(nome, **config))
    with open(hf_hub_download(nome, "flax_model.msgpack"), "rb") as arquivo:
        pesos = msgpack_restore(arquivo.read())
    return load_flax_weights_in_pytorch_model(modelo, pesos).eval()


def ponto(n):
    return f"{n:,}".replace(",", ".")


# As linhas escritas na tela são gravadas por `src/terminal.py` e aparecem no vídeo, na janela de terminal.
print("carregando", BERT, flush=True)
tb = AutoTokenizer.from_pretrained(BERT)
mb = carregar(AutoModel, BERT, output_attentions=True, output_hidden_states=True)
print(f"  {ponto(sum(p.numel() for p in mb.parameters()))} parâmetros · {mb.config.num_hidden_layers} camadas · {mb.config.num_attention_heads} cabeças", flush=True)
print("carregando", GPT, flush=True)
tg = AutoTokenizer.from_pretrained(GPT)
mg = carregar(AutoModelForCausalLM, GPT)
print(f"  {ponto(sum(p.numel() for p in mg.parameters()))} parâmetros · {mg.config.n_layer} camadas · {mg.config.n_head} cabeças", flush=True)
r3 = lambda x: round(float(x), 3)


def em_palavras(pecas):
    """Junta as peças do BERTimbau ("cap", "##iva", "##ra") em palavras; devolve [(palavra, índices)], sem [CLS] e [SEP]."""
    palavras = []
    for i, peca in enumerate(pecas):
        if peca in ("[CLS]", "[SEP]"):
            continue
        if peca.startswith("##"):
            palavras[-1] = (palavras[-1][0] + peca[2:], palavras[-1][1] + [i])
        else:
            palavras.append((peca, [i]))
    return palavras


def ler(frase):
    entrada = tb(frase, return_tensors="pt")
    pecas = tb.convert_ids_to_tokens(entrada["input_ids"][0])
    saida = mb(**entrada)
    return pecas, em_palavras(pecas), torch.stack(saida.attentions)[:, 0], torch.stack(saida.hidden_states)[:, 0]


def entre_palavras(atencao, palavras):
    """Atenção de palavra para palavra: soma sobre as peças de quem recebe, média sobre as de quem olha."""
    return np.array([[float(atencao[de][:, para].sum(-1).mean()) for _, para in palavras] for _, de in palavras])


medidas = {"modelos": {
    "bert": {"nome": "BERTimbau base", "repositorio": BERT, "camadas": mb.config.num_hidden_layers, "cabecas": mb.config.num_attention_heads, "dimensoes": mb.config.hidden_size, "parametros": sum(p.numel() for p in mb.parameters())},
    "gpt": {"nome": "GPT-2 pequeno em português", "repositorio": GPT, "camadas": mg.config.n_layer, "cabecas": mg.config.n_head, "dimensoes": mg.config.n_embd, "parametros": sum(p.numel() for p in mg.parameters()), "vocabulario": mg.config.vocab_size, "contexto": mg.config.n_positions},
}}

# 1. A atenção do "ela", na cabeça escolhida, para cada fim de frase.
medidas["ela"] = {"camada": CAMADA, "cabeca": CABECA, "frases": {}}
print(f'\natenção do "ela" · BERTimbau, camada {CAMADA}, cabeça {CABECA}', flush=True)
print("fim da frase   para onde o \"ela\" olha", flush=True)
for final in FINAIS:
    pecas, palavras, atencao, _ = ler(FRASE.format(final))
    nomes = [p for p, _ in palavras]
    matriz = entre_palavras(atencao[CAMADA - 1, CABECA - 1], palavras)
    ela = nomes.index("ela")
    medidas["ela"]["frases"][final] = {
        "palavras": nomes, "pecas": pecas,
        "deEla": [r3(v) for v in matriz[ela]],
        "capivara": r3(matriz[ela][nomes.index("capivara")]), "ponte": r3(matriz[ela][nomes.index("ponte")]),
        "matriz": [[r3(v) for v in linha] for linha in matriz],
    }
    print(f"{final:14s} capivara {matriz[ela][nomes.index('capivara')]:.2f}  ponte {matriz[ela][nomes.index('ponte')]:.2f}")

# 2. As doze cabeças da mesma camada, na frase principal: cada uma liga as palavras de um jeito.
pecas, palavras, atencao, _ = ler(FRASE.format("cansada"))
medidas["cabecas"] = {"camada": CAMADA, "palavras": [p for p, _ in palavras], "matrizes": [[[r3(v) for v in linha] for linha in entre_palavras(atencao[CAMADA - 1, h], palavras)] for h in range(atencao.shape[1])]}

# 3. "manga": o mesmo vetor na entrada, vetores diferentes depois das camadas.
def vetor(frase, alvo):
    _, palavras, _, estados = ler(frase)
    indices = next(i for p, i in palavras if p.lower() == alvo)
    return estados[:, indices].mean(1)

GRUPOS = {
    "fruta": [("Ela comeu a banana no quintal.", "banana"), ("Ela comeu a goiaba no quintal.", "goiaba"), ("Ela chupou a laranja no quintal.", "laranja"), ("Ela comeu o abacaxi no quintal.", "abacaxi"), ("Ela comeu o caju no quintal.", "caju")],
    "roupa": [("Ela rasgou a gola da camisa.", "gola"), ("Ela rasgou o bolso da camisa.", "bolso"), ("Ela rasgou a barra da calça.", "barra"), ("Ela costurou o botão da camisa.", "botão"), ("Ela rasgou o punho da camisa.", "punho")],
}
FRASES_MANGA = {"fruta": "Ela chupou a manga no quintal.", "roupa": "Ela rasgou a manga da camisa."}
mangas = {sentido: vetor(frase, "manga") for sentido, frase in FRASES_MANGA.items()}
vizinhos = {grupo: [(alvo, vetor(frase, alvo)) for frase, alvo in lista] for grupo, lista in GRUPOS.items()}
cos = torch.nn.functional.cosine_similarity
medidas["manga"] = {
    "frases": FRASES_MANGA,
    "pecas": tb.tokenize("manga"),
    "entreAsDuas": [r3(v) for v in cos(mangas["fruta"], mangas["roupa"], dim=-1)],
    "proximidade": {sentido: {grupo: [r3(cos(mangas[sentido][c][None], torch.stack([v[c] for _, v in lista])).mean()) for c in range(13)] for grupo, lista in vizinhos.items()} for sentido in mangas},
}
# Mapa em duas dimensões (as duas direções em que esses vetores mais variam), na entrada e depois de 8 camadas.
def mapa(camada):
    nomes = [("manga", "manga-fruta"), ("manga", "manga-roupa")] + [(alvo, grupo) for grupo, lista in vizinhos.items() for alvo, _ in lista]
    pontos = torch.stack([mangas["fruta"][camada], mangas["roupa"][camada]] + [v[camada] for lista in vizinhos.values() for _, v in lista]).numpy()
    centrados = pontos - pontos.mean(0)
    _, _, direcoes = np.linalg.svd(centrados, full_matrices=False)
    plano = centrados @ direcoes[:2].T
    plano /= np.abs(plano).max()
    return [{"palavra": n, "grupo": g, "x": r3(x), "y": r3(y)} for (n, g), (x, y) in zip(nomes, plano)]
medidas["manga"]["mapas"] = {str(c): mapa(c) for c in (0, 8)}
# Trilha em 3 dimensões, para a cena 3D: as três direções em que esses vetores mais variam depois de 8 camadas,
# e todas as camadas, da entrada até a oitava, projetadas nessas mesmas direções (cada camada centrada na própria média).
def trilhas(ate=8):
    nomes = [("manga", "manga-fruta"), ("manga", "manga-roupa")] + [(alvo, grupo) for grupo, lista in vizinhos.items() for alvo, _ in lista]
    def pontos(c):
        p = torch.stack([mangas["fruta"][c], mangas["roupa"][c]] + [v[c] for lista in vizinhos.values() for _, v in lista]).numpy()
        return p - p.mean(0)
    _, valores, direcoes = np.linalg.svd(pontos(ate), full_matrices=False)
    projetados = [pontos(c) @ direcoes[:3].T for c in range(ate + 1)]
    escala = max(float(np.abs(p).max()) for p in projetados)
    return {"nomes": [{"palavra": n, "grupo": g} for n, g in nomes], "variancia": [r3(v) for v in (valores[:3] ** 2 / (valores ** 2).sum())], "camadas": [[[r3(v) for v in linha] for linha in p / escala] for p in projetados]}
medidas["manga"]["trilhas"] = trilhas()
print("\nas duas mangas, camada por camada", flush=True)
print("trilhas, variância nas 3 direções:", medidas["manga"]["trilhas"]["variancia"])
for c in (0, 4, 8):
    print("trilha", c, medidas["manga"]["trilhas"]["camadas"][c][:4])
print("manga, cosseno entre as duas por camada:", medidas["manga"]["entreAsDuas"])
for c in (0, 8):
    print("mapa", c, [(p["palavra"], p["grupo"][:7], p["x"], p["y"]) for p in medidas["manga"]["mapas"][str(c)]])

# 4. GPT: peças, vetor de entrada, apostas e continuação.
def pecas_gpt(texto):
    return [tg.decode(i) for i in tg(texto)["input_ids"]]

def apostas(texto, quantas=6):
    p = torch.softmax(mg(**tg(texto, return_tensors="pt")).logits[0, -1], -1)
    valores, indices = p.topk(quantas)
    return [{"peca": tg.decode(int(i)), "chance": r3(v)} for i, v in zip(indices, valores)]

def continuar(texto, quantas=14):
    ids = tg(texto, return_tensors="pt")["input_ids"]
    passos = []
    for _ in range(quantas):
        p = torch.softmax(mg(input_ids=ids).logits[0, -1], -1)
        valores, indices = p.topk(3)
        passos.append([{"peca": tg.decode(int(i)), "chance": r3(v)} for i, v in zip(indices, valores)])
        ids = torch.cat([ids, indices[:1][None]], 1)
    return {"inicio": pecas_gpt(texto), "passos": passos, "texto": tg.decode(ids[0])}

PRINCIPAL = "A capivara não atravessou a ponte porque ela estava muito"
entrada = mg.transformer.wte.weight[tg(" manga")["input_ids"][0]]
medidas["gpt"] = {
    "pecas": {t: pecas_gpt(t) for t in [PRINCIPAL + " cansada.", "capivara", " capivara", "Professor Capiara", "O Pão de Açúcar fica na cidade do", "inconstitucionalissimamente"]},
    "ids": tg(PRINCIPAL + " cansada.")["input_ids"],
    "vetorDeManga": [r3(v) for v in entrada[:12]],
    "apostas": {t: apostas(t) for t in [PRINCIPAL, "O Pão de Açúcar fica na cidade do", "O Pão de Açúcar fica no", "A capital do Brasil é"]},
    "continuacoes": [continuar("A capivara é"), continuar("O Pão de Açúcar fica"), continuar("Era uma vez"), continuar("O Brasil é um país"), continuar("Hoje o dia está"), continuar("Bom dia, tudo")],
}
# Vizinhos no "mapa" de entrada do GPT: as peças cujo vetor aponta para mais perto (só palavras inteiras, com 4 letras ou mais).
tabela = torch.nn.functional.normalize(mg.transformer.wte.weight, dim=-1)
inteiras = [i for i in range(tabela.shape[0]) if (lambda t: t.startswith(" ") and t[1:].isalpha() and len(t) >= 5)(tg.decode(i))]
def vizinhos_de(palavra, quantos=6):
    ids = tg(" " + palavra)["input_ids"]
    if len(ids) != 1:
        return None
    parecidas = tabela[inteiras] @ tabela[ids[0]]
    return [{"peca": tg.decode(inteiras[int(i)]).strip(), "cosseno": r3(parecidas[int(i)])} for i in parecidas.argsort(descending=True)[1 : quantos + 1]]
medidas["gpt"]["vizinhos"] = {p: vizinhos_de(p) for p in ["banana", "manga", "camisa", "Recife", "ponte", "cachorro", "segunda", "azul", "médico"]}
print("\nGPT-2 pequeno: vizinhos, apostas e continuações", flush=True)
for p, v in medidas["gpt"]["vizinhos"].items():
    print(p, "->", v and [x["peca"] for x in v])
for t, a in medidas["gpt"]["apostas"].items():
    print(t, "->", [(x["peca"], x["chance"]) for x in a])
for c in medidas["gpt"]["continuacoes"]:
    print(repr(c["texto"]))
print({t: p for t, p in medidas["gpt"]["pecas"].items()})

SAIDA.parent.mkdir(parents=True, exist_ok=True)
SAIDA.write_text(json.dumps(medidas, ensure_ascii=False, indent=1) + "\n")
print("gravado", SAIDA.relative_to(Path.cwd()) if SAIDA.is_relative_to(Path.cwd()) else SAIDA.name)
