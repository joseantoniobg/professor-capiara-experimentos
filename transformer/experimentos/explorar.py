# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["torch", "transformers<5", "numpy", "flax", "jax", "scipy"]
# ///
"""Exploração: o que os dois modelos em português mostram de verdade (não entra no vídeo; o que entra sai de medir.py)."""
import numpy as np
import torch
from flax.serialization import msgpack_restore
from huggingface_hub import hf_hub_download
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer
from transformers.modeling_flax_pytorch_utils import load_flax_weights_in_pytorch_model


def carregar(classe, nome, **config):
    """Os pesos em PyTorch desses modelos estão num formato antigo (pickle), que pode rodar código ao abrir.
    O arquivo do Flax é só dados (msgpack): lê dele e copia para o modelo em PyTorch."""
    modelo = classe.from_config(AutoConfig.from_pretrained(nome, **config))
    with open(hf_hub_download(nome, "flax_model.msgpack"), "rb") as arquivo:
        pesos = msgpack_restore(arquivo.read())
    return load_flax_weights_in_pytorch_model(modelo, pesos).eval()


torch.set_grad_enabled(False)
BERT = "neuralmind/bert-base-portuguese-cased"
GPT = "pierreguillou/gpt2-small-portuguese"

tb = AutoTokenizer.from_pretrained(BERT)
mb = carregar(AutoModel, BERT, output_attentions=True, output_hidden_states=True)
print("BERT camadas", mb.config.num_hidden_layers, "cabecas", mb.config.num_attention_heads, "dim", mb.config.hidden_size, "params", sum(p.numel() for p in mb.parameters()))

def palavra(tokens, alvo, ocorrencia=0):
    """Índices das peças que formam a palavra `alvo`."""
    achados = []
    i = 0
    while i < len(tokens):
        j = i + 1
        texto = tokens[i]
        while j < len(tokens) and tokens[j].startswith("##"):
            texto += tokens[j][2:]
            j += 1
        if texto.lower() == alvo.lower():
            achados.append(list(range(i, j)))
        i = j
    return achados[ocorrencia]

print("\n== atencao de 'ela'")
frases = {"cansada": "A capivara não atravessou a ponte porque ela estava muito cansada.", "quebrada": "A capivara não atravessou a ponte porque ela estava muito quebrada.", "estreita": "A capivara não atravessou a ponte porque ela estava muito estreita.", "assustada": "A capivara não atravessou a ponte porque ela estava muito assustada."}
at = {}
for nome, frase in frases.items():
    e = tb(frase, return_tensors="pt")
    toks = tb.convert_ids_to_tokens(e["input_ids"][0])
    s = mb(**e)
    a = torch.stack(s.attentions)[:, 0]  # camada, cabeca, de, para
    ela = palavra(toks, "ela")[0]
    cap = palavra(toks, "capivara"); pon = palavra(toks, "ponte")
    at[nome] = (a[:, :, ela, cap].sum(-1), a[:, :, ela, pon].sum(-1), toks, a, ela)
    if nome == "cansada": print(toks)
# cabeças em que 'ela' olha para capivara na frase cansada e para ponte na quebrada
dif = (at["cansada"][0] - at["cansada"][1]) + (at["quebrada"][1] - at["quebrada"][0])
ordem = np.dstack(np.unravel_index(np.argsort(-dif.numpy(), axis=None), dif.shape))[0][:8]
for c, h in ordem:
    print(f"camada {c+1} cabeca {h+1}: " + " | ".join(f"{n}: cap {at[n][0][c,h]:.2f} ponte {at[n][1][c,h]:.2f}" for n in frases))
print("media de todas as cabecas, ultimas 4 camadas: " + " | ".join(f"{n}: cap {at[n][0][-4:].mean():.3f} ponte {at[n][1][-4:].mean():.3f}" for n in frases))
c, h = ordem[0]
for n in ("cansada", "quebrada"):
    toks, a, ela = at[n][2], at[n][3], at[n][4]
    print(n, [(t, round(float(v), 2)) for t, v in zip(toks, a[c, h, ela])])

print("\n== manga")
def vetor(frase, alvo):
    e = tb(frase, return_tensors="pt")
    toks = tb.convert_ids_to_tokens(e["input_ids"][0])
    s = mb(**e)
    idx = palavra(toks, alvo)
    return torch.stack(s.hidden_states)[:, 0, idx].mean(1), toks  # camada, dim
fruta, toks = vetor("Ela chupou a manga no quintal.", "manga"); print(toks)
roupa, toks = vetor("Ela rasgou a manga da camisa.", "manga"); print(toks)
cos = torch.nn.functional.cosine_similarity(fruta, roupa, dim=-1)
print("cosseno por camada:", [round(float(x), 3) for x in cos])
vizinhos = {"fruta": [("Ela comeu a banana no quintal.", "banana"), ("Ela comeu a goiaba no quintal.", "goiaba"), ("Ela chupou a laranja no quintal.", "laranja"), ("Ela comeu o abacaxi no quintal.", "abacaxi"), ("Ela comeu o caju no quintal.", "caju")],
            "roupa": [("Ela rasgou a gola da camisa.", "gola"), ("Ela rasgou o bolso da camisa.", "bolso"), ("Ela rasgou a barra da calça.", "barra"), ("Ela costurou o botão da camisa.", "botão"), ("Ela rasgou o punho da camisa.", "punho")]}
for camada in (0, 4, 8, 10, 12):
    linha = []
    for grupo, lista in vizinhos.items():
        vs = torch.stack([vetor(f, a)[0][camada] for f, a in lista])
        linha.append(f"{grupo}: manga-fruta {torch.nn.functional.cosine_similarity(fruta[camada][None], vs).mean():.3f} manga-roupa {torch.nn.functional.cosine_similarity(roupa[camada][None], vs).mean():.3f}")
    print("camada", camada, " | ".join(linha))

print("\n== GPT")
tg = AutoTokenizer.from_pretrained(GPT)
mg = carregar(AutoModelForCausalLM, GPT)
print("GPT camadas", mg.config.n_layer, "cabecas", mg.config.n_head, "dim", mg.config.n_embd, "params", sum(p.numel() for p in mg.parameters()), "vocab", mg.config.vocab_size, "contexto", mg.config.n_positions)
def proximos(texto, k=6):
    e = tg(texto, return_tensors="pt")
    p = torch.softmax(mg(**e).logits[0, -1], -1)
    v, i = p.topk(k)
    return [(tg.decode(int(x)), round(float(y) * 100, 1)) for x, y in zip(i, v)]
for t in ["A capivara não atravessou a ponte porque ela estava muito", "A capivara não atravessou a ponte porque estava", "O Pão de Açúcar fica no", "O Pão de Açúcar fica na cidade do", "O bondinho do Pão de Açúcar fica na cidade do", "A capital do Brasil é", "A capivara é o maior", "Ela descascou a manga e comeu a", "O Brasil é o maior produtor de"]:
    print(t, "->", proximos(t))
    print("   pecas:", [tg.decode(int(x)) for x in tg(t)["input_ids"]])
for t in ["A capivara é", "O Pão de Açúcar fica"]:
    e = tg(t, return_tensors="pt")
    g = mg.generate(**e, max_new_tokens=14, do_sample=False, pad_token_id=tg.eos_token_id)
    print("guloso:", [tg.decode(int(x)) for x in g[0]])
