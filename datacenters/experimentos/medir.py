# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["mlx-lm"]
# ///
"""Quanta energia este computador gasta para um modelo de linguagem responder: sai daqui para `datacenters/dados/medidas.json`.

uso: uv run datacenters/experimentos/medir.py

O Mac conta sozinho a potência que o sistema inteiro puxa (tela, processador, memória), uma amostra por
segundo, e publica a soma mais ou menos uma vez por minuto (`ioreg`, bateria, PowerTelemetryData:
AccumulatedSystemLoad em miliwatts e SystemLoadAccumulatorCount). A potência média entre duas
publicações é a diferença das somas dividida pela diferença das contagens. Não precisa de senha.

O experimento: com o notebook na tomada e a bateria cheia, mede alguns minutos parado e depois alguns
minutos com um modelo aberto respondendo perguntas sem parar. A energia de uma resposta é a potência
média vezes o tempo que ela levou. Roda o que estiver aberto no computador junto: por isso a medida
parada vem antes, para descontar.
"""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler
from mlx.utils import tree_flatten

MODELO = sys.argv[1] if len(sys.argv) > 1 else "mlx-community/Qwen3-4B-4bit"
SAIDA = Path(__file__).parent.parent / "dados" / "medidas.json"
VIRADAS_PARADO, VIRADAS_GERANDO = 3, 5
PECAS = 400  # teto de uma resposta; o modelo para sozinho quando termina
PERGUNTAS = [
    "Explique em um parágrafo o que é um data center.",
    "Por que o céu é azul? Responda em um parágrafo.",
    "Escreva uma receita simples de pão de queijo.",
    "Explique em um parágrafo como funciona uma usina hidrelétrica.",
    "Dê três dicas para economizar energia em casa.",
    "Conte em um parágrafo a história do Brasil colônia.",
    "O que é uma capivara e onde ela vive?",
    "Explique em um parágrafo o que é inteligência artificial.",
]


def ler():
    """(contagem de amostras, soma das potências em mW, na tomada?, bateria em %)."""
    texto = subprocess.run(["ioreg", "-rn", "AppleSmartBattery"], capture_output=True, text=True).stdout
    numero = lambda nome: int(re.search(rf'"{nome}"\s?=\s?(\d+)', texto).group(1))
    return numero("SystemLoadAccumulatorCount"), numero("AccumulatedSystemLoad"), '"ExternalConnected" = Yes' in texto, numero("CurrentCapacity")


def virada(antes):
    """Espera o sistema publicar uma soma nova e devolve (leitura, instante)."""
    while True:
        agora = ler()
        if agora[0] != antes[0]:
            return agora, time.time()
        time.sleep(0.25)


def watts(a, b):
    return (b[1] - a[1]) / (b[0] - a[0]) / 1000


def main():
    inicio = ler()
    if not inicio[2] or inicio[3] < 99:
        sys.exit(f"a medida vale com o notebook na tomada e a bateria cheia (está em {inicio[3]}%): carregando, a conta mistura a carga da bateria")
    print(f"carregando {MODELO}", flush=True)
    modelo, tokenizador = load(MODELO)
    # Peso guardado em 4 bits vem empacotado: cada número de 32 bits carrega 8 pesos. As escalas da compactação não são pesos.
    bits = next((m.bits for _, m in modelo.named_modules() if hasattr(m, "bits")), 32)
    parametros = sum(v.size * (32 // bits if "uint32" in str(v.dtype) else 1) for nome, v in tree_flatten(modelo.parameters()) if not nome.endswith(("scales", "biases")))
    print(f"  {parametros / 1e9:.1f} bilhões de parâmetros, {bits} bits cada".replace(".", ","), flush=True)
    # Sorteio com temperatura, como num assistente de verdade. (O Phi-4-mini de 4 bits, testado antes, entrava em laço
    # em português, e com freio de repetição colava as palavras; o Qwen3 de 4 bilhões responde direito e para sozinho.)
    sorteio = make_sampler(temp=0.6, top_p=0.9)

    def responder(pergunta):
        conversa = tokenizador.apply_chat_template([{"role": "user", "content": pergunta}], add_generation_prompt=True, tokenize=False, enable_thinking=False)
        t0, pecas, texto = time.time(), 0, ""
        for parte in stream_generate(modelo, tokenizador, conversa, max_tokens=PECAS, sampler=sorteio):
            pecas += 1
            texto += parte.text
        return {"pergunta": pergunta, "texto": texto.strip(), "pecas": pecas, "de": t0, "ate": time.time()}

    responder(PERGUNTAS[0])  # aquece: a primeira resposta carrega o modelo na memória

    print("medindo o computador parado", flush=True)
    a, _ = virada(ler())
    b = a
    for _ in range(VIRADAS_PARADO):
        b, _ = virada(b)
        print(f"  {watts(a, b):.1f} W".replace(".", ","), flush=True)
    parado = watts(a, b)

    print("medindo o modelo respondendo", flush=True)
    c, t_c = virada(b)
    respostas, d, t_d, n = [], c, t_c, 0
    while d[0] - c[0] < VIRADAS_GERANDO * 55:
        r = responder(PERGUNTAS[n % len(PERGUNTAS)])
        n += 1
        respostas.append(r)
        print(f"  resposta {n}: {r['pecas']} peças em {r['ate'] - r['de']:.1f} s".replace(".", ","), flush=True)
        agora = ler()
        if agora[0] != d[0]:
            d, t_d = agora, time.time()
    # A janela medida vai de uma publicação a outra; conta só o pedaço de cada resposta que caiu dentro dela.
    dentro = lambda r: max(0.0, min(r["ate"], t_d) - max(r["de"], t_c)) / (r["ate"] - r["de"])
    pecas = sum(r["pecas"] * dentro(r) for r in respostas)
    segundos = d[0] - c[0]
    gerando = watts(c, d)
    por_peca_j = gerando * segundos / pecas
    extra_j = (gerando - parado) * segundos / pecas
    inteiras = [r for r in respostas if r["de"] >= t_c and r["ate"] <= t_d]
    pecas_media = sum(r["pecas"] for r in inteiras) / len(inteiras)
    segundos_media = sum(r["ate"] - r["de"] for r in inteiras) / len(inteiras)
    mostrada = next((r for r in inteiras if "dicas" in r["pergunta"]), inteiras[0])
    medidas = {
        "modelo": MODELO, "parametros": parametros, "bits": bits, "respostas": len(inteiras), "pecasPorResposta": round(pecas_media),
        "paradoW": round(parado, 2), "gerandoW": round(gerando, 2), "segundosMedidos": segundos, "relogioS": round(t_d - t_c, 1),
        "pecasMedidas": round(pecas), "pecasPorSegundo": round(pecas / segundos, 1),
        "joulesPorPeca": round(por_peca_j, 3), "joulesPorPecaSoDoModelo": round(extra_j, 3),
        "whPorResposta": round(por_peca_j * pecas_media / 3600, 4), "whPorRespostaSoDoModelo": round(extra_j * pecas_media / 3600, 4),
        "segundosPorResposta": round(segundos_media, 1),
        "exemplo": {"pergunta": mostrada["pergunta"], "texto": mostrada["texto"], "pecas": mostrada["pecas"], "segundos": round(mostrada["ate"] - mostrada["de"], 1)},
        "medidoEm": time.strftime("%Y-%m-%d"),
    }
    SAIDA.write_text(json.dumps(medidas, ensure_ascii=False, indent=2) + "\n")
    print(f"parado: {parado:.1f} W · respondendo: {gerando:.1f} W".replace(".", ","), flush=True)
    print(f"{medidas['pecasPorSegundo']} peças por segundo · {medidas['whPorResposta']} Wh por resposta de {medidas['pecasPorResposta']} peças".replace(".", ","), flush=True)
    print(f"salvo em dados/{SAIDA.name}", flush=True)


if __name__ == "__main__":
    main()
