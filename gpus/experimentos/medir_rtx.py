# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["vllm", "nvidia-ml-py"]
# ///
"""O mesmo experimento de `datacenters/experimentos/medir.py`, agora numa RTX 5080: sai daqui `medidas-rtx.json`.

uso (no Linux, com placa da Nvidia): uv run gpus/experimentos/medir_rtx.py [pasta de saída]

Mesmo modelo (Qwen3 de 4 bilhões, 4 bits), mesmas oito perguntas, mesmo sorteio e mesmo teto de peças. Muda o
programa que roda o modelo: no Mac é o MLX, aqui é o vLLM com a versão de 4 bits (AWQ) publicada pela Qwen.
ATENÇÃO ao comparar: no notebook a potência é do computador inteiro (tela, processador, memória); aqui é só da
PLACA DE VÍDEO, pelo contador de energia da própria Nvidia (NVML, em milijoules desde que o driver subiu). Falta o
processador, a memória, as ventoinhas e a perda da fonte: a energia da tomada é maior do que esta.

Três medidas: placa parada com o modelo carregado; uma pergunta por vez, como no notebook; 32 perguntas ao mesmo
tempo, que é como um data center trabalha.
"""
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path

# O vLLM escreve muito na tela: a saída de verdade fica guardada para as nossas linhas e o resto vai para o erro.
TELA = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)
os.environ["VLLM_LOGGING_LEVEL"] = "ERROR"

import pynvml as nv

MODELO = "Qwen/Qwen3-4B-AWQ"
PARADO_S, UMA_S, JUNTAS_S, JUNTAS = 60, 150, 60, 32
PECAS = 400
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


def diz(texto):
    print(texto.replace(".", ","), file=TELA, flush=True)


class Medidor:
    """Energia pelo contador da placa e, para conferir, a potência amostrada dez vezes por segundo."""

    def __init__(self, placa):
        self.placa, self.amostras, self.ligado = placa, [], True

    def __enter__(self):
        self.e0, self.t0 = nv.nvmlDeviceGetTotalEnergyConsumption(self.placa), time.perf_counter()
        self.fio = threading.Thread(target=self.olhar)
        self.fio.start()
        return self

    def olhar(self):
        while self.ligado:
            self.amostras.append(nv.nvmlDeviceGetPowerUsage(self.placa) / 1000)
            time.sleep(0.1)

    def __exit__(self, *_):
        self.segundos = time.perf_counter() - self.t0
        self.joules = (nv.nvmlDeviceGetTotalEnergyConsumption(self.placa) - self.e0) / 1000
        self.ligado = False
        self.fio.join()
        self.watts = self.joules / self.segundos
        self.amostrado = sum(self.amostras) / len(self.amostras)


def resumo(m, respostas, parado):
    pecas = sum(r["pecas"] for r in respostas)
    return {
        "respostas": len(respostas), "pecasPorResposta": round(pecas / len(respostas)), "segundosMedidos": round(m.segundos, 1),
        "placaW": round(m.watts, 1), "placaWAmostrada": round(m.amostrado, 1), "placaWMaxima": round(max(m.amostras), 1),
        "pecasPorSegundo": round(pecas / m.segundos, 1), "respostasPorSegundo": round(len(respostas) / m.segundos, 2),
        "joulesPorPeca": round(m.joules / pecas, 4), "whPorResposta": round(m.joules / len(respostas) / 3600, 5),
        "whPorRespostaSoDoModelo": round((m.joules - parado * m.segundos) / len(respostas) / 3600, 5),
    }


def main():
    from vllm import LLM, SamplingParams

    logging.disable(logging.WARNING)
    pasta = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent.parent / "dados"
    nv.nvmlInit()
    placa = nv.nvmlDeviceGetHandleByIndex(0)
    diz(f"carregando {MODELO}")
    # Sem reaproveitar o começo das perguntas repetidas: no notebook cada resposta também foi calculada inteira.
    modelo = LLM(MODELO, max_model_len=2048, max_num_seqs=JUNTAS, gpu_memory_utilization=0.6, enable_prefix_caching=False, disable_log_stats=True)
    sorteio = SamplingParams(temperature=0.6, top_p=0.9, max_tokens=PECAS)
    conversas = [[{"role": "user", "content": p}] for p in PERGUNTAS]

    def responder(lista):
        saidas = modelo.chat([conversas[i % len(conversas)] for i in lista], sorteio, use_tqdm=False, chat_template_kwargs={"enable_thinking": False})
        return [{"pergunta": PERGUNTAS[i % len(PERGUNTAS)], "pecas": len(s.outputs[0].token_ids), "texto": s.outputs[0].text.strip(), "fim": s.outputs[0].finish_reason} for i, s in zip(lista, saidas)]

    responder(range(JUNTAS * 2))  # aquece
    time.sleep(10)

    diz("medindo a placa parada")
    with Medidor(placa) as m0:
        time.sleep(PARADO_S)
    diz(f"  {m0.watts:.1f} W")

    diz("uma pergunta por vez")
    uma, tempos = [], []
    with Medidor(placa) as m1:
        while time.perf_counter() - m1.t0 < UMA_S:
            t = time.perf_counter()
            uma += responder([len(uma)])
            tempos.append(time.perf_counter() - t)
            if len(uma) % 10 == 1:
                diz(f"  resposta {len(uma)}: {uma[-1]['pecas']} peças em {tempos[-1]:.1f} s")
    r1 = {**resumo(m1, uma, m0.watts), "segundosPorResposta": round(sum(tempos) / len(tempos), 2)}
    diz(f"  {r1['placaW']} W · {r1['pecasPorSegundo']} peças por segundo")

    time.sleep(5)
    diz(f"{JUNTAS} perguntas ao mesmo tempo")
    # Uma fila só, do tamanho que enche o tempo pedido: quando uma resposta acaba, a próxima entra no lugar.
    t = time.perf_counter()
    responder(range(JUNTAS * 4))
    fila = max(JUNTAS * 8, int(JUNTAS * 4 * JUNTAS_S / (time.perf_counter() - t)))
    with Medidor(placa) as m2:
        juntas = responder(range(fila))
    r2 = {**resumo(m2, juntas, m0.watts), "aoMesmoTempo": JUNTAS}
    diz(f"  {r2['respostas']} respostas em {r2['segundosMedidos']} s")
    diz(f"  {r2['placaW']} W · {r2['pecasPorSegundo']} peças por segundo")

    medidas = {
        "modelo": MODELO, "programa": "vLLM", "bits": 4, "oQueFoiMedido": "só a placa de vídeo (contador de energia da Nvidia)",
        "placa": nv.nvmlDeviceGetName(placa), "limiteW": nv.nvmlDeviceGetEnforcedPowerLimit(placa) / 1000, "paradoW": round(m0.watts, 1),
        "umaPorVez": r1, "juntas": r2, "cortadasNoTeto": {"umaPorVez": sum(r["fim"] == "length" for r in uma), "juntas": sum(r["fim"] == "length" for r in juntas)},
        "exemplos": uma[:len(PERGUNTAS)], "exemplosJuntas": juntas[:len(PERGUNTAS)], "medidoEm": time.strftime("%Y-%m-%d"),
    }
    (pasta / "medidas-rtx.json").write_text(json.dumps(medidas, ensure_ascii=False, indent=2) + "\n")
    diz(f"uma por vez: {r1['whPorResposta'] * 1000:.1f} mWh por resposta")
    diz(f"{JUNTAS} juntas: {r2['whPorResposta'] * 1000:.1f} mWh por resposta")


if __name__ == "__main__":
    main()
