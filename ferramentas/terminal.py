"""Grava uma sessão de terminal de verdade, para o vídeo mostrar o experimento rodando.

uso: python3 ferramentas/terminal.py saida.json [--mostrar "comando como aparece na tela"] -- comando e argumentos

Roda o comando, guarda cada linha que ele escreve com o instante em que saiu e, a cada meio
segundo, o uso de processador e de memória do processo e dos filhos dele (lidos do `ps`).
O quadro `Terminal` desenha isso como uma janela de terminal. Nada é inventado: se a linha
não saiu do programa, não aparece. O que identifica a pessoa (pasta pessoal, nome da máquina)
não é gravado; o chip e a memória do computador, sim.
"""
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime

saida, resto = sys.argv[1], sys.argv[2:]
mostrar = None
if resto[0] == "--mostrar":
    mostrar, resto = resto[1], resto[2:]
comando = resto[resto.index("--") + 1 :]
CASA = os.path.expanduser("~")


def do_sistema(chave):
    return subprocess.run(["sysctl", "-n", chave], capture_output=True, text=True).stdout.strip()


def arvore(raiz):
    """Soma processador (%) e memória (MB) do processo e de todos os descendentes."""
    tabela = subprocess.run(["ps", "-axo", "pid=,ppid=,%cpu=,rss="], capture_output=True, text=True).stdout
    filhos, dados = {}, {}
    for linha in tabela.splitlines():
        pid, pai, cpu, rss = linha.split()
        filhos.setdefault(int(pai), []).append(int(pid))
        dados[int(pid)] = (float(cpu.replace(",", ".")), int(rss))
    fila, cpu, rss, quantos = [raiz], 0.0, 0, 0
    while fila:
        pid = fila.pop()
        if pid in dados:
            cpu, rss, quantos = cpu + dados[pid][0], rss + dados[pid][1], quantos + 1
        fila += filhos.get(pid, [])
    return {"cpu": round(cpu), "memMB": round(rss / 1024), "processos": quantos}


inicio = time.monotonic()
quando = datetime.now()
processo = subprocess.Popen(comando, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1, env={**os.environ, "PYTHONUNBUFFERED": "1"})
linhas, amostras = [], []


def vigiar():
    while processo.poll() is None:
        amostras.append({"t": round(time.monotonic() - inicio, 2), **arvore(processo.pid)})
        time.sleep(0.5)


vigia = threading.Thread(target=vigiar)
vigia.start()
for linha in processo.stdout:
    texto = linha.rstrip("\n").replace(CASA, "~")
    linhas.append({"t": round(time.monotonic() - inicio, 2), "texto": texto})
    print(texto)
codigo = processo.wait()
vigia.join()
gravacao = {
    "comando": mostrar or " ".join(comando).replace(CASA, "~"),
    "data": quando.strftime("%Y-%m-%d"),
    "duracaoS": round(time.monotonic() - inicio, 2),
    "saida": codigo,
    "maquina": {"chip": do_sistema("machdep.cpu.brand_string"), "memoriaGB": round(int(do_sistema("hw.memsize")) / 2**30), "nucleos": int(do_sistema("hw.ncpu"))},
    "linhas": linhas,
    "amostras": amostras,
}
with open(saida, "w", encoding="utf-8") as arquivo:
    json.dump(gravacao, arquivo, ensure_ascii=False, indent=1)
    arquivo.write("\n")
print(f"gravado {saida}: {len(linhas)} linhas, {gravacao['duracaoS']} s, pico de {max((a['memMB'] for a in amostras), default=0)} MB", file=sys.stderr)
sys.exit(codigo)
