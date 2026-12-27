# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["cupy-cuda13x[ctk]", "numpy", "pillow", "nvidia-ml-py"]
# ///
"""Cinco experimentos em CUDA na RTX 5080, contra o processador do mesmo computador: sai daqui `medidas-cuda.json`.

uso (no Linux, com placa da Nvidia e g++): uv run gpus/experimentos/medir_cuda.py [pasta de saída]

Os kernels são CUDA C de verdade (compilados na hora pelo compilador da Nvidia); as versões do processador estão em
`cpu.cpp`, com a mesma conta, oito números por vez em cada núcleo. Tempo sempre por `perf_counter` e esperando a placa acabar; vale a mediana.
1 desenho: um fractal de 1920 x 1080, cada ponto calculado por uma tarefa independente.
2 fila: a mesma continha repetida por 1, 10, 100... 10 milhões de tarefas. Onde a placa passa o processador?
3 juntos: grupos de 32 que fazem todos o mesmo, e grupos misturados. O trabalho total é idêntico.
4 fome: quantas contas por número a placa precisa fazer para não ficar esperando a memória; e o caminho até a placa.
5 matriz: multiplicar duas tabelas de 8192 x 8192, a conta das redes neurais.
"""
import ctypes
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import cupy as cp
import numpy as np
from PIL import Image

AQUI = Path(__file__).parent
PASTA = Path(sys.argv[1]) if len(sys.argv) > 1 else AQUI.parent / "dados"
NUCLEOS = os.cpu_count()

KERNELS = r"""
__device__ float ponto(int px, int py, int l, int a, int voltas) {
    float cx = -0.8f, cy = 0.156f, x = (px + 0.5f - l * 0.5f) * 3.2f / l, y = (py + 0.5f - a * 0.5f) * 3.2f / l;
    int n = 0;
    while (n < voltas && x * x + y * y < 256.f) { float t = x * x - y * y + cx; y = 2 * x * y + cy; x = t; n++; }
    return n == voltas ? 0.f : n + 1 - log2f(0.5f * log2f(x * x + y * y));
}
extern "C" __global__ void desenho(float* s, int l, int a, int voltas) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < l && y < a) s[y * l + x] = ponto(x, y, l, a, voltas);
}
extern "C" __global__ void tarefas(float* v, long long n, int passos) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float x = v[i]; for (int k = 0; k < passos; k++) x = x * 0.999f + 0.001f; v[i] = x; }
}
// Oito ofícios diferentes. Num grupo de 32 com ofícios misturados, cada um espera a vez dos outros.
extern "C" __global__ void oficios(float* v, const int* qual, int n, int passos) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = v[i];
    switch (qual[i]) {
        case 0: for (int k = 0; k < passos; k++) x = x * 0.999f + 0.001f; break;
        case 1: for (int k = 0; k < passos; k++) x = x * 0.998f + 0.002f; break;
        case 2: for (int k = 0; k < passos; k++) x = x * 0.997f - 0.001f; break;
        case 3: for (int k = 0; k < passos; k++) x = x * 0.996f - 0.002f; break;
        case 4: for (int k = 0; k < passos; k++) x = x * 0.995f + 0.003f; break;
        case 5: for (int k = 0; k < passos; k++) x = x * 0.994f - 0.003f; break;
        case 6: for (int k = 0; k < passos; k++) x = x * 0.993f + 0.004f; break;
        default: for (int k = 0; k < passos; k++) x = x * 0.992f - 0.004f;
    }
    v[i] = x;
}
"""


def diz(texto):
    print(re.sub(r"(?<=\d)\.(?=\d)", ",", texto), flush=True)


def tempo(faz, vezes=7, antes=None):
    faz()
    r = []
    for _ in range(vezes):
        if antes:
            antes()
        cp.cuda.Device().synchronize()
        t = time.perf_counter()
        faz()
        cp.cuda.Device().synchronize()
        r.append(time.perf_counter() - t)
    return statistics.median(r)


def ms(s):
    return f"{s * 1e3:.2f} ms" if s < 0.1 else f"{s:.2f} s"


def main():
    PASTA.mkdir(parents=True, exist_ok=True)
    so = "/tmp/cpu.so"
    subprocess.run(["g++", "-O3", "-march=native", "-ffast-math", "-fopenmp", "-shared", "-fPIC", str(AQUI / "cpu.cpp"), "-o", so], check=True)
    c = ctypes.CDLL(so)
    f = lambda a: a.ctypes.data_as(ctypes.c_void_p)
    i64 = ctypes.c_int64
    mod = cp.RawModule(code=KERNELS)
    kd, kt, ko = (mod.get_function(n) for n in ("desenho", "tarefas", "oficios"))
    med = {"placa": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(), "blocos": cp.cuda.Device(0).attributes["MultiProcessorCount"], "fiosDoProcessador": NUCLEOS}
    diz(f"{med['placa']}: {med['blocos']} blocos de 128 núcleos")

    l, a, voltas = 1920, 1080, 2000
    diz(f"1. desenho de {l} x {a} pontos")
    s_cpu, s_gpu = np.zeros((a, l), "f4"), cp.zeros((a, l), "f4")
    um = tempo(lambda: c.desenho(f(s_cpu), l, a, voltas, 1), 3)
    todos = tempo(lambda: c.desenho(f(s_cpu), l, a, voltas, NUCLEOS), 40)
    placa = tempo(lambda: kd((l // 8, a // 8), (8, 8), (s_gpu, cp.int32(l), cp.int32(a), cp.int32(voltas))), 30)
    igual = float(np.mean(np.abs(s_cpu - s_gpu.get()) < 1))
    med["desenho"] = {"largura": l, "altura": a, "voltas": voltas, "umNucleoS": um, "todosS": todos, "placaS": placa, "pontosIguais": igual, "linhasDeUmNucleoNoTempoDaPlaca": placa / um * a}
    med["desenho"]["voltasPorPonto"] = float(s_cpu.mean())
    v = np.log1p(s_gpu.get()); v /= v.max()
    np.save(PASTA / "desenho.npy", v.astype("f2"))
    Image.fromarray((v * 255).astype("u1")).save(PASTA / "desenho.png")
    diz(f"  um núcleo do processador: {ms(um)}")
    diz(f"  processador inteiro: {ms(todos)}")
    diz(f"  placa: {ms(placa)}")

    passos = 1000
    diz(f"2. fila: {passos} contas por tarefa")
    linhas = []
    for n in (1, 10, 100, 1000, 10_000, 100_000, 1_000_000, 10_000_000):
        vc, vg = np.random.rand(n).astype("f4"), cp.random.rand(n, dtype="f4")
        t1 = tempo(lambda: c.tarefas(f(vc), i64(n), passos, 1), 5 if n < 1e6 else 1)
        tn = tempo(lambda: c.tarefas(f(vc), i64(n), passos, NUCLEOS), 7 if n < 1e7 else 3)
        tg = tempo(lambda: kt((-(-n // 256),), (256,), (vg, cp.int64(n), cp.int32(passos))), 15)
        linhas.append({"tarefas": n, "umNucleoS": t1, "todosS": tn, "placaS": tg})
        diz(f"  {n:>8} tarefas: um núcleo {ms(t1)} · todos {ms(tn)} · placa {ms(tg)}")
    med["fila"] = {"contasPorTarefa": passos, "medidas": linhas}

    n, passos = 1 << 22, 4000
    diz("3. grupos de 32: juntos e misturados")
    vg = cp.random.rand(n, dtype="f4")
    mist = cp.random.randint(0, 8, n, dtype="i4")
    junt = cp.sort(mist)
    corre = lambda q: tempo(lambda: ko((n // 256,), (256,), (vg, q, cp.int32(n), cp.int32(passos))), 9)
    tj, tm = corre(junt), corre(mist)
    med["juntos"] = {"tarefas": n, "oficios": 8, "juntosS": tj, "misturadosS": tm, "vezes": tm / tj}
    diz(f"  juntos: {ms(tj)}")
    diz(f"  misturados: {ms(tm)}")

    diz("4. fome de memória")
    n = 1 << 28
    x = cp.random.rand(n, dtype="f4")
    fome = []
    for k in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512):
        t = tempo(lambda: kt((n // 256,), (256,), (x, cp.int64(n), cp.int32(k))), 5)
        fome.append({"contasPorNumero": k, "trilhoesPorSegundo": n * k * 2 / t / 1e12, "memoriaGBs": n * 8 / t / 1e9})
        diz(f"  {k:>3} por número: {fome[-1]['trilhoesPorSegundo']:.1f} trilhões por segundo")
    y = cp.empty_like(x)
    placa_gb = 2 * x.nbytes / tempo(lambda: cp.copyto(y, x), 9) / 1e9
    m = 1 << 26
    preso = cp.cuda.alloc_pinned_memory(m * 4)
    host = np.frombuffer(preso, "f4", m); host[:] = 1
    alvo = cp.empty(m, "f4")
    ida = host.nbytes / tempo(lambda: alvo.set(host), 9) / 1e9
    va, vb, vc = (np.ones(1 << 27, "f4") for _ in range(3))
    ram = 3 * va.nbytes / min(tempo(lambda: c.triade(f(va), f(vb), f(vc), i64(va.size), q), 5) for q in (8, 16, NUCLEOS)) / 1e9
    med["fome"] = {"medidas": fome, "memoriaDaPlacaGBs": placa_gb, "caminhoAtePlacaGBs": ida, "memoriaRamGBs": ram}
    diz(f"  memória da placa {placa_gb:.0f} GB/s · RAM {ram:.0f} GB/s · caminho até a placa {ida:.0f} GB/s")
    del x, y, alvo
    cp.get_default_memory_pool().free_all_blocks()

    n = 8192
    diz(f"5. multiplicar tabelas de {n} x {n}")
    ga, gb = (cp.random.rand(n, n, dtype="f4") for _ in range(2))
    na, nb = ga.get(), gb.get()
    tp = tempo(lambda: cp.matmul(ga, gb), 7)
    tc = tempo(lambda: na @ nb, 3)
    med["matriz"] = {"lado": n, "contas": 2 * n**3, "processadorS": tc, "placaS": tp, "vezes": tc / tp, "trilhoesPorSegundoPlaca": 2 * n**3 / tp / 1e12, "trilhoesPorSegundoProcessador": 2 * n**3 / tc / 1e12}
    diz(f"  processador: {ms(tc)}")
    diz(f"  placa: {ms(tp)}")
    med["medidoEm"] = time.strftime("%Y-%m-%d")
    (PASTA / "medidas-cuda.json").write_text(json.dumps(med, ensure_ascii=False, indent=2) + "\n")
    diz("salvo em dados/medidas-cuda.json")


if __name__ == "__main__":
    main()
