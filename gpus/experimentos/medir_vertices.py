# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["cupy-cuda13x[ctk]", "numpy", "pillow", "nvidia-ml-py"]
# ///
"""Uma ordem, milhões de números: mil cópias da nossa placa 3D, cada uma girada e levada ao seu lugar na cena.

uso: uv run gpus/experimentos/medir_vertices.py [pasta com placa-vertices.npy]. Grava `medidas-vertices.json` na mesma pasta.
Cada vértice passa pela mesma conta (9 multiplicações e 9 somas); só mudam os números. É o primeiro passo de um jogo.
"""
import ctypes, json, subprocess, sys, time
from pathlib import Path

import cupy as cp
import numpy as np

from medir_cuda import AQUI, NUCLEOS, diz, ms, tempo

PASTA = Path(sys.argv[1]) if len(sys.argv) > 1 else AQUI.parent / "dados"
KERNEL = r"""
extern "C" __global__ void coloca(const float* x, const float* y, const float* z, int nv, const float* m, int copias, float* s) {
    long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= (long long)nv * copias) return;
    int c = k / nv, i = k % nv;
    const float* q = m + c * 12;
    float* o = s + (long long)c * 3 * nv + i;
    o[0]      = q[0] * x[i] + q[1] * y[i] + q[2] * z[i] + q[3];
    o[nv]     = q[4] * x[i] + q[5] * y[i] + q[6] * z[i] + q[7];
    o[2 * nv] = q[8] * x[i] + q[9] * y[i] + q[10] * z[i] + q[11];
}
"""
v = np.load(PASTA / "placa-vertices.npy"); nv, copias = len(v), 1000
r = np.random.default_rng(1); g = r.uniform(0, 2 * np.pi, copias); e = r.uniform(0.5, 1.5, copias)
m = np.zeros((copias, 12), "f4")
m[:, 0], m[:, 1], m[:, 4], m[:, 5], m[:, 10] = e * np.cos(g), -e * np.sin(g), e * np.sin(g), e * np.cos(g), e
m[:, 3], m[:, 7], m[:, 11] = r.uniform(-100, 100, (3, copias))
subprocess.run(["g++", "-O3", "-march=native", "-ffast-math", "-fopenmp", "-shared", "-fPIC", str(AQUI / "cpu.cpp"), "-o", "/tmp/cpu.so"], check=True)
c, f = ctypes.CDLL("/tmp/cpu.so"), lambda a: a.ctypes.data_as(ctypes.c_void_p)
x, y, z = (np.ascontiguousarray(v[:, k]) for k in range(3))
s = np.zeros((copias, 3, nv), "f4")
diz(f"um objeto de {nv} vértices, {copias} cópias: {nv * copias / 1e6:.1f} milhões de vértices")
um = tempo(lambda: c.coloca(f(x), f(y), f(z), nv, f(m), copias, f(s), 1), 5)
todos = min(tempo(lambda: c.coloca(f(x), f(y), f(z), nv, f(m), copias, f(s), q), 15) for q in (8, 16, NUCLEOS))
k = cp.RawKernel(KERNEL, "coloca")
gx, gy, gz, gm, gs = cp.asarray(x), cp.asarray(y), cp.asarray(z), cp.asarray(m), cp.empty((copias, 3, nv), "f4")
placa = tempo(lambda: k((-(-nv * copias // 256),), (256,), (gx, gy, gz, cp.int32(nv), gm, cp.int32(copias), gs)), 30)
dif = float(np.abs(gs.get() - s).max())
diz(f"  um núcleo do processador: {ms(um)}")
diz(f"  processador inteiro: {ms(todos)}")
diz(f"  placa: {ms(placa)}")
diz(f"  maior diferença entre os resultados: {dif:.5f}")
(PASTA / "medidas-vertices.json").write_text(json.dumps({"vertices": nv, "copias": copias, "contasPorVertice": 18, "umNucleoS": um, "todosS": todos, "placaS": placa, "maiorDiferenca": dif, "medidoEm": time.strftime("%Y-%m-%d")}, ensure_ascii=False, indent=2) + "\n")
