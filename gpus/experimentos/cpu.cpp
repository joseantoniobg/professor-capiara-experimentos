// As mesmas contas dos kernels em CUDA, escritas para o processador. Compilar com: g++ -O3 -march=native -ffast-math -fopenmp
// Para a comparação ser justa, cada núcleo trabalha com 8 números por vez (as instruções AVX2 do i9), e não com um.
#include <cmath>
#include <cstdint>
#include <immintrin.h>
#include <omp.h>
typedef float f8 __attribute__((vector_size(32)));
typedef int32_t i8 __attribute__((vector_size(32)));

static inline void oito_pontos(float* s, int px, int py, int l, int a, int voltas) {
    f8 cx = {}, cy = {}, x, y = {}, fx = {}, fy = {};
    i8 n = {}, vivo = ~i8{};
    cx += -0.8f; cy += 0.156f; y += (py + 0.5f - a * 0.5f) * 3.2f / l;
    for (int k = 0; k < 8; k++) x[k] = (px + k + 0.5f - l * 0.5f) * 3.2f / l;
    for (int v = 0; v < voltas; v++) {
        vivo &= (i8)(x * x + y * y < 256.f);  // quem já escapou para de contar e guarda onde parou
        if (_mm256_movemask_ps((__m256)vivo) == 0) break;
        n -= vivo;
        f8 t = x * x - y * y + cx, u = 2 * x * y + cy;
        x = vivo ? t : x; y = vivo ? u : y;
    }
    for (int k = 0; k < 8 && px + k < l; k++) s[k] = n[k] == voltas ? 0.f : n[k] + 1 - std::log2(0.5f * std::log2(x[k] * x[k] + y[k] * y[k]));
}
extern "C" {
void desenho(float* s, int l, int a, int voltas, int fios) {
#pragma omp parallel for schedule(dynamic, 4) num_threads(fios)
    for (int y = 0; y < a; y++) for (int x = 0; x < l; x += 8) oito_pontos(s + (int64_t)y * l + x, x, y, l, a, voltas);
}
void tarefas(float* v, int64_t n, int passos, int fios) {
    const int L = 64;  // blocos de 64 números: 8 instruções de 8, para o núcleo não esperar uma conta terminar
#pragma omp parallel for if (fios > 1) num_threads(fios)
    for (int64_t b = 0; b < n; b += L) {
        float t[L] = {};
        int q = n - b < L ? n - b : L;
        for (int i = 0; i < q; i++) t[i] = v[b + i];
        int usa = (q + 7) / 8 * 8;
        for (int k = 0; k < passos; k++)
#pragma omp simd
            for (int i = 0; i < usa; i++) t[i] = t[i] * 0.999f + 0.001f;
        for (int i = 0; i < q; i++) v[b + i] = t[i];
    }
}
void triade(float* a, const float* b, const float* c, int64_t n, int fios) {
#pragma omp parallel for num_threads(fios)
    for (int64_t i = 0; i < n; i++) a[i] = b[i] * 0.5f + c[i];
}
// Um objeto com `nv` vértices, em `copias` lugares: gira, muda de tamanho e leva até o lugar (matriz de 3 x 4 por cópia).
void coloca(const float* x, const float* y, const float* z, int nv, const float* m, int copias, float* s, int fios) {
#pragma omp parallel for num_threads(fios)
    for (int c = 0; c < copias; c++) {
        const float* q = m + c * 12;
        float *sx = s + (int64_t)c * 3 * nv, *sy = sx + nv, *sz = sy + nv;
#pragma omp simd
        for (int i = 0; i < nv; i++) {
            sx[i] = q[0] * x[i] + q[1] * y[i] + q[2] * z[i] + q[3];
            sy[i] = q[4] * x[i] + q[5] * y[i] + q[6] * z[i] + q[7];
            sz[i] = q[8] * x[i] + q[9] * y[i] + q[10] * z[i] + q[11];
        }
    }
}
}
