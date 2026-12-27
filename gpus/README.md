# Por que a IA roda em placa de vídeo?

[![Fractal de Julia em azul e amarelo, o desenho calculado no teste](wallpaper.png)](wallpaper.png)

Os testes do vídeo [Como funciona uma placa de vídeo](https://youtu.be/cqTAGdXAfk0): a mesma conta feita pelo processador e pela placa, em CUDA, e um modelo de IA respondendo uma pergunta por vez e trinta e duas juntas.

| Medida (26/12/2026) | Processador inteiro | Placa |
|---|---|---|
| Mil tarefas de mil contas | 0,008 ms | 0,025 ms |
| 10 milhões de tarefas de mil contas | 18,80 ms | 0,48 ms |
| Desenho de 1920 × 1080 pontos (fractal) | 6,07 ms | 0,19 ms |
| 56,6 milhões de vértices | 28,24 ms | 0,77 ms |
| Multiplicar tabelas de 8.192 × 8.192 | 0,84 s | 0,026 s |

Em serviço pequeno, o processador ganha.

**O desenho lá de cima** é o do teste: um fractal de Julia com 2.073.600 pontos, cada um calculado por conta própria. O processador levou 6,07 ms e a placa, 0,19 ms. A imagem é a que saiu da placa, colorida depois; a original, em cinza, está em `dados/desenho.png`. Pode baixar e usar como papel de parede: [1920 × 1080](wallpaper.png), a do teste, ou [4K, 3840 × 2160](wallpaper-4k.png), calculada depois num notebook com a mesma conta e as mesmas cores.

| Qwen3-4B respondendo na placa | Uma pergunta por vez | 32 ao mesmo tempo |
|---|---|---|
| Peças por segundo | 229,9 | 4.767 |
| Potência, só da placa | 232 W | 294 W |
| Energia por resposta, só da placa | 0,068 Wh | 0,0041 Wh |

```bash
uv run gpus/experimentos/medir_cuda.py
uv run gpus/experimentos/medir_vertices.py
uv run gpus/experimentos/medir_rtx.py
```

- Precisa de Linux (serve o WSL do Windows) e de uma placa da Nvidia. Os dois primeiros também pedem o `g++` e um processador com AVX2. O terceiro baixa o modelo e leva uns 7 minutos.
- O computador: Intel Core i9-14900KF e RTX 5080 de 16 GB.
- A versão do processador (`cpu.cpp`) usa todos os núcleos e faz oito números por vez em cada um. Comparar a placa com um programa ingênuo inflaria a vantagem dela.
- Os outros testes de `medir_cuda.py`: grupos de 32 fazendo todos o mesmo ou misturados (7,6 vezes mais lento) e quantas contas por número a placa precisa fazer para não ficar esperando a memória.
- Limite: a energia é só a da placa. Não dá para comparar direto com a do [notebook](../datacenters), que é a do computador inteiro.
- O modelo é o Qwen3 de 4 bilhões de parâmetros em 4 bits (`Qwen/Qwen3-4B-AWQ`, licença Apache 2.0), rodado com o vLLM.
- `dados/placa-vertices.npy` tem os 56.602 vértices da placa de vídeo em 3D que aparece no vídeo. `dados/terminal-*.json` são as gravações das sessões.
