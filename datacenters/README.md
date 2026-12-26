# Quanta energia uma resposta de IA gasta?

O Mac calcula sozinho a potência que o sistema inteiro puxa e publica a soma cerca de uma vez por minuto. O programa mede o computador parado, depois com um modelo aberto respondendo perguntas sem parar, e divide a energia pelas respostas.

| Medida (24/12/2026) | Valor |
|---|---|
| Computador parado | 7,49 W |
| Respondendo perguntas | 57,53 W |
| Energia por resposta | 0,0448 Wh (computador inteiro) |
| Tempo por resposta | 2,8 s |
| Respostas medidas | 107, em 5 minutos |

**A comparação do vídeo:** um chuveiro de 5.500 W gasta 1,53 Wh em um segundo. Dividido por 0,0448 Wh, dá 34 respostas.

```bash
uv run datacenters/experimentos/medir.py
```

- Só funciona em notebook da Apple (usa o `mlx-lm` e o medidor da bateria). Deixe na tomada, com a bateria cheia e sem outros programas pesados. Leva uns 10 minutos.
- O modelo é o Qwen3 de 4 bilhões de parâmetros em 4 bits (`mlx-community/Qwen3-4B-4bit`, licença Apache 2.0).
- Limites: é um modelo pequeno, uma pergunta por vez, com respostas de até 400 peças. Não representa um data center, que usa modelos muito maiores e atende muita gente ao mesmo tempo.
- `dados/medidas.json` tem o resultado; `dados/terminal.json`, a gravação da sessão que aparece no vídeo.
