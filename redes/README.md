# Uma rede neural que aprende a ler números

784 entradas, duas camadas de 16 neurônios e 10 saídas: 13.002 parâmetros, escritos só com NumPy. Os dados são a coleção MNIST (60.000 exemplos de treino e 10.000 de teste).

| | Antes do treino | Depois |
|---|---|---|
| Acerto no teste | 10,7% | 95,44% |
| Erro médio | 2,593 | 0,156 |

```bash
uv run redes/experimentos/treinar.py
```

O treino levou 1,6 segundo. `dados/rede.json` tem a curva do erro, os exemplos do vídeo e os 12 erros mostrados na tela. As imagens dos algarismos e dos pesos são geradas de novo ao rodar.
