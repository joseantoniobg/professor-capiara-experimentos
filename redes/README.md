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

## Crédito dos dados

Coleção MNIST, de Yann LeCun, Corinna Cortes e Christopher Burges, derivada de bases do NIST. As fontes não concordam sobre a licença: a [Keras](https://keras.io/api/datasets/mnist/) informa Creative Commons Atribuição-CompartilhaIgual 3.0, e a [ficha no Hugging Face](https://huggingface.co/datasets/ylecun/mnist), MIT. Os algarismos em `dados/colecao.png` e em `dados/rede.json` vêm dela e seguem a licença dela, não a deste repositório.
