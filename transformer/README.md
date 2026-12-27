# Para onde a palavra "ela" olha

> A capivara não atravessou a ponte porque ela estava muito cansada.

Quem estava cansada, a capivara ou a ponte? O experimento abre dois modelos em português e mede a atenção, os vetores e as apostas para a próxima palavra.

```bash
uv run transformer/experimentos/medir.py
```

- **BERTimbau base** (`neuralmind/bert-base-portuguese-cased`, licença MIT): a atenção do "ela" e os dois sentidos de "manga".
- **GPT-2 pequeno em português** (`pierreguillou/gpt2-small-portuguese`, licença MIT): as peças do texto e as apostas para a próxima.

A cabeça de atenção mostrada (camada 9, cabeça 3) foi escolhida entre as 144 do modelo, com `explorar.py`, porque troca de dono conforme o fim da frase. É um exemplo escolhido a dedo, não uma média do modelo.

Os pesos são lidos do arquivo do Flax, que é só dados. O formato antigo do PyTorch pode executar código ao ser aberto.
