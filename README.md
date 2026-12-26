# Experimentos do Professor Capiara

Os programas que rodei de verdade para os vídeos do canal [Professor Capiara](https://www.youtube.com/@profCapiara), com os números que saíram deles. Quando um vídeo diz "medido neste notebook", o número está aqui.

| Vídeo | O que foi medido | Pasta |
|---|---|---|
| [Como a IA cria imagens](https://youtu.be/dNBQcrxlJQ4) | O Stable Diffusion 1.5 passo a passo: do ruído à imagem, a atenção de cada palavra, a força do texto | [`difusao`](difusao) |
| [Redes neurais](https://youtu.be/t5VClAiVxjM) | Uma rede de 13.002 parâmetros aprendendo a ler números escritos à mão, do zero | [`redes`](redes) |
| [Transformer](https://youtu.be/TW9NbtsYvxQ) | Para onde a palavra "ela" olha, em dois modelos em português | [`transformer`](transformer) |
| Data centers (em breve) | Quanta energia um modelo de IA gasta para responder a uma pergunta num notebook | [`datacenters`](datacenters) |

## Como rodar

Só precisa do [uv](https://docs.astral.sh/uv/): cada programa diz no próprio cabeçalho de quais bibliotecas precisa, e o `uv` instala sozinho.

```bash
uv run redes/experimentos/treinar.py
```

Comece por esse: não precisa de placa de vídeo e baixa só a coleção MNIST. Os outros baixam modelos abertos, de centenas de megabytes a alguns gigabytes.

## O computador

Os números guardados saíram de um notebook com chip Apple M5 Pro e 24 GB de memória. Em outra máquina, tempo e energia mudam. O que depende de sorteio usa semente fixa, mas pode variar um pouco entre versões das bibliotecas.

Cada pasta tem `experimentos/` (os programas) e `dados/` (o que saiu deles e apareceu no vídeo). Em [`ferramentas/terminal.py`](ferramentas/terminal.py) está o gravador das sessões de terminal que aparecem nos vídeos.

Achou um erro ou chegou a outro número? Abra uma *issue*.

## Licença

Código sob a licença MIT. Os modelos e as coleções de dados têm licenças próprias, citadas em cada pasta.
