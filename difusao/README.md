# Uma imagem que nasce do ruído

O Stable Diffusion 1.5 rodando num notebook, com tudo que acontece no caminho guardado: cada passo da limpeza, a atenção de cada palavra e o efeito de mudar o texto.

```bash
cd difusao/experimentos
uv run gerar.py explorar "a photo of a capybara wearing sunglasses on the beach" 2,3,13,22
uv run gerar.py amostras 22 2,3,13   # precisa da foto recortada, ver abaixo
uv run texto.py ligar
```

- Modelo: `stable-diffusion-v1-5/stable-diffusion-v1-5` (licença CreativeML Open RAIL-M). São uns 2 GB de download.
- Leitor de texto: `openai/clip-vit-large-patch14` (licença MIT).
- A foto real usada para mostrar a imagem se desfazendo em ruído é do Pixabay e [não vem junto](https://pixabay.com/photos/capybara-rodent-animal-big-mammal-4180603/). Baixe e salve em `difusao/dados/capivara-original.jpg` para rodar `foto`, `direto` e `camadas.py`.
- As imagens geradas também ficam de fora, pelo tamanho; com as mesmas sementes, saem parecidas.
