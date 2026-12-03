# Cachoeira · GPU Bench

Benchmark e teste de estresse de GPU para Linux, feito em Rust com wgpu e egui. A cena em tempo real percorre um cânion com uma cachoeira, um lago com ondas, um monólito espelhado e esferas cromadas. Abra a janela para explorar a cena e ajustar a carga, ou rode sem janela para medir e comparar configurações.

![Vista geral do cânion com o lago e a cachoeira ao fundo](docs/screenshots/overview.webp)

## Rodar

A versão foi testada no NixOS com Rust 1.98, Vulkan e PipeWire. O launcher usa o `nix-shell` para carregar as bibliotecas do sistema, o FFmpeg e o player de áudio. Tenha o Rust com Cargo e um driver Vulkan disponíveis. A janela usa Wayland ou X11.

```bash
git clone git@github.com:Gaok1/cachoeira-gpu-bench.git
cd cachoeira-gpu-bench
./visual
```

A janela abre no voo cinemático, com o preset **Alto**. Há seis presets, de `baixo` a `insano`. Use `./visual --preset baixo` para começar com uma carga menor.

| Tecla | Ação |
| --- | --- |
| `1` a `7` | Vai para vista geral, cachoeira, lago, espelho, esferas, grama ou cânion |
| `C` | Alterna entre câmera livre, órbita e voo cinemático |
| Botão direito + mouse e `W A S D Q E` | Olha e se move na câmera livre. `Shift` acelera |
| `F1` / `F11` | Mostra ou oculta a interface / alterna tela cheia |
| `F8` | Silencia ou reativa o áudio ambiente |
| `P` | Pausa ou retoma a animação |
| `F12` | Salva uma captura em `~/Pictures/cachoeira/` |
| `B` / `Esc` | Inicia / interrompe o benchmark |

## Capturas

| Cachoeira | Lago |
| --- | --- |
| ![Queda d'água, paredão e respingos](docs/screenshots/waterfall.webp) | ![Ondas e reflexos no lago](docs/screenshots/lake.webp) |
| **Espelho** | **Esferas** |
| ![Monólito refletindo a paisagem](docs/screenshots/mirror.webp) | ![Esferas cromadas na margem](docs/screenshots/spheres.webp) |
| **Grama** | **Cânion** |
| ![Grama próxima à câmera com o cânion ao fundo](docs/screenshots/grass.webp) | ![Vista do cânion e do rio no alto do paredão](docs/screenshots/canyon.webp) |

## Medir a GPU

A interface mostra FPS, tempos de CPU e GPU por etapa e módulo, uso de VRAM e os sensores que o driver expõe. Dá para desligar partes da cena, subir a resolução interna e configurar separadamente a carga de compute e a ocupação de VRAM.

Para gerar as capturas e medir sem abrir a janela, rode na raiz do repositório:

```bash
./visual --headless --preset alto --width 1920 --height 1080 \
  --shot all --frames 120 --warmup 30 \
  --screenshot "$PWD/capturas" --json "$PWD/capturas/report.json"
```

O comando salva os sete enquadramentos e mede os frames na vista geral. Para medir durante o voo da câmera, use `--bench 30`. Para listar os valores configuráveis, use `./visual --list-settings`. Por exemplo, `--set water.fft_size=512` muda a resolução da FFT de ondas.

| GPU e configuração | FPS médio | 1% low | GPU por frame |
| --- | ---: | ---: | ---: |
| Radeon RX 9060 XT · RADV / Mesa 26.1.8 · Alto · 1920×1080 | 67,0 | 30,8 | 10,75 ms |

A rodada acima mediu 120 frames, sem erros de validação do wgpu ou de alocação. O [relatório JSON](docs/benchmarks/rx-9060-xt-alto-1080p.json) inclui os tempos por módulo e etapa, a resolução interna e os sensores disponíveis.

## Como a cena é montada

- O terreno e os materiais são procedurais. Rochas instanciadas e lâminas de grama geradas na GPU completam a paisagem.
- O lago usa ondas calculadas por FFT, reflexo planar e refração. A cachoeira combina lâmina d'água, partículas de respingo e névoa.
- O monólito usa reflexo planar, e as esferas usam cubemap. A atmosfera tem céu e nuvens volumétricas, com pós-processamento que inclui exposição e bloom.
- Na janela, a queda e a água ganham volume de perto e continuam audíveis de longe. Grama e folhas acompanham o vento da vegetação, com vento ambiente e pássaros ao fundo. O modo headless é silencioso.

O render, a inicialização da GPU e o profiler estão em [`cachoeira/src/`](cachoeira/src/). Os componentes da cena ficam em [`cachoeira/src/modules/`](cachoeira/src/modules/) e os shaders em [`cachoeira/shaders/`](cachoeira/shaders/). Veja o [guia do crate](cachoeira/README.md) para a referência da CLI, atalhos e créditos dos efeitos sonoros do ElevenLabs.

Para rodar os testes na raiz:

```bash
nix-shell cachoeira/shell.nix --run 'cargo test --manifest-path cachoeira/Cargo.toml --release --locked'
```
