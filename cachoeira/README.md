# Cachoeira · GPU Bench

Cena pesada em tempo real (vale com cachoeira, lago com ondas FFT, espelho monólito, esferas
cromadas, grama, rochas, céu volumétrico) para estressar e medir a GPU, com painel para
ligar/desligar e escalar cada recurso, gráficos ao vivo e modo benchmark com pontuação.
Rust + wgpu 30 (Vulkan) + egui 0.38.

## Rodar

```bash
cd ~/Pessoal/gpu-stress
./visual                       # janela (nix-shell + cargo run --release)
./visual --preset ultra        # preset inicial: baixo, medio, alto (padrão), ultra, extremo, insano
./visual --set render.render_scale=1.5 --set water.fft_size=512
```

A janela abre na câmera **Cinemática**: um voo em laço (~2 min) que chega alto pelo sul, rasa a
grama, contorna as esferas, cruza o lago rente à água até a base da cachoeira, sobe pelo paredão,
sobrevoa o rio e o cânion, volta pelo lip e passa pelo espelho. É o mesmo caminho do benchmark.
Botão direito (arrastar) ou WASD/Q/E assume a câmera (vira Livre); C volta a ciclar.

## Atalhos

| Tecla | Ação |
|---|---|
| C | cicla câmera: Cinemática → Órbita → Livre |
| botão direito + mouse | olhar (passa para a câmera Livre) |
| W A S D / Q E / Shift | mover / descer-subir / correr (passa para a Livre) |
| roda do mouse | velocidade da câmera livre (na Órbita: zoom) |
| 1–7 | shots fixos: overview, waterfall, lake, mirror, spheres, grass, canyon |
| P | pausa o tempo da animação (a GPU continua renderizando) |
| B | inicia benchmark |
| F1 | mostra/oculta a UI |
| F8 | ativa/desativa o som ambiente |
| F11 | tela cheia |
| F12 | screenshot (`~/Pictures/cachoeira/`) |
| Esc | sai do benchmark / tela cheia / fecha janelas da UI |

## O que cada seção da UI estressa

Cada controle tem tooltip com o recurso da GPU que ele carrega (ALU, texturas/TMU, banda de VRAM,
geometria, fill-rate/ROP, compute). O cabeçalho de cada seção mostra os ms de GPU daquela área.

| Seção | O que mexe | Estressa |
|---|---|---|
| Geral | hora do dia, vento, câmera, FOV, wireframe | — (visual) |
| Renderização | escala interna (até 2× = 4× pixels), repetição da cena (redesenha todo o opaco N vezes), present mode, limite de FPS | fill-rate, geometria, tudo |
| Geometria | grade do terreno (até 4096², ~33 M tri), LOD, distância; rochas (até 200 mil, subdivisão), grama (até 4 M lâminas geradas por compute a cada frame) | geometria, compute |
| Texturas | resolução das texturas procedurais (até 8K, GB de VRAM), anisotropia, camadas por pixel, POM, triplanar, ruído de detalhe | TMU, banda de VRAM, ALU |
| Iluminação & Sombras | resolução do shadow map (até 8192), cascatas, PCF, distância | geometria, TMU |
| Reflexos & Espelho | reflexo planar da água e do espelho (re-renderizam a cena), cubemap dinâmico (6 faces), esferas extras, rebatidas, amostras de env | geometria, TMU, ALU |
| Água | FFT (até 1024², 3 cascatas), malha, refração, cáusticas, espuma, ondulações | compute, TMU, ALU |
| Cachoeira | partículas (até 4 M simuladas em compute), tamanho (overdraw), subpassos, camadas da lâmina, névoa | compute, fill-rate, ALU |
| Atmosfera | passos do céu, nuvens volumétricas, névoa volumétrica/god rays, ruído 3D | ALU, TMU |
| Pós-processamento | SSAO, bloom, DOF, motion blur, auto-exposição, FXAA/CAS | TMU, ALU |
| Compute puro | burner FMA (carga %) e VRAM ballast (aloca e varre até ~12 GB) | ALU, banda de VRAM |
| Segurança | limite de temperatura (junção), proteção automática | — |

O painel direito mostra FPS/frametime (1% low), GPU por área, temperaturas, potência, clocks,
ventoinha, uso e VRAM. O preset **Insano** (4K interno, tudo no máximo) roda a poucos FPS e deixa o
desktop engasgando enquanto estiver ativo: é para fritar, não para usar a UI.

## CLI

```
cachoeira [--preset P] [--set k=v ...] [--width W --height H] [--adapter SUBSTR] [--backend vulkan|gl|auto]
cachoeira --headless [--width 1920 --height 1080] [--preset alto] [--set k=v ...]
          [--frames 120] [--warmup 30] [--shot NOME|all|a,b,cine@T] [--screenshot ARQUIVO.png | DIR]
          [--ui] [--bench SEGUNDOS] [--json RELATORIO.json] [--time T] [--list-settings]
```

- `--set chave.pontuada=valor` troca qualquer campo (`--list-settings` imprime o JSON com todas as chaves).
- `--shot all --screenshot DIR/` grava `DIR/<shot>.png`; `--shot cine@40,cine@90` fotografa o voo
  cinemático nesses instantes (s).
- `--bench 60` roda o benchmark no caminho cinemático e inclui no relatório (stdout e `--json`).
- Headless sai com código 2 se houve erro de validação do wgpu ou de compilação de shader.
- Resultados de benchmark: `~/.local/share/cachoeira/results.json` (respeita `XDG_DATA_HOME`;
  use um diretório temporário em testes para não sujar o histórico).
- Testes de UI: `CACHOEIRA_UI_DEMO=result|history|config|bench|stress|sections` com `--headless --ui`
  abre a janela/overlay correspondente no 1º frame.

Na janela, o áudio ambiente acompanha a câmera. A queda e a água ganham volume
quando você se aproxima, e o farfalhar da grama e das folhas acompanha o vento
da vegetação. F8 silencia ou reativa a mistura. O launcher fornece FFmpeg e
PipeWire, e o modo headless é silencioso.

Os efeitos vieram do ElevenLabs Explorar: [queda](https://elevenlabs.io/app/sound-effects?audioId=uRdo8fNUrVbJlVFr35GI),
[água](https://elevenlabs.io/app/sound-effects?audioId=5JCsJo0qe6zEgU3yaFwM),
[vento](https://elevenlabs.io/app/sound-effects?audioId=qKzmUlBJnBnE2MMweL5t),
[grama](https://elevenlabs.io/app/sound-effects?audioId=MmFnPQLbPVbosOxS2Buq),
[folhas](https://elevenlabs.io/app/sound-effects?audioId=B0P4BtC3n3Gqck9gbcPV) e
[pássaros](https://elevenlabs.io/app/sound-effects?audioId=Es9krJCqSXeEbX3XT1sh).
