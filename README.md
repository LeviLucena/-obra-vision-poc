# Obra Vision POC

![Python](https://img.shields.io/badge/Python_3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA_12.6-76B900?style=for-the-badge&logo=nvidia&logoColor=white)
![Ultralytics YOLO11](https://img.shields.io/badge/Ultralytics_YOLO11-111F68?style=for-the-badge)
![ByteTrack](https://img.shields.io/badge/ByteTrack-1E3A8A?style=for-the-badge)
![SAM 2.1](https://img.shields.io/badge/SAM_2.1-0467DF?style=for-the-badge&logo=meta&logoColor=white)
![CLIP](https://img.shields.io/badge/CLIP-412991?style=for-the-badge)
![Transformers](https://img.shields.io/badge/Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Uvicorn](https://img.shields.io/badge/Uvicorn-499848?style=for-the-badge)
![SQLite](https://img.shields.io/badge/SQLite-003B57?style=for-the-badge&logo=sqlite&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Pillow](https://img.shields.io/badge/Pillow-3C78A8?style=for-the-badge)
![FFmpeg](https://img.shields.io/badge/FFmpeg-007808?style=for-the-badge&logo=ffmpeg&logoColor=white)
![HTML5](https://img.shields.io/badge/HTML5-E34F26?style=for-the-badge&logo=html5&logoColor=white)
![CSS](https://img.shields.io/badge/CSS-1572B6?style=for-the-badge)
![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black)

Prova de conceito de visão computacional para obras civis, com **Ultralytics YOLO** sobre vídeo real de câmera fixa. O sistema extrai dados do vídeo, grava num banco SQLite e os expõe numa API e num painel web interativo.

**Acessível em:** https://obra-vision.the-joker-lucena.workers.dev/

<img width="1886" height="916" alt="image" src="https://github.com/user-attachments/assets/05bf9d7e-8980-4afb-bd04-54be20cdd1e1" />

## O que ele extrai

Amostrando 1 frame a cada 2 s do vídeo:

- **Pessoas** com ID de rastreio (ByteTrack), estado de capacete e colete (`ok`, `faltando`, `?`) e se estão dentro da vala.
- **Máquinas** com ID e tipo (retroescavadeira, caminhão basculante, caminhão baú, utilitário, carro), e se estão em movimento.
- **Vala (escavação) e corte de asfalto**, segmentados, com área em % do quadro e polígono.
- **Status** TRABALHANDO/PARADO, tempo ativo e parado, e **fase** da obra (corte, escavação, vala aberta, sem marcação).

Tudo fica nas tabelas `videos`, `frames`, `objects` e `zones` de `data/obra.db`.

## Estrutura

```
obra/
  pipeline2.py        pipeline atual: detecção, rastreio, EPI, segmentação, fases -> banco + vídeo anotado
  pipeline.py         primeira versão (superada, mantida como referência)
  db.py               esquema SQLite e funções de gravação
  api.py              API FastAPI + serve o painel em /dashboard
  bytetrack_obra.yaml configuração do rastreador
dashboard/            painel (HTML, CSS e JS puros, sem dependências)
train_ppe.py          treino do modelo de EPI (dataset construction-ppe do Ultralytics)
train_seg.py          treino do segmentador de vala/corte
arquitetura-tempo-real.txt   como levar isto para câmera ao vivo + servidor com GPU
```

## Como rodar

Requisitos: Python 3.12, ffmpeg no PATH e, de preferência, GPU NVIDIA com CUDA.

```powershell
uv venv --python 3.12
.venv\Scripts\activate
uv pip install torch --index-url https://download.pytorch.org/whl/cu126
uv pip install ultralytics fastapi uvicorn opencv-python transformers pillow
```

**1. Processar um vídeo** (grava no banco e gera `data/out/<nome>_v2_annotated.mp4`):

```powershell
python -m obra.pipeline2 data\videos\meu_video.mp4 --ppe models\ppe_best.pt --seg models\vala_best.pt --step 2 --db data\obra.db --out data\out
```

**2. Subir a API e o painel:**

```powershell
$env:OBRA_DB = "data/obra.db"
python -m uvicorn obra.api:app --port 8000
```

Painel em `http://127.0.0.1:8000/dashboard/` e documentação da API em `/docs`.

## O que o repositório NÃO inclui

Por tamanho e direitos, ficam de fora: vídeos (`data/`), banco de dados, pesos treinados (`models/*.pt`) e arquivos de treino (`runs/`). Para reproduzir é preciso fornecer o seu vídeo e treinar os modelos com `train_ppe.py` e `train_seg.py`. O modelo de vala/corte exige imagens rotuladas da sua câmera.

## API

| Endpoint | Conteúdo |
|---|---|
| `GET /videos` | fontes processadas, com contagens |
| `GET /health` | estado de cada fonte (processando, concluído, atrasado) |
| `GET /videos/{id}/frames` | uma linha por frame analisado |
| `GET /videos/{id}/objects` | pessoas e máquinas por frame |
| `GET /videos/{id}/zones` | polígonos de vala e corte |
| `GET /videos/{id}/timeline` | série temporal para gráficos |
| `GET /videos/{id}/tracks` | resumo por pessoa/máquina rastreada |
| `GET /videos/{id}/summary` | indicadores agregados |
| `GET /videos/{id}/frame?ts=` | imagem de um instante (original ou anotada) |
| `GET /videos/{id}/export.csv?table=` | exportação em CSV |

## Limitações

- O segmentador de vala/corte foi treinado com cerca de 15 frames de **uma única câmera**. Não generaliza para outras obras sem novos rótulos.
- As fases são regras sobre a área segmentada, não um classificador treinado. Escora, preenchimento e asfalto não são detectados.
- Profundidade do buraco (com escada como régua) **não está implementada**.
- O recall de "sem capacete" é baixo, e o EPI só conta pessoas em que o modelo viu o item ou a falta dele.
- Com amostragem de 2 s, os IDs de rastreio trocam com frequência: o número de pessoas rastreadas superestima as pessoas únicas.
- "Pessoa na vala" é estimado por sobreposição com a máscara, que é mais larga que a vala real.

## Dados e uso

Os testes usaram vídeo público de câmera de obra (All County News, YouTube), sem licença aberta. É uso interno de pesquisa: não redistribua o vídeo.

## Screenshots

| Print 1 | Print 2 | Print 3 |
|---|---|---|
| ![image](https://github.com/user-attachments/assets/d72da2c4-5b38-4dbb-b16b-8faaae170fed) | ![image](https://github.com/user-attachments/assets/868e77b0-2e95-480e-9f0e-e4e7d19e907e) | ![image](https://github.com/user-attachments/assets/29fa0267-235c-473f-9da0-7e996bbdb89b) |
