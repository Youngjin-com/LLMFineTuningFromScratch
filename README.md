# 도메인 특화 맞춤형 LLM 가이드 — 실습 코드

『도메인 특화 맞춤형 LLM 가이드』(이진규 지음)의 실습 노트북 모음입니다.
책의 절 번호와 노트북이 아래 표처럼 대응합니다. 각 노트북에는 저자가 실행한 결과(출력·그래프)가 함께 저장되어 있어, 실행하기 전에 기대 결과를 미리 볼 수 있습니다.

## 노트북 목록

| 책 | 노트북 | 내용 | GPU |
|---|---|---|---|
| 3장 | `01_파운데이션_언어모델_구현.ipynb` | GPT 구조의 작은 언어 모델을 처음부터 구현 | 권장 |
| 7.1 | `02_DeBERTa_감정분류_파인튜닝.ipynb` | DeBERTa-v3-small 풀 파인튜닝(IMDB 감정 분류) | CPU 가능(느림) |
| 7.2 | `03_GPT2_FullFT_vs_LoRA.ipynb` | GPT-2 풀 파인튜닝 vs LoRA | 권장 |
| 7.3 | `04_OPT350M_FullFT_vs_LoRA.ipynb` | OPT-350M 풀 파인튜닝 vs LoRA | 권장 |
| 7.4 | `05_1_Qwen3_Unsloth_QLoRA.ipynb` | Qwen3-8B QLoRA(Unsloth, 단일 GPU) | 필요 |
| 7.5 | `05_2_Qwen3_다중GPU_분산학습_QLoRA.ipynb` | Qwen3-8B QLoRA 다중 GPU 분산 학습 | 다중 GPU |
| 8.4.3 | `06_SFT_텍스트_파인튜닝.ipynb` | Gemma 3 SFT(한국 전통 요리 도메인) | 필요 |
| 9장 | `07_0_공개_선호데이터셋_샘플보기.ipynb` | HH-RLHF·UltraFeedback 선호 데이터 살펴보기 | CPU |
| 10.1 | `07_DPO_선호도_파인튜닝.ipynb` | Qwen2.5-1.5B-Instruct DPO(고객 상담 선호 데이터) | 필요 |
| 10.2 | `08_DPO_오픈소스_파인튜닝.ipynb` | Qwen2.5-1.5B-Instruct 8bit DPO(제약 도메인) | 필요 |
| 11.7 | `09_임베딩모델_파인튜닝.ipynb` | ModernBERT 임베딩 + Matryoshka 파인튜닝(법률 RAG) | 필요 |
| 12.6 | `16_2_파인튜닝_튜토리얼.ipynb` | SmolVLM2-500M 음식 이미지 → JSON 파인튜닝 | 필요 |
| 12.7 | `10_Vision_이미지_파인튜닝.ipynb` | SmolVLM2-2.2B QLoRA 비전 파인튜닝 | 필요 |
| 13.8.1 | `11_Whisper_음성인식_파인튜닝.ipynb` | Whisper Small 한국어 음성인식(LoRA) | 필요 |
| 13.8.2 | `12_Parakeet_음성인식.ipynb` | NVIDIA Parakeet CTC 한국어 파인튜닝(NeMo) | 필요 |
| 14.6 | `13_GRPO기반_강화학습_파인튜닝.ipynb` | GRPO로 수학 풀이 강화학습 | 필요 |
| 14.7 | `14_PPO기반강화학습_파인튜닝.ipynb` | PPO로 블랙잭 LLM 에이전트 학습 | 필요 |
| 15.4 | `15_LLM_데이터_증강.ipynb` | Qwen3로 학습 데이터 생성·필터링 | 필요 |

> 파일 이름의 번호는 실습을 만든 순서이고, 책의 장 번호와는 다릅니다. 위 표의 「책」 열을 기준으로 찾아 주세요.

## 실행 환경

- 노트북에 저장된 출력은 저자가 NVIDIA GPU(RTX 4000 Ada·RTX 4090·RTX 3090 등, 주로 RunPod)에서 실행한 결과입니다. 노트북마다 GPU 확인 셀의 출력에서 실행 환경을 볼 수 있습니다.
- 라이브러리 버전은 각 노트북 첫 셀의 `pip install`에 고정되어 있습니다(예: `transformers==4.51.3`, `trl==0.15.2`, `bitsandbytes==0.44.1`). 버전을 바꾸면 결과나 동작이 달라질 수 있습니다.
- 학습은 GPU의 비결정성 때문에 실행할 때마다 손실값·생성 문장이 조금씩 다를 수 있습니다.
- 일부 모델(예: Gemma 3)은 Hugging Face에서 사용 조건에 동의하고 토큰을 등록해야 내려받을 수 있습니다. 토큰은 Colab 보안 비밀이나 환경 변수 `HF_TOKEN`으로 넣고, 노트북에 직접 적지 마세요.

## 그래프 한글 표시

`14_PPO기반강화학습_파인튜닝.ipynb`의 2단계 셀은 운영체제에 맞는 한글 글꼴(Windows: 맑은 고딕, macOS: AppleGothic, Linux: 나눔고딕)을 matplotlib에 지정합니다(책 2단계 코드와 같음). Linux(Colab·RunPod)에서는 1단계 셀이 나눔글꼴을 설치하고 matplotlib에 등록합니다. 글꼴을 지정하지 않고 그래프를 그리면 한글이 네모(□)로 깨집니다.

## 데이터

- `data/images/`: 12.7 실습(`10_Vision_이미지_파인튜닝.ipynb`)에서 쓰는 음식 이미지 4장입니다. 노트북은 이 폴더에 이미지가 있으면 그대로 쓰고, 없으면 색상만 있는 예시 이미지를 만들어 진행합니다.
- 나머지 데이터셋은 노트북에서 Hugging Face Hub로 내려받거나 코드 안에서 직접 만듭니다.
