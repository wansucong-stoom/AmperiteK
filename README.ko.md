[English](README.md) · **한국어**

<div align="center">

# AmperiteK

**NVIDIA Ampere GPU(`sm_86`)에서 Qwen4-35B-A3B를 로컬로 실행하기 위한 [Amperite](https://github.com/Artiik373/amperite) 호환 포크입니다.**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue?style=flat-square)](LICENSE)
[![Engine v0.2.1](https://img.shields.io/badge/engine-v0.2.1-2563eb?style=flat-square)](CHANGELOG.md)
![CUDA 13](https://img.shields.io/badge/CUDA-13-76b900?style=flat-square&logo=nvidia&logoColor=white)
![Ampere sm_86](https://img.shields.io/badge/Arch-Ampere%20sm__86-76b900?style=flat-square)
![Platforms](https://img.shields.io/badge/OS-Linux%20%7C%20Windows%20x64-475569?style=flat-square)

[설치와 실행](#설치와-실행) · [Qwen4 실험 기능](#qwen4-실험-기능) · [모델 준비](#모델-준비) · [원본과 K 비교](#원본-amperite와-amperitek-비교) · [개발 시험 결과](#개발-시험-결과) · [버전 기록](CHANGELOG.md) · [기술 문서](#기술-문서)

</div>

> [!IMPORTANT]
> **AmperiteK는 추론 엔진만 제공합니다.** LLM 가중치, 병합 모델, LoRA 어댑터는 배포하지 않습니다.
> 기존 `.basalt` 파일을 그대로 사용하거나, [원본 Amperite의 모델 안내](https://github.com/Artiik373/amperite#models)에서 다운로드 및 변환 방법을 확인하세요. 모델과 어댑터에는 각각 별도의 라이선스가 적용됩니다.

AmperiteK는 입력을 읽은 뒤 **새 토큰을 생성하는 단계**(decode)에서 CPU와 GPU의 처리 시간을 줄이는 데 집중했습니다. 기본 모델, 병합 모델, 호환되는 LoRA 출력 헤드를 이름으로 선택할 수 있습니다. 기존 `amperite` 빌드 프리셋과 `basalt` 실행 파일명, 버전 2 설정 형식, 웹 콘솔, OpenAI·Anthropic 호환 API를 사용합니다.

> [!NOTE]
> 개발 시험은 **NVIDIA GeForce RTX 3080 Ti Laptop GPU**(16 GiB, `sm_86`)를 탑재한 Windows 노트북 한 대에서 진행했습니다. 다른 환경에서 정상 작동이나 동일한 출력, 메모리 사용량, 속도 향상을 보장하지 않습니다. [시험 조건과 한계](#개발-시험-결과)를 함께 확인해 주세요.

**이미 AmperiteK를 사용 중이라면** [Qwen4 실험 기능](#qwen4-실험-기능)에서 긴 입력 뒤의 전문가 가중치 복구와 코드 편집용 MTP 복사를 각각 켤 수 있습니다. 두 기능 모두 기본값은 꺼짐입니다. [최근 커밋](https://github.com/wansucong-stoom/AmperiteK/commits/main/)

## 원본 Amperite와 AmperiteK 비교

**같은 4,507토큰을 생성하는 데 원본은 42.08초, 이 시험에서 가장 빨랐던 K는 31.07초가 걸렸습니다.** 2026-12-17에 RTX 3080 Ti Laptop GPU에서 Qwen4-35B-A3B로 OpenCode의 한국어 안내문 작성, Python 생성, C++ 파일 검토를 비교했습니다.

| 엔진 | 생성 속도(토큰/초) | 원본 대비 | 회당 생성 시간 | 평균 GPU 전력 한도 |
| --- | ---: | ---: | ---: | ---: |
| 원본 Amperite (`b598e89e6` 기반) | 107.10 | — | 42.08초 | 158.23 W |
| AmperiteK (커밋 `32abbd7e4`) | 138.94 | +29.73% | 32.44초 | 158.43 W |
| AmperiteK (실행 파일 SHA-256 `fd46d60d…`) | **145.04** | **+35.42%** | **31.07초** | 160.11 W |

엔진별로 두 번씩 실행했고 출력과 도구 인자가 모두 일치했습니다. 클럭·열 제한·메모리 사용량은 달랐습니다. [최신 엔진 버전](CHANGELOG.md)은 아직 이 작업으로 원본과 직접 비교하지 않았습니다.

[작업별 상세 비교](#opencode-cli-장문-생성과-실제-파일-읽기) · [RAM·VRAM 측정값](docs/precision/amperitek-opencode.md#original-vs-amperitek) · [다른 작업의 시험 결과](#개발-시험-결과)

## 모델 준비

**이미 Amperite를 사용한다면** 기존 모델과 `basalt_config.json`을 원래 위치에 두세요. 모델의 상대 경로는 설정 파일이 있는 폴더를 기준으로 해석합니다. AmperiteK에서 사용하기 위해 수십 GB의 모델을 다시 복사하거나 변환할 필요가 없습니다.

**처음 설치한다면** 아래에서 모델 이름에 맞는 **원본 Amperite 문서**를 여세요. 문서에서 안내하는 배포처에서 파일을 받거나, 직접 변환이 필요한 경우 안내에 따라 `.basalt` 파일을 만든 뒤 엔진에 경로를 지정합니다.

| 모델 | 빌드 대상 | 원본 Amperite 안내 |
| :--- | :--- | :--- |
| Qwen4-35B-A3B | `qwen4exp` | [모델 준비 및 변환](https://github.com/Artiik373/amperite/blob/main/docs/models/qwen4-35b-a3b.md#pack) |
| Qwen3.8-Flash-Next | `qwen4exp` | [모델 준비](https://github.com/Artiik373/amperite/blob/main/docs/models/qwen38-flash-next.md#pack) |
| Hy4-flash | `hy4flash`, `hy4` | [모델 준비](https://github.com/Artiik373/amperite/blob/main/docs/models/hy4-flash.md#pack) |
| Inkling 2 Mini | `inkling2` | [모델 준비](https://github.com/Artiik373/amperite/blob/main/docs/models/inkling2.md#pack) |
| ERNIE-5.5-Flash | `ernie55` | [모델 준비](https://github.com/Artiik373/amperite/blob/main/docs/models/ernie55.md#pack) |
| GLM-5.3-Flash | `glm5next` | [모델 준비 및 변환](https://github.com/Artiik373/amperite/blob/main/docs/models/glm-5-3-flash.md#pack) |
| GigaChat4-37B-A4B | `gigachat4` | [개발 진행 상황](https://github.com/Artiik373/amperite/blob/main/docs/models/gigachat4.md) |

위 표는 원본의 모델별 안내입니다. 이번 포크의 성능·출력 검증은 **Qwen4-35B-A3B** 위주로 진행했습니다. 다른 모델의 지원 범위는 [모델별 기능표](docs/models/index.md)를 참고하세요.

## 설치와 실행

| 항목 | 필수 환경 | 실제 개발·시험 환경 |
| --- | --- | --- |
| GPU | NVIDIA 연산 능력(Compute Capability) **8.6** (`sm_86`) | **GeForce RTX 3080 Ti Laptop GPU, 16 GiB** |
| CPU | AVX2 지원 | Intel Core i9-12950HX(AVX-VNNI 지원), 시스템 RAM 32 GiB |
| 빌드 환경 | Linux에서 GCC 13 이상 또는 Windows x64에서 VS 2022 | Windows 11 x64, MSVC 14.44 |
| 도구 | CUDA 13, CMake 3.25 이상, Ninja, Python 3.12 이상 | CUDA 13.5, 드라이버 617.42, CMake 4.4.4, Ninja, Python 3.12.10 |

[엔진이 확인하는 GPU 조건](include/basalt/cuda_target.hpp)은 연산 능력 **8.6**입니다. RTX 3060과 3090도 이 조건에 해당하지만 이번 시험에 사용한 장비는 아닙니다. 필요한 메모리는 모델, 문맥 길이, 전문가 배치에 따라 달라집니다. 아래 명령으로 내 GPU의 이름과 연산 능력, VRAM 용량을 확인할 수 있습니다.

```sh
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv
```

Linux 터미널 또는 Windows의 [VS 2022 x64 개발자 터미널](docs/platforms.md#building-on-windows)에서 실행하세요.

```sh
git clone https://github.com/wansucong-stoom/AmperiteK.git
cd AmperiteK
cmake --preset amperite
cmake --build --preset amperite
```

Qwen4와 Flash-Next만 빌드하려면 세 번째 줄을 `cmake --preset amperite -DBASALT_MODELS=qwen4exp`로 바꾸세요. 새 Python 환경이라면 해당 환경을 활성화하고 `python -m pip install -r requirements.txt`를 실행합니다. 기존 Amperite의 Python 환경을 재사용할 때는 이 과정이 필요 없습니다.

### 기존 Amperite 설정으로 실행

같은 GPU에 모델을 중복으로 올리지 않도록 원본 서버를 먼저 종료하세요. 아래 예시의 Python과 설정 파일 경로를 실제 설치 위치로 바꾸고 **AmperiteK 저장소 루트**에서 실행합니다.

**Windows (PowerShell)**

```powershell
.\bin\basalt.exe serve --python "C:\Amperite\.venv\Scripts\python.exe" --config "C:\Amperite\basalt_config.json"
```

**Linux**

```sh
./bin/basalt serve --python "$HOME/amperite/.venv/bin/python" --config "$HOME/amperite/basalt_config.json"
```

### 모델 하나로 새로 시작하기

[원본 Amperite 안내](https://github.com/Artiik373/amperite#models)에 따라 모델을 준비한 뒤 저장소 루트에 `basalt_config.json`을 만듭니다. `models/your-model.basalt`를 실제 파일 경로로 바꾸세요. Windows 절대 경로도 `C:/Models/your-model.basalt`처럼 `/`로 쓰면 됩니다.

```json
{
  "version": 2,
  "models": [{ "model": "models/your-model.basalt", "gpu": "0" }],
  "engine": { "expert-cache": "auto" },
  "server": { "port": 8080 }
}
```

Windows에서는 `.\bin\basalt.exe serve --config basalt_config.json`, Linux에서는 `./bin/basalt serve --config basalt_config.json`을 실행합니다. [웹 콘솔](http://127.0.0.1:8080/)을 열거나 OpenAI 호환 클라이언트에 `http://127.0.0.1:8080/v1`을 입력하세요. 기존 설정에 다른 포트가 지정돼 있다면 해당 포트를 사용하세요.

### Qwen4 실험 기능

**두 기능 모두 기본값은 꺼짐입니다.** 기존 설정은 그대로 사용할 수 있습니다. 자주 하는 작업에 맞춰 하나씩 켜서 비교해 보세요.

| 주로 하는 작업 | `engine.exp` 값 | 작동 조건과 효과 |
| --- | --- | --- |
| 긴 입력 처리, 여러 대화의 연속 요청 | `idle_flow=1` | GPU 1개·서버 슬롯 1개에서 입력 처리가 끝나면 기존 고정 RAM 버퍼와 읽기 스레드로 전문가 가중치를 GPU에 복구합니다. RAM 여유가 적거나 직접 복사가 충분히 빠르면 기존 방식으로 복사합니다. |
| 원문을 길게 유지하는 코드 편집 | `mtp_copy=1` | 슬롯 1개·MTP 8·그리디 생성에서 첫 예측이 원문과 일치하면 뒤이은 초안 계산을 줄입니다. 본 모델은 제안된 토큰을 계속 검증합니다. |

둘 다 쓰려면 `basalt_config.json`의 기존 `engine` 항목에서 아래 값만 추가하거나 변경하세요. 다른 설정은 유지하고 **`exp` 하나에 쉼표로 구분해** 적습니다.

```json
{ "max-running": 1, "drafter": "mtp", "spec": 8, "exp": "mtp_copy=1,idle_flow=1" }
```

서버를 다시 시작하고 시작 로그의 `exp=`에서 옵션이 전달됐는지 확인하세요. 실제 작동 여부는 요청마다 달라집니다. MTP 복사만 유지하려면 `"exp": "mtp_copy=1"`로 바꾸세요. 두 기능을 모두 끄려면 해당 이름을 지우고 서버를 다시 시작하세요.

**주의:** `idle_flow`는 첫 토큰까지의 대기를 줄이는 기능이며, RAM·VRAM 사용량이 늘 수 있습니다. `mtp_copy`로 원문을 끝까지 옮기기 전에 편집 응답이 끝나면 같은 시드에서도 이후 샘플링한 답변이 달라질 수 있습니다. [전문가 복구 시험](docs/precision/amperitek-refill.md) · [MTP 코드 편집 시험](#mtp-코드-편집-시험)

**얼마나 빨라졌나요?** RTX 3080 Ti Laptop GPU에서 [같은 빌드로 네 대화를 재생](docs/precision/amperitek-refill.md#integrated-build)하며 `idle_flow`만 켰습니다. 전체 시간은 **32.89초 → 31.08초**(−5.52%, 155.10 / 155.44 W), 순수 생성은 224.69 → 225.78토큰/초(+0.48%, 156.26 / 156.76 W)였습니다. 전용 작업 집합은 평균 10.16 MiB, 장치 VRAM은 평균 1.75 MiB 늘었고 클럭과 열 제한도 달랐습니다.

### 선택 기능: LoRA 출력 헤드 교체

출력 헤드(`lm_head`)는 모델의 마지막 계산 결과를 어휘별 점수로 바꾸는 행렬입니다. [변환기](docs/configuration/lora-head.md)는 원본 체크포인트와 `.basalt`의 출력 가중치가 일치하는지 확인한 뒤, PEFT 어댑터의 변경분을 FP32로 더하고 완성된 행렬을 Q8_0 형식의 `.aklora` 파일로 저장합니다. 원본 모델은 수정하지 않습니다.

모델 항목에 `lora-head`로 파일 하나를 지정하거나 `alias`와 `lora-directory`로 여러 헤드를 등록하세요. 예를 들어 별칭이 `Base`이고 폴더에 `multilingual.aklora`가 있으면 웹 콘솔과 API에서 `Base`와 `Base+multilingual`을 선택할 수 있습니다.

전환할 때는 모델을 로드하고 초안 생성용 가중치를 다시 준비합니다. 토큰마다 LoRA 행렬을 별도로 계산하지 않습니다. **`lm_head`에만 적용된 호환 어댑터**가 필요하며, 다른 층을 수정하는 일반 LoRA, DoRA, `head_i8` 모델은 지원하지 않습니다. 이미 병합된 모델은 그대로 실행하면 됩니다.

## 최적화 원리

Qwen4-35B-A3B의 MoE 층은 토큰마다 전문가 8개를 고릅니다. Amperite는 자주 쓰는 전문가를 GPU 메모리에 두고 나머지 일부를 CPU에서 계산할 수 있습니다. 다중 토큰 예측(MTP)에서는 초안 모델이 제안한 토큰들을 본 모델이 한 번에 검증합니다. 이 한 묶음을 **검증 창**이라고 합니다. AmperiteK의 목표는 같은 제안을 같은 순서로 검증하면서 창 하나를 처리하는 시간을 줄이는 것입니다.

| 병목 | 바꾼 방식과 이유 |
| --- | --- |
| CPU 전문가 계산 | [AVX-VNNI 경로](src/kernels/cpu/nvfp4_avx2_rows.inc)에서 짧은 NVFP4 내적 두 개를 함께 계산합니다. 정수 계산의 보정값을 반영하고 마지막에 순서를 재배열해 FP32 덧셈 순서를 원본과 맞췄습니다. |
| 전문가 선택과 전송 | 짧은 창에서는 [라우터](src/models/qwen4exp/kernels/dec_moe_kernels.cuh)가 GPU 스레드 32개 묶음 안에서 작업을 분류합니다. CPU 계산이 필요한 토큰만 FP32로 전달합니다. 별도 작업자가 GPU에서 RAM으로 복사를 요청하되, 완료를 확인한 뒤 슬롯을 재사용합니다. |
| GPU 자원 부족 | 폭 2,048의 [하이퍼커넥션 읽기](src/models/qwen4exp/kernels/hc_fused.cu)를 단계별로 나눴습니다. 기존 임시 공간으로 부분합을 넘겨 동시에 유지할 레지스터 값을 줄였습니다. 반대로 FP16 어텐션은 조건이 맞으면 정규화·위치 회전·캐시 쓰기를 합쳐 커널 호출을 줄였습니다. |
| 중복 작업 | [GDN 순환 계산](src/kernels/cuda/gdn_window.cu)은 여러 열이 합성곱 결과를 공유하고, 서로 독립인 내적을 겹쳐 실행합니다. 단일 MTP 요청에서는 검증용 CUDA 그래프를 중복 생성하지 않습니다. 그리디 선택은 어휘를 나눠 병렬 검색하고, 동점이면 가장 작은 토큰 ID를 선택합니다. |

**왜 계산 순서를 고정했나요?** 정규화 과정에서 제곱 두 개를 더하는 순서만 바꾼 시험판은 무작위 해시 검사 48개를 모두 통과했지만 실제 검증 행의 로짓 대부분이 달라졌습니다. 통합판은 반올림 순서를 명시하고 이 차이를 드러내는 입력을 회귀 검사에 추가했습니다. [커널별 측정과 정밀도 검사](docs/precision/amperitek-decode.md)에서 자세한 근거를 확인할 수 있습니다.

## 개발 시험 결과

**2026-12-17, [RTX 3080 Ti Laptop GPU(16 GiB)](#설치와-실행):** 아래 네 시험은 원본 Amperite와 AmperiteK `32abbd7e4`를 비교했습니다. 두 엔진 모두 같은 Qwen4-35B-A3B multilingual v3.2 병합본, NVFP4 전문가, Q8_0 PLE, FP16 KV, MTP 8을 사용했습니다. GPU 전문가 슬롯 5,300개와 고정 RAM 11,263 MiB는 비교를 위한 값입니다. 일반 사용 시에는 자동 배치를 권장합니다.

**네 시험 중 환경·메모리 통제 기준을 모두 충족한 시험은 없었습니다.** 아래는 이 장비에서 관측한 개발 시험 결과입니다. 속도는 총 생성 토큰 수를 엔진의 토큰 생성 시간으로 나눈 값이며, 모델 로딩·워밍업·입력 처리는 제외했습니다. 전력은 실제 소비 전력이 아니라 GPU에 적용된 평균 전력 한도입니다.

| 시험 | Amperite → AmperiteK (토큰/초) | 변화 | 전력 한도(W) |
| --- | ---: | ---: | ---: |
| Python, TypeScript, C++, 영어 기술 설명, SQL | 138.023 → 172.279 | +24.82% | 157.99 → 154.97 |
| 한국어 두 문항을 포함한 짧은 독립 문항 6개 | 117.271 → 145.040 | +23.68% | 158.35 → 157.57 |
| 원본 벤치마크의 대화·구조화 출력·산문 | 195.434 → 245.418 | +25.58% | 162.71 → 163.01 |
| 한국어 소설과 Python 장문, 각각 8,192토큰 | 133.734 → 168.347 | +25.88% | 164.06 → 163.88 |

### 무엇을 확인했나요?

- **출력 일치:** 엔진별로 총 74,462토큰·25,302창을 측정했습니다. 이 중 코딩·독립 문항·장문에서 직접 기록한 55,296개 토큰 ID가 모두 같았습니다. 원본 벤치마크에서는 창 순서와 카운터를 비교하고, 별도 재생으로 9,583개 ID 일치를 확인했습니다.
- **수치 검증:** 통합판은 개별 검사 23개를 통과했습니다. 한국어 입력에서 **중간 기준판과 통합판**의 FP32 로짓 23,093,760개가 비트 단위로 같았습니다(154.03 → 160.03 W). 원본 Amperite와 직접 비교한 로짓 결과는 아닙니다. 같은 모델의 BF16 기준 PPL·KLD 검증은 완료하지 못했습니다.
- **모델 호환성:** 기본 모델, multilingual 병합본, 기본 모델과 교체형 multilingual 헤드, Uncensored 병합본에서 로드·목록·상태·짧은 채팅·언로드를 확인했습니다. 통합판에서 같은 내용의 병합본과 교체형 헤드는 각각 3,072개 ID와 1,276창이 일치했습니다(153.35 → 155.46 W).

### 결과를 어디까지 해석할 수 있나요?

- **같은 조건에서 항상 20% 이상 빨라진다는 의미는 아닙니다.** 원본 표준 산문만 보면 +19.49%였습니다(163.55 → 164.06 W). 첫 토큰까지의 대기 시간, 입력 처리 속도, 웹 화면의 응답성도 위 표와 다른 지표입니다.
- **물리 메모리와 전용 커밋은 다릅니다.** 문항 쌍 54개 모두에서 표본으로 측정한 RAM 작업 집합과 장치 전체 VRAM의 평균·최고치는 낮아졌지만, 프로세스 전용 커밋은 일부 증가했습니다. 측정 사이의 순간 최고치는 알 수 없습니다. 절감량이 64 MiB보다 커도 사전에 정한 대칭 허용 범위를 벗어납니다.
- **동적 클럭과 전력 한도:** GPU 코어·메모리 클럭, 전력 한도, 온도 조건을 동시에 만족한 문항 쌍은 54개 중 2개였습니다. 클럭과 전력을 강제로 고정하거나 유리한 쌍만 골라 계산하지 않았습니다.
- **저메모리:** 같은 노트북에서 전문가 배치만 줄인 별도 개발판 시험은 26.142 → 27.522토큰/초(+5.28%, 145.54 → 145.42 W)였습니다. 전용 물리 메모리는 평균 11.09 MiB 늘었고 OS 파일 캐시는 통제하지 못했습니다. **실제 VRAM 8 GiB·RAM 16 GiB 장비에서의 검증은 아닙니다.**
- Linux, 다른 GPU·CPU, 다른 모델 및 다중 GPU 구성은 이번 성능 비교 범위 밖입니다. 드라이버, 가용 메모리, 문맥 길이, 샘플링 설정, 다른 프로그램의 부하에 따라 동작과 결과가 달라질 수 있습니다.

[실행 순서·원시 측정값·재현 명령](docs/precision/amperitek-ab.md) · [시험 입력 문항](tests/data/qwen4exp/amperitek-prompts.json) · [원본 Amperite 벤치마크](https://github.com/Artiik373/amperite#benchmarks)

### OpenCode CLI 장문 생성과 실제 파일 읽기

OpenCode 2.5.1에서 한국어 안내문과 Python 코드를 작성하고, 출력 한도에 도달하면 자동으로 이어 쓴 뒤 `read`로 파일을 읽고 검토했습니다. 장문 입력은 **103,400~106,249토큰**이었습니다. 전문가 배치가 일치한 정식 측정 10회 모두 회당 **생성 토큰 ID 4,507개**, 검증 창 1,496개와 도구 인자가 같았습니다.

[세 빌드의 비교 결과](#원본-amperite와-amperitek-비교)를 요청별로 나눴습니다. 엔진별 수치는 **생성 속도(토큰/초) · 평균 GPU 전력 한도(W)** 순서입니다. 마지막 열은 `fd46d60d…`의 원본 대비 속도 변화입니다.

| 요청 | 원본 Amperite | K `32abbd7e4` | K `fd46d60d…` | 원본 대비 |
| --- | ---: | ---: | ---: | ---: |
| 한국어 안내문 | 93.17 · 155.19 | 115.10 · 153.74 | 117.78 · 157.24 | +26.41% |
| Python 첫 응답 | 114.83 · 157.84 | 150.81 · 158.90 | 156.95 · 160.75 | +36.68% |
| 자동 이어쓰기 | 105.95 · 158.31 | 139.67 · 158.41 | 146.42 · 159.13 | +38.20% |
| `read` 호출 인자 생성 | 97.06 · 162.36 | 130.71 · 163.64 | 137.07 · 163.93 | +41.22% |
| 파일을 읽은 뒤 검토 답변 | 106.98 · 159.52 | 138.14 · 159.73 | 145.51 · 161.17 | +36.02% |

`read` 행은 디스크 읽기가 아니라 호출문 107토큰을 생성한 속도입니다. 입력 처리·도구 실행·CLI 구동까지 포함한 전체 작업 시간은 **79.82초 → 67.20초**(−15.82%, 158.23 → 160.11 W)였습니다. 검토 답변에는 파일 속 식별자가 정확히 포함됐습니다. Python 이어쓰기에서는 테스트 일부가 반복됐으며, 생성한 코드를 실행해 정답률을 평가하지는 않았습니다.

별도 재검증에서는 **K 두 빌드만** 비교했습니다. `32abbd7e4` → `fd46d60d…`의 생성 속도는 139.327 → 145.722토큰/초(+4.59%, 158.86 → 159.95 W), CLI 전체 시간은 71.26초 → 68.69초였습니다.

재검증에서 장문 추론 종료부터 답변 첫 토큰까지의 평균 대기 시간은 **184.78 → 70.63ms**(−61.78%)로 줄었습니다. 생성 중 엔진과 서버의 합산 전용 작업 집합은 평균 204 MiB 줄었고, 장치 전체 VRAM은 평균 71 MiB 늘었습니다. 별도 진단에서 엔진의 GPU 할당량은 1,496창 모두 같았습니다. 클럭 차이와 열 제한 신호도 있어 **두 시험 모두 메모리를 늘리지 않고 20% 이상 빨라졌다고 확정할 수 없습니다.**

별도 시도에서는 RAM 부족으로 전문가 1,792 MiB를 반환했고 Python 응답의 66번째 토큰부터 달라져 속도 비교에서 제외했습니다. 직접 원인은 미확정입니다. 이후 [혼합 크기 v8 모델의 RAM 복구 오류](docs/precision/amperitek-opencode.md#ram-reclamation)를 수정해 교환 자리가 옆 영역을 침범하지 않도록 했습니다. 위 측정에 쓴 NVFP4 모델은 전문가 크기가 모두 같습니다. 서버 검사는 실제 Qwen4 템플릿을 쓴 4개를 포함해 225개를 통과했습니다. [실행 순서·메모리·검증 한계](docs/precision/amperitek-opencode.md)

### CLI를 거치지 않은 장문 서버 재생 시험

[422턴 재생 시험](docs/precision/amperitek-turns.md#replay-method)은 **입력 103,576~104,483토큰**에서 Python 작성, 파일 읽기 요청, 한국어 설명을 순서대로 생성했습니다. 추론이 끝나면 엔진에서 토큰화한 본문에 생성 ID를 그대로 붙입니다. 긴 문맥에서 주의집중 대상을 고를 때는 점수 범위를 먼저 좁힌 뒤 정확한 순위와 동점을 판정합니다. GPU 적재가 끝난 HC8 가중치의 호스트 복사본을 해제하고, 대화 전체를 RAM에 저장할 수 있을 때만 미리 공간을 확보합니다.

초안 생성기가 현재 대화 슬롯의 토큰 이력으로 PLE 행을 미리 읽고, RAM에 있는 CPU 전문가는 파일 읽기 요청을 생략합니다. GPU 전문가 3,264개와 고정 RAM 12,030 MiB로 [6회 교차시험](docs/precision/amperitek-slot.md#422-turns-decode-timing-disabled)한 결과, 원본 Amperite / 공개 AmperiteK(`32abbd7e4`) / 개발판 `910c43f2`가 각각 **92.737 / 118.868 / 119.802토큰/초**를 기록했습니다(평균 전력 한도 159.78 / 159.75 / 159.42 W). 추론에서 답변으로 전환하는 평균 공백은 **296 / 231 / 71ms**였습니다. 생성 ID와 도구 인자는 모두 같았고, 별도 검사에서 공개판과 개발판의 FP32 로짓 529,914,880개가 비트 단위로 일치했습니다(156.63 / 158.30 W).

개발판은 원본 대비 +29.18%, 공개판 대비 +0.79%였습니다. 공개판과 비교한 두 쌍은 −3.00%, +4.56%로 방향이 달랐습니다. 공개판보다 서버·엔진 합산 RSS 최고치가 60 MiB, 장치 전체 VRAM 평균이 32 MiB 늘었습니다. 두 비교 모두 메모리·클럭 통제 기준을 충족하지 못했습니다.

별도의 [571턴 재생 시험](docs/precision/amperitek-slot.md#571-turns-decode-timing-disabled)은 **입력 140,379~141,286토큰**에서 원본 / 공개판 / 개발판 `cd2adaeb`가 각각 **94.283 / 117.114 / 124.491토큰/초**를 기록했습니다(평균 전력 한도 161.37 / 161.02 / 161.30 W). 6회 모두 생성 ID 1,561개, 검증 창 687개와 도구 인자가 일치했습니다. 공개판보다 두 쌍 모두 빨랐지만(+6.18%, +6.42%), 장치 전체 VRAM 평균이 11 MiB 늘고 메모리 클럭이 1.65% 달랐습니다. 두 재생 시험은 개발판과 전문가 배치가 다르며, 어느 쪽도 메모리 사용량이 늘지 않는 동일 조건에서의 속도 향상을 입증하지 못했습니다.

### MTP 코드 편집 시험

2026-12-18, RTX 3080 Ti Laptop GPU에서 [단일 슬롯 최적화](docs/precision/amperitek-copy.md)를 시험했습니다. 입력 104,286토큰에서 C++ 클래스 이름을 바꾸고 부록을 제외하는 작업입니다. 두 시험 모두 **같은 439토큰을 검증 창 70개로** 생성했습니다.

| 개발판 비교 | 기존 → 최적화 (토큰/초) | 변화 | 평균 전력 한도(W) |
| --- | ---: | ---: | ---: |
| 첫 시험 | 184.35 → 199.16 | +8.03% | 157.68 → 159.23 |
| 실행 순서를 뒤집은 재시험 | 190.52 → 200.27 | +5.12% | 150.80 → 150.78 |

도구 인자와 편집 결과, 후속 숫자 답변은 일치했습니다. 재시험에서 편집 중 엔진 전용 VRAM은 양쪽 모두 12,131.26 MiB였습니다. 모델 파일의 메모리 반환 시점이 같은 쌍에서도 엔진·서버 합산 RAM 최고치(RSS)는 1.86 MiB 높았고, GPU 열 제한도 관측됐습니다. 일반 대화의 속도 향상이나 메모리 무증가를 입증한 결과는 아닙니다.

## 기술 문서

세부 기술 문서는 영어로 제공합니다.

- [빌드 옵션](docs/building.md) · [운영체제별 안내](docs/platforms.md) · [실행 방법](docs/running.md)
- [설정 항목](docs/configuration/index.md) · [설정 예시](docs/configuration/examples.md) · [LoRA 헤드](docs/configuration/lora-head.md) · [다중 GPU](docs/configuration/gpus.md)
- [Ampere 검증 현황](docs/precision/ampere.md) · [품질 측정 방법](docs/precision/quality.md) · [Amperite 오버레이](amperite/README.md) · [기여 안내](CONTRIBUTING.md)

## 원본 프로젝트와 라이선스

AmperiteK는 [Amperite](https://github.com/Artiik373/amperite)를 기반으로 하며 [Basalt](https://github.com/jesdga95/basalt), [Adamant](https://github.com/nixcat-dev/adamant), [Strata](https://github.com/Niko1221/Strata)의 작업을 이어받았습니다. 원본의 [MIT 라이선스](LICENSE)와 [제3자 저작권 고지](THIRD_PARTY_LICENSES)를 유지합니다. [전체 출처](README.md#credits--license) · [원본 Amperite 후원](https://github.com/sponsors/artiik373)
