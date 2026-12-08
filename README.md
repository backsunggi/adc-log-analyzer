# adcscope — 대용량 ADC 센서 덤프 & 장비 에러 로그 분석기

> GB 단위 원시 ADC 데이터에서 **글리치(스파이크·포화·고착)를 자동 검출**하고,
> **FFT 기반 ADC 동적 성능(SNR·THD·SINAD·SFDR·ENOB)**을 계산하며,
> 같은 시간대의 **장비 에러 로그와 시간 상관 분석**을 해서 글리치의 원인 후보를 찾아 주는 CLI 도구입니다.
> LLM 코딩 에이전트(Claude)와 함께 설계·구현·디버깅했습니다.

![CI](https://img.shields.io/badge/tests-18%20passed-brightgreen) ![python](https://img.shields.io/badge/python-3.10%2B-blue) ![license](https://img.shields.io/badge/license-MIT-lightgrey)

📊 발표자료: [`docs/presentation.pptx`](docs/presentation.pptx) · [`docs/presentation.pdf`](docs/presentation.pdf)
📄 예시 리포트: [`docs/example_report/report.md`](docs/example_report/report.md) (HTML 버전: `docs/example_report/report.html` 를 내려받아 브라우저로 열기)

---

## 1. 프로젝트 개요

### 기획 의도
ADC 보드나 센서 모듈을 검증할 때는 보통 수십 분~수 시간 동안 데이터를 덤프한 뒤
"가끔 튀는 값이 있다"는 문제를 사람이 오실로스코프 화면이나 엑셀로 찾아냅니다.

* 파일이 GB 단위라 **엑셀·일반 뷰어로는 열리지도 않고**,
* 글리치가 **어디서, 얼마나 자주** 생기는지 정량화하기 어렵고,
* 장비 로그(SPI CRC 에러, DMA underrun 등)와 **시간축을 맞춰 원인을 추적**하는 데 시간이 많이 듭니다.

`adcscope` 는 이 과정을 **명령 한 줄**로 자동화합니다.

```bash
adcscope analyze capture.bin --log device.log --out report
```

### 결과 화면

| 실행 화면 | 생성된 HTML 리포트 |
|---|---|
| ![terminal](docs/images/terminal.png) | ![report](docs/images/report_html.png) |

| 글리치 확대 (자동 선정) | 스펙트럼: 전체 vs 글리치 제외 구간 |
|---|---|
| ![gallery](docs/example_report/figures/glitch_gallery.png) | ![spectrum](docs/example_report/figures/spectrum.png) |

![timeline](docs/example_report/figures/log_timeline.png)

---

## 2. 주요 기능

| 기능 | 내용 |
|---|---|
| **대용량 스트리밍 처리** | 파일 전체를 메모리에 올리지 않고 청크(기본 1M 샘플) 단위로 한 번만 읽음. 1 GB 파일 18초, 최대 메모리 217 MB |
| **글리치 검출 3종** | `spike`(순간 튐), `saturation`(레일 포화), `stuck`(값 고착·0 채움). 청크 경계에 걸친 이벤트도 자동 병합 |
| **정확한 스파이크 위치 추정** | 보간 잔차를 역컨볼루션해서 실제 오염된 샘플 구간과 글리치 크기[LSB]를 추정 |
| **ADC 동적 성능** | Blackman-Harris 윈도우 Welch 평균 스펙트럼 → SNR, THD(고조파 에일리어싱 고려), SINAD, SFDR, ENOB |
| **글리치 영향 정량화** | 글리치 포함/제외 세그먼트 스펙트럼을 따로 누적해 비교 (예: ENOB 9.88 → 3.90 bit) |
| **장비 로그 파서** | 여러 타임스탬프·레벨 형식 지원, `.gz` 지원, 숫자를 `#` 로 치환한 메시지 템플릿 집계, 에러 코드 추출, ERROR 버스트 탐지, 깨진 줄 무시·집계 |
| **글리치 ↔ 로그 상관 분석** | 각 글리치 ±50 ms 안의 WARN/ERROR 로그 매칭, **우연히 겹칠 기대 비율(baseline)**과 비교해 의미 있는 원인 후보만 제시 |
| **리포트 자동 생성** | `report.html`(이미지 내장 단일 파일), `report.md`, `summary.json`, `glitches.csv`, `log_events.csv`, `glitch_log_matches.csv`, 그래프 PNG 5종 |
| **샘플 데이터 생성기** | 정답(ground truth)이 포함된 더미 ADC 덤프 + 로그 생성, 원하는 크기(GB 단위)로 생성 가능 |
| **CI 게이트** | `--fail-on-glitch` 옵션: 글리치가 있으면 종료 코드 1 → 생산 테스트·CI 파이프라인에서 합불 판정에 사용 |

---

## 3. 저장소 구조

```
adc-log-analyzer/
├── README.md                 ← 이 문서
├── requirements.txt          ← 실행 의존성 (numpy, scipy, pandas, matplotlib)
├── requirements-dev.txt      ← 개발 의존성 (pytest, ruff)
├── pyproject.toml            ← 패키지 설정, `adcscope` 명령 등록
├── adcscope/
│   ├── cli.py                ← 명령행 (generate / analyze / logs)
│   ├── io.py                 ← 원시 바이너리 리더, 메타데이터(JSON 사이드카)
│   ├── glitch.py             ← 글리치 검출 알고리즘
│   ├── spectrum.py           ← 스트리밍 스펙트럼, SNR/THD/ENOB 계산
│   ├── logparse.py           ← 로그 파서, 상관 분석
│   ├── analyze.py            ← 단일 패스 분석 드라이버, 정답 대비 평가
│   ├── report.py             ← 그래프 + Markdown/HTML/CSV/JSON 리포트
│   └── synth.py              ← 샘플(더미) 데이터 생성기
├── sample_data/              ← 바로 테스트 가능한 샘플 입력
│   ├── adc_capture.bin       ←  12-bit ADC 덤프 2,000,000 샘플 (3.8 MB, int16 LE)
│   ├── adc_capture.json      ←  메타데이터 (fs=50 kS/s, bits=12, start_time ...)
│   ├── device.log            ←  같은 시간대 장비 로그 179줄 (깨진 줄 3개 포함)
│   └── ground_truth.json     ←  주입한 글리치 51건의 정답 위치
├── tests/                    ← pytest 18개 (단위 + 종단간)
├── docs/
│   ├── presentation.pptx/pdf ← 발표자료
│   ├── example_report/       ← sample_data 로 생성한 리포트 예시
│   └── images/               ← README 용 캡처
└── .github/workflows/ci.yml  ← GitHub Actions: lint + test(3.10~3.12) + 데모 실행
```

---

## 4. 실행 환경 설정

* Python **3.10 이상** (Windows / macOS / Linux)
* 외부 장비, API 키, 인터넷 연결 **불필요**

```bash
git clone https://github.com/backsunggi/adc-log-analyzer.git
cd adc-log-analyzer

python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
pip install -e .          # `adcscope` 명령 등록 (생략 시 `python -m adcscope` 로 실행)
```

---

## 5. 구동 명령어

### 5-1. 포함된 샘플 데이터로 바로 실행
```bash
adcscope analyze sample_data/adc_capture.bin --log sample_data/device.log --out report
```
→ `report/report.html` 을 브라우저로 열면 전체 결과를 볼 수 있습니다.

### 5-2. 로그만 빠르게 요약
```bash
adcscope logs sample_data/device.log
```

### 5-3. 대용량 테스트 데이터 생성 후 분석 (1 GB)
```bash
adcscope generate --out big_data --size-mb 1024 --fs 1000000 --f0 12345.6
adcscope analyze big_data/adc_capture.bin --log big_data/device.log --out report_big
```

### 5-4. 내 장비 데이터 분석
메타데이터 JSON 이 없으면 옵션으로 지정합니다.
```bash
adcscope analyze my_dump.bin --fs 2e6 --bits 14 --dtype uint16 --unsigned \
    --start-time "2026-11-20 09:30:00" --log my_device.log.gz --out my_report
```
또는 `my_dump.json` 사이드카를 같은 폴더에 둡니다:
```json
{"fs": 2000000, "bits": 14, "dtype": "uint16", "signed": false, "vref": 2.5,
 "start_time": "2026-11-20 09:30:00"}
```

### 5-5. 주요 옵션
| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--spike-k` | 8.0 | 스파이크 임계값 = k × σ(강건 추정). 작을수록 민감 |
| `--spike-min-lsb` | 16 | 임계값 하한 [LSB] |
| `--stuck-min-run` | 32 | 같은 값이 이 샘플 수 이상 반복되면 고착 |
| `--sat-min-run` | 3 | 레일 값이 이 샘플 수 이상 이어지면 포화 |
| `--window-ms` | 50 | 글리치-로그 매칭 시간 창 |
| `--chunk` / `--nfft` | 1048576 / 32768 | 청크 크기 / FFT 길이 |
| `--fail-on-glitch` | – | 글리치가 1건 이상이면 종료 코드 1 |

### 5-6. 테스트
```bash
pip install -r requirements-dev.txt
pytest -q          # 18 passed
ruff check adcscope tests
```

---

## 6. 알고리즘 요약

**스파이크 검출.** 각 샘플을 이웃 4샘플의 3차 라그랑주 보간
`x̂[n] = (−x[n−2] + 4x[n−1] + 4x[n+1] − x[n+2]) / 6` 으로 예측하고, 잔차가
`max(k·σ_MAD, 하한)` 을 넘으면 후보로 잡습니다. 이 예측은 정현파 오차가 O(ω⁴)라
샘플/주기가 40인 신호에서도 오차가 0.5 LSB 미만입니다. 이동 메디안 필터를 쓰면 같은 조건에서 약 90 LSB가 깎여
오검출이 쏟아집니다.
잔차는 실제 오차 e 에 커널 `[1/6, −2/3, 1, −2/3, 1/6]` 을 컨볼루션한 형태이므로,
후보 구간 안에서 **가장 짧은 연속 구간으로 최소자승 역컨볼루션**을 풀어 실제 오염 샘플과 글리치 크기를 구합니다.

**포화 / 고착.** 레일 코드의 연속 구간과 동일 값의 연속 구간을 벡터 연산(run-length)으로 찾습니다.
이 구간의 경계 ±4샘플은 스파이크로 중복 판정하지 않습니다.

**청크 경계 처리.** 각 청크는 앞뒤로 64샘플 이상 겹쳐 읽고, 결과는 청크 고유 구간으로 자른 뒤
마지막에 같은 유형의 인접 이벤트를 병합합니다. 그래서 경계에 걸친 이벤트도 하나로 복원됩니다 (`test_event_across_chunk_boundary_is_merged`).

**스펙트럼 지표.** NFFT 세그먼트마다 Blackman-Harris 윈도우 FFT 파워를 누적 평균합니다.
기본파는 파워 가중 중심으로 빈 사이 주파수까지 보정하고, 고조파는 `h·f0 mod fs` 로 접어서 에일리어싱된 위치를 찾습니다.
노이즈는 사용하지 않은 빈의 평균 밀도로 마스킹 구간을 보정합니다.
ENOB = (SINAD − 1.76) / 6.02.

**상관 분석.** 각 글리치에 가장 가까운 WARN 이상 로그를 이진 탐색으로 찾아 ±window 안이면 매칭합니다.
로그 주변 ±window 구간의 합집합 길이 ÷ 전체 시간으로 **우연 일치 기대율**을 계산해서,
"원래 에러가 많아서 우연히 겹친 것"과 "실제로 함께 발생하는 것"을 구분합니다.

---

## 7. 검증 결과

| 데이터 | 크기 | 처리 시간 | 처리량 | 최대 메모리 | 검출 (정답 대비) |
|---|---|---|---|---|---|
| `sample_data` | 3.8 MB / 2 M 샘플 | 0.10 s | 20 MS/s | – | 51/51, 오검출 0 |
| 생성 데이터 | **1 GB / 537 M 샘플** | **18.1 s** | **29.6 MS/s** | **217 MB** | **683/683, 오검출 0** |

* 스파이크 40건 모두 시작·끝 샘플 위치까지 정답과 정확히 일치
* 글리치 제외 시 SNR 63.6 dB, THD −65.0 dB (설계값: 노이즈 0.8 LSB + 양자화 → 63.6 dB, H2 −72 / H3 −66 dBc → −65.0 dB)
* 로그 동반 글리치 84.3% vs 우연 기대치 14.9% (5.7배). 원인 후보 1순위는 `SPI1 CRC mismatch` 이고,
  로그 상위권이던 I2C NACK 버스트는 글리치와 무관하다고 올바르게 걸러냄

---

## 8. LLM 활용 과정

### 사용 도구
* **Claude (Anthropic) 코딩 에이전트**: 설계 제안, 코드 작성, 테스트 작성, 실행·디버깅, 문서화
* 사람(개발자)의 역할: 주제·요구사항 결정, 중간 결과 검토, 최종 확인 및 제출

### 핵심 프롬프트
실제 사용한 프롬프트(요약)와, 같은 결과를 Claude Code / Codex 로 재현할 때 쓸 수 있는 단계별 프롬프트입니다.

**① 주제·요구사항 전달 (실제 사용)**
```
LLM 코딩 에이전트로 전기·전자 현업 문제를 해결하는 도구를 만들고 GitHub로 공유하는 과제야.
주제: 대용량 센서 덤프 및 장비 에러 로그 분석 — GB 단위 원시 ADC 데이터나 통신 에러 로그를 파싱해
글리치 구간을 찾고, NumPy·SciPy로 FFT 스펙트럼과 파형 그래프를 자동 출력.
제출물: 소스코드, 누구나 바로 돌려볼 수 있는 샘플 데이터, requirements.txt,
README(개요·기능·설치·실행·핵심 프롬프트·문제 해결 과정), 5~10장 발표자료(PPTX/PDF).
```

**② 설계 (재현용)**
```
GB 단위 int16 ADC 덤프를 메모리에 다 올리지 않고 한 번만 읽으면서
(1) 스파이크/포화/고착 글리치 검출 (2) Welch 평균 스펙트럼과 SNR·THD·ENOB
(3) 개요 그래프용 min/max 엔벨로프를 동시에 계산하는 구조를 설계해줘.
청크 경계에 걸친 이벤트가 누락되거나 중복되지 않게 하는 방법도 포함해.
```

**③ 검증 가능한 데이터 (재현용)**
```
정답(ground truth)을 알고 있는 더미 데이터 생성기를 만들어줘. 정현파+고조파+노이즈+12bit 양자화에
스파이크·포화·고착을 주입하고, 같은 시간대 로그에는 글리치와 연관된 에러와 무관한 에러 버스트를 섞어줘.
분석 결과를 정답과 비교해서 유형별 precision/recall 을 리포트에 넣어줘.
```

**④ 테스트 먼저 (재현용)**
```
이론값으로 검증하는 pytest 를 작성해줘: 이상적인 12bit 정현파의 ENOB≈12, -60dBc 3차 고조파의 THD≈-60dB,
에일리어싱된 고조파의 위치, 청크 경계를 가로지르는 고착 구간의 병합, 깨진 로그 줄 처리.
```

**⑤ 성능 확인 (재현용)**
```
1GB 파일을 생성해서 처리 시간과 최대 메모리(RSS)를 측정해줘. 메모리가 파일 크기에 비례하면 원인을 찾아 고쳐줘.
```

### 문제 해결 과정 (실제 디버깅 기록)

| # | 증상 | 원인 분석 | 해결 | 확인 |
|---|---|---|---|---|
| 1 | (설계 단계) 이동 메디안 필터로 스파이크를 찾으면 정현파 꼭지점에서 오검출 우려 | 샘플/주기 40이면 메디안이 꼭지점을 진폭의 ~5% (≈90 LSB) 깎음 | 이웃 4점 **3차 보간 예측 잔차**로 변경 | 잔차 < 0.5 LSB를 테스트로 고정 |
| 2 | 1샘플 스파이크가 `length 5`로 보고됨 | 보간 잔차가 `[1/6, −2/3, 1, −2/3, 1/6]` 형태로 ±2샘플까지 번짐 | 1차 시도: 주변 3차 다항식 피팅 → **실패** (±10샘플이 반주기라 피팅 오차가 큼). 2차: 커널을 이용한 **희소 역컨볼루션** | 스파이크 40/40 구간 정확히 일치, 폭 1~3 파라미터 테스트 |
| 3 | 에일리어싱 테스트 실패 (3차 고조파를 못 찾음) | f0=20 kHz, fs=50 kHz면 H2(40k)와 H3(60k)가 **둘 다 10 kHz로 접혀** 같은 빈에 겹침. 코드가 아니라 테스트 설계 오류 | f0=17 kHz로 변경 (H3 → 1 kHz) | 통과 |
| 4 | 짧은 샘플 생성 시 `ValueError: high - low < 0`, 상관 테스트 실패 | 로그 이벤트 시각 범위가 고정값(3 s ~ duration−3 s)이었고, 글리치 수가 길이와 무관하게 40개라 4초 데이터에서 우연 일치율이 80% | 시간 범위를 길이 비율로, 글리치 수를 길이에 비례하도록 수정 | 종단간 테스트 통과 |
| 5 | 1 GB 분석 시 최대 메모리 **1,389 MB** (파일 크기보다 큼) | `np.memmap` 슬라이스로 접근한 페이지가 프로세스 RSS 에 남아 누적 | 필요한 구간만 `seek + fromfile` 로 읽는 `RawReader` 로 교체하고, 청크를 4M → 1M 샘플로 조정 | **217 MB**, 처리량 25.0 → 29.6 MS/s |
| 6 | 리포트를 GitHub에서 보면 메시지 템플릿 일부가 사라짐 | 숫자 자리표시자 `<N>` 을 GitHub Markdown이 HTML 태그로 보고 제거 | 자리표시자를 `#` 으로 변경 | 표 정상 표시 |

### 배운 점
* **정답을 아는 데이터부터 만들게 하면** 에이전트의 결과를 숫자로 검증할 수 있습니다 (precision/recall, 이론 SNR).
* LLM이 처음 낸 해법이 그럴듯해 보여도(#2 다항식 피팅) **실제로 돌려 보면 틀리는 경우**가 있습니다. "측정 → 원인 가설 → 수정 → 재측정" 루프를 에이전트에게 명시적으로 요구하는 것이 효과적이었습니다.
* 테스트가 실패했다고 해서 코드가 틀린 것은 아닙니다(#3). 실패 원인이 테스트 설계에 있는지도 함께 따져 봐야 합니다.
* 성능 주장("메모리 일정")은 **직접 측정**해야 합니다(#5).

---

## 9. 한계 및 향후 과제
* 스파이크 검출은 과샘플링된 신호(f < fs/10)에서 가장 정확합니다. 나이퀴스트에 가까운 신호는 잔차가 커져 임계값이 올라가므로, 감도가 떨어지되 오검출이 폭증하지는 않습니다.
* 스펙트럼 지표는 단일 톤 입력을 가정합니다. 다중 톤·변조 신호용 지표는 미지원입니다.
* 로그 타임스탬프와 ADC 시작 시각은 같은 시계를 쓴다고 가정합니다. 시계 오프셋 자동 추정(교차상관)은 향후 과제입니다.
* 향후: PyVISA 로 오실로스코프 캡처를 직접 받아 분석, 멀티채널, Streamlit 대시보드.

## 라이선스
MIT
