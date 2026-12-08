"""스트리밍 스펙트럼 분석과 ADC 동적 성능 지표 (THD / SNR / SINAD / SFDR / ENOB).

파일 전체를 메모리에 올리지 않고, nfft 길이 세그먼트별 윈도우 FFT 파워를
누적 평균(Welch 방식, 겹침 없음)한다. 글리치가 포함된 세그먼트를 제외한
"클린" 스펙트럼도 따로 누적해 글리치가 노이즈 플로어에 주는 영향을 비교할 수 있다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import get_window

WINDOW = "blackmanharris"  # 4-term Blackman-Harris: 사이드로브 -92 dB
LOBE = 5  # 메인로브 반폭(빈). BH4 메인로브 ±4빈 + 여유 1빈


class SpectrumAccumulator:
    def __init__(self, nfft: int):
        self.nfft = int(nfft)
        self.window = get_window(WINDOW, self.nfft, fftbins=True)
        self.sum_all = np.zeros(self.nfft // 2 + 1)
        self.sum_clean = np.zeros(self.nfft // 2 + 1)
        self.n_all = 0
        self.n_clean = 0

    def add(self, seg: np.ndarray, clean: bool) -> None:
        x = seg.astype(np.float64)
        x -= x.mean()
        p = np.abs(np.fft.rfft(x * self.window)) ** 2
        self.sum_all += p
        self.n_all += 1
        if clean:
            self.sum_clean += p
            self.n_clean += 1

    def add_many(self, segs: np.ndarray, clean_mask: np.ndarray) -> None:
        """(k, nfft) 배열을 한 번에 처리 (벡터화)."""
        if len(segs) == 0:
            return
        x = segs.astype(np.float64)
        x -= x.mean(axis=1, keepdims=True)
        p = np.abs(np.fft.rfft(x * self.window, axis=1)) ** 2
        self.sum_all += p.sum(axis=0)
        self.n_all += len(segs)
        if clean_mask.any():
            self.sum_clean += p[clean_mask].sum(axis=0)
            self.n_clean += int(clean_mask.sum())

    @property
    def psd_all(self) -> np.ndarray | None:
        return self.sum_all / self.n_all if self.n_all else None

    @property
    def psd_clean(self) -> np.ndarray | None:
        return self.sum_clean / self.n_clean if self.n_clean else None


@dataclass
class ToneMetrics:
    f0_hz: float
    amplitude_dbfs: float
    amplitude_lsb: float
    thd_db: float
    snr_db: float
    sinad_db: float
    sfdr_dbc: float
    enob_bits: float
    enob_fs_bits: float  # 풀스케일 환산 ENOB
    noise_floor_dbfs: float  # 빈당 평균 노이즈 [dBFS]
    harmonics: list[dict]

    def to_dict(self) -> dict:
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


def _fold(f: float, fs: float) -> float:
    """나이퀴스트를 넘는 주파수를 0~fs/2 로 접는다 (에일리어싱)."""
    f = f % fs
    return fs - f if f > fs / 2 else f


def dbfs_scale(nfft: int, bits: int) -> float:
    """빈 파워 → dBFS 변환 분모. 풀스케일 정현파의 피크 빈이 0 dBFS."""
    w = get_window(WINDOW, nfft, fftbins=True)
    return (2 ** (bits - 1) * w.sum() / 2) ** 2


def tone_metrics(psd: np.ndarray, fs: float, bits: int, n_harmonics: int = 5) -> ToneMetrics:
    """단일 톤 입력 기준 ADC 동적 성능 지표 계산 (IEEE 1241 방식 근사)."""
    nb = psd.size
    nfft = (nb - 1) * 2
    w = get_window(WINDOW, nfft, fftbins=True)
    df = fs / nfft
    used = np.zeros(nb, dtype=bool)
    used[: LOBE + 1] = True  # DC

    def lobe(k: int) -> slice:
        return slice(max(0, k - LOBE), min(nb, k + LOBE + 1))

    # 기본파
    search = psd.copy()
    search[: LOBE + 1] = 0
    k0 = int(np.argmax(search))
    sl = lobe(k0)
    bins = np.arange(sl.start, sl.stop)
    p_fund = float(psd[sl].sum())
    f0 = float((bins * psd[sl]).sum() / p_fund * df)  # 파워 가중 중심 → 빈 사이 주파수 보정
    used[sl] = True

    # 고조파 (에일리어싱 고려)
    harmonics = []
    p_harm = 0.0
    for h in range(2, n_harmonics + 2):
        fh = _fold(h * f0, fs)
        kh = int(round(fh / df))
        lo, hi = max(LOBE + 1, kh - 2), min(nb, kh + 3)
        if lo >= hi:
            continue
        kh = lo + int(np.argmax(psd[lo:hi]))
        slh = lobe(kh)
        if used[slh].any():  # 기본파/DC/다른 고조파와 겹치면 건너뜀
            continue
        ph = float(psd[slh].sum())
        used[slh] = True
        p_harm += ph
        harmonics.append(
            {"order": h, "freq_hz": round(float(kh * df), 2),
             "dbc": round(float(10 * np.log10(ph / p_fund)), 2)}
        )

    # 노이즈: 사용되지 않은 빈의 평균 밀도 × 전체 빈 수 (마스킹 구간 보정)
    free = ~used
    noise_density = float(psd[free].mean())
    p_noise = noise_density * (nb - (LOBE + 1))

    # SFDR: 기본파 피크 대비 가장 큰 스퍼(고조파 포함) 피크
    spur = psd.copy()
    spur[: LOBE + 1] = 0
    spur[sl] = 0
    sfdr = 10 * np.log10(psd[k0] / spur.max()) if spur.max() > 0 else float("inf")

    sinad = 10 * np.log10(p_fund / (p_noise + p_harm))
    # 진폭: Parseval → 양측 대역 파워 = nfft * A²/4 * Σw²
    amp = float(np.sqrt(4 * p_fund / (nfft * np.sum(w**2))))
    amp_dbfs = 20 * np.log10(amp / 2 ** (bits - 1))
    scale = dbfs_scale(nfft, bits)
    return ToneMetrics(
        f0_hz=f0,
        amplitude_dbfs=float(amp_dbfs),
        amplitude_lsb=amp,
        thd_db=float(10 * np.log10(p_harm / p_fund)) if p_harm > 0 else float("-inf"),
        snr_db=float(10 * np.log10(p_fund / p_noise)),
        sinad_db=float(sinad),
        sfdr_dbc=float(sfdr),
        enob_bits=float((sinad - 1.76) / 6.02),
        enob_fs_bits=float((sinad - 1.76 - amp_dbfs) / 6.02),
        noise_floor_dbfs=float(10 * np.log10(noise_density / scale)),
        harmonics=harmonics,
    )
