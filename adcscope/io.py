"""원시 ADC 파일 입출력.

* 바이너리 파일은 필요한 구간만 seek + read 하는 리더로 열어 파일 크기와 무관하게
  일정한 메모리만 사용한다 (GB 단위 파일 대응).
* 같은 이름의 ``.json`` 사이드카 파일에 샘플링 주파수 등 메타데이터를 둔다.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

SUPPORTED_DTYPES = ("int16", "uint16", "int32", "float32")


@dataclass
class AdcMeta:
    """ADC 캡처 메타데이터."""

    fs: float  # 샘플링 주파수 [Hz]
    bits: int = 12  # ADC 분해능
    dtype: str = "int16"  # 파일 저장 형식
    signed: bool = True  # True: 2의 보수 코드(-2^(b-1) ~ 2^(b-1)-1), False: 0 ~ 2^b-1
    vref: float = 3.3  # 풀스케일 전압 범위 [V] (peak-to-peak)
    start_time: str | None = None  # ISO8601, 로그 상관 분석에 사용
    channel: str = "CH0"
    extra: dict = field(default_factory=dict)

    # ---- 코드 범위 ---------------------------------------------------------
    @property
    def code_min(self) -> int:
        return -(1 << (self.bits - 1)) if self.signed else 0

    @property
    def code_max(self) -> int:
        return (1 << (self.bits - 1)) - 1 if self.signed else (1 << self.bits) - 1

    @property
    def full_scale_codes(self) -> int:
        return 1 << self.bits

    def to_volts(self, codes: np.ndarray) -> np.ndarray:
        lsb = self.vref / self.full_scale_codes
        if self.signed:
            return codes.astype(np.float64) * lsb
        return (codes.astype(np.float64) - self.full_scale_codes / 2) * lsb

    @property
    def start_datetime(self) -> datetime | None:
        return datetime.fromisoformat(self.start_time) if self.start_time else None

    # ---- 직렬화 -------------------------------------------------------------
    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> AdcMeta:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)


def sidecar_path(raw_path: Path) -> Path:
    return Path(raw_path).with_suffix(".json")


def resolve_meta(raw_path: Path, **overrides) -> AdcMeta:
    """사이드카 JSON을 읽고, CLI 인자로 들어온 값(None 이 아닌 것)으로 덮어쓴다."""
    side = sidecar_path(raw_path)
    if side.exists():
        meta = AdcMeta.load(side)
    else:
        if overrides.get("fs") is None:
            raise ValueError(
                f"메타데이터 파일 {side.name} 이 없습니다. --fs (샘플링 주파수)를 지정하세요."
            )
        meta = AdcMeta(fs=overrides["fs"])
    for key, value in overrides.items():
        if value is not None:
            setattr(meta, key, value)
    if meta.dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"지원하지 않는 dtype: {meta.dtype} (지원: {SUPPORTED_DTYPES})")
    return meta


class RawReader:
    """원시 바이너리를 배열처럼 슬라이싱해서 읽는 리더 (리틀 엔디언 가정).

    ``np.memmap`` 은 한 번 접근한 페이지가 프로세스 RSS 에 계속 잡혀서 1 GB 파일을
    끝까지 훑으면 RSS 가 1.4 GB 까지 올라갔다. 필요한 구간만 seek + read 하면
    메모리 사용량이 청크 크기 수준으로 고정된다.
    """

    def __init__(self, path: Path, dtype: np.dtype):
        self.path = Path(path)
        self.dtype = dtype
        self._n = self.path.stat().st_size // dtype.itemsize

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, s: slice) -> np.ndarray:
        if not isinstance(s, slice) or s.step not in (None, 1):
            raise TypeError("연속 구간 슬라이스만 지원합니다 (예: reader[a:b])")
        a, b, _ = s.indices(self._n)
        if b <= a:
            return np.zeros(0, dtype=self.dtype)
        with open(self.path, "rb") as fh:
            fh.seek(a * self.dtype.itemsize)
            return np.fromfile(fh, dtype=self.dtype, count=b - a)


def open_raw(raw_path: Path, meta: AdcMeta) -> RawReader:
    """원시 바이너리를 연다. 반환값은 ``reader[a:b]`` 로 구간을 읽을 수 있다."""
    raw_path = Path(raw_path)
    dt = np.dtype(meta.dtype).newbyteorder("<")
    size = raw_path.stat().st_size
    if size % dt.itemsize:
        raise ValueError(
            f"파일 크기({size} B)가 샘플 크기({dt.itemsize} B)의 배수가 아닙니다. dtype 을 확인하세요."
        )
    return RawReader(raw_path, dt)


def iter_chunks(
    data, chunk: int, overlap: int = 0
) -> Iterator[tuple[int, int, np.ndarray, int]]:
    """(core_start, core_end, padded_block, block_start) 을 순서대로 돌려준다.

    padded_block 은 [core_start - overlap, core_end + overlap) 구간이며
    경계에서 잘린다. 검출 알고리즘은 padded 구간에서 계산하고
    core 구간에 속한 결과만 채택해 청크 경계 누락/중복을 막는다.
    """
    n = len(data)
    for core_start in range(0, n, chunk):
        core_end = min(core_start + chunk, n)
        lo = max(0, core_start - overlap)
        hi = min(n, core_end + overlap)
        yield core_start, core_end, np.asarray(data[lo:hi]), lo
