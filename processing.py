"""Алгоритмы варианта 4: фильтр, сегментация по энергии, распознавание."""
from dataclasses import dataclass

import numpy as np
from scipy import signal

ROWS = (697, 770, 852, 941)             # частоты строк клавиатуры, Гц
COLUMNS = (1209, 1336, 1477, 1633)      # частоты столбцов, Гц
KEYS = ("123A", "456B", "789C", "*0#D")
METHODS = ("goertzel", "fft")


@dataclass
class Params:
    """Параметры конвейера распознавания."""

    method: str = "goertzel"    # способ оценки мощности на частотах
    low: float = 600.0          # нижняя частота среза фильтра, Гц
    high: float = 1800.0        # верхняя частота среза фильтра, Гц
    order: int = 4              # порядок прототипа Баттерворта, 0 - без фильтра
    frame: float = 20.0         # длина кадра энергии, мс
    hop: float = 5.0            # шаг кадров, мс
    threshold: float = 0.3      # порог: доля между уровнем паузы и тона
    min_duration: float = 40.0  # минимальная длительность цифры, мс
    purity: float = 0.35        # минимальная доля энергии на двух частотах

    def validate(self, fs: int) -> None:
        """Проверяет параметры для сигнала с частотой дискретизации fs."""
        if self.method not in METHODS:
            raise ValueError(f"неизвестный метод: {self.method}")
        if fs / 2 <= max(COLUMNS):
            raise ValueError(f"частота дискретизации {fs} Гц слишком мала "
                             "для DTMF (нужно не менее 4000 Гц)")
        if not 0 <= self.order <= 10:
            raise ValueError("--order должен быть от 0 до 10")
        if self.order:
            if self.high >= fs / 2:
                raise ValueError(f"--high={self.high:g} Гц не ниже частоты "
                                 f"Найквиста {fs / 2:g} Гц")
            if not 0 < self.low < self.high:
                raise ValueError("должно быть 0 < --low < --high")
        if not 1 <= self.hop <= self.frame <= 200:
            raise ValueError("должно быть 1 <= --hop <= --frame <= 200 мс")
        if not 0 < self.threshold < 1:
            raise ValueError("--threshold должен быть в диапазоне (0, 1)")
        if not 0 <= self.min_duration <= 1000:
            raise ValueError("--min-duration должен быть от 0 до 1000 мс")
        if not 0 <= self.purity < 1:
            raise ValueError("--purity должен быть в диапазоне [0, 1)")


@dataclass
class Digit:
    """Один найденный тональный сигнал."""

    start: float        # начало, с
    end: float          # конец, с
    key: str            # распознанная клавиша или «?»
    low: int            # найденная частота строки, Гц
    high: int           # найденная частота столбца, Гц
    purity: float       # доля энергии сегмента на этих двух частотах
    powers: np.ndarray  # мощности на восьми частотах


@dataclass
class Result:
    """Результат обработки одного сигнала."""

    filtered: np.ndarray    # сигнал после фильтра
    times: np.ndarray       # моменты центров кадров, с
    energy: np.ndarray      # средняя мощность кадров
    level: float            # порог мощности
    digits: list            # список Digit

    @property
    def number(self) -> str:
        """Распознанная строка символов."""
        return "".join(d.key for d in self.digits)


def design_filter(fs: int, p: Params) -> np.ndarray:
    """Полосовой БИХ-фильтр Баттерворта в виде секций второго порядка."""
    return signal.butter(p.order, (p.low, p.high), "bandpass", fs=fs,
                         output="sos")


def apply_filter(x: np.ndarray, fs: int, p: Params) -> np.ndarray:
    """Фильтрация без фазового сдвига (прямой и обратный проход)."""
    if p.order == 0:
        return x.copy()
    sos = design_filter(fs, p)
    if x.size <= 6 * len(sos) + 3:
        raise ValueError("сигнал слишком короткий для фильтрации")
    return signal.sosfiltfilt(sos, x)


def frame_energy(x: np.ndarray, fs: int, p: Params) -> tuple:
    """Средняя мощность в скользящих кадрах и их центры во времени."""
    size, step = int(p.frame * fs / 1000), int(p.hop * fs / 1000)
    if x.size < size:
        raise ValueError("сигнал короче одного кадра")
    starts = np.arange(0, x.size - size + 1, step)
    total = np.concatenate(([0.0], np.cumsum(x ** 2)))
    energy = (total[starts + size] - total[starts]) / size
    return (starts + size / 2) / fs, energy


def segment(times: np.ndarray, energy: np.ndarray, p: Params) -> tuple:
    """Находит участки, где мощность выше адаптивного порога."""
    floor, top = np.percentile(energy, (10, 95))
    level = float(floor + p.threshold * (top - floor))
    active = np.concatenate(([False], energy > level, [False]))
    edges = np.flatnonzero(np.diff(active.astype(int)))
    half = p.hop / 2000
    found = []
    for first, after in zip(edges[::2], edges[1::2]):
        start, end = times[first] - half, times[after - 1] + half
        if (end - start) * 1000 >= p.min_duration:
            found.append((float(start), float(end)))
    return found, level


def goertzel(x: np.ndarray, fs: int, freq: float) -> float:
    """Мощность на одной частоте по алгоритму Гёрцеля.

    Рекурсия s[n] = x[n] + c*s[n-1] - s[n-2], c = 2cos(2*pi*f/fs).
    Результат нормирован так, что для синусоиды он равен A^2/2.
    """
    c = 2 * np.cos(2 * np.pi * freq / fs)
    s = signal.lfilter([1.0], [1.0, -c, 1.0], x)
    power = s[-1] ** 2 + s[-2] ** 2 - c * s[-1] * s[-2]
    return float(2 * power / x.size ** 2)


def powers_goertzel(x: np.ndarray, fs: int) -> np.ndarray:
    """Мощности на восьми частотах DTMF по Гёрцелю."""
    return np.array([goertzel(x, fs, f) for f in ROWS + COLUMNS])


def powers_fft(x: np.ndarray, fs: int) -> np.ndarray:
    """Мощности на восьми частотах по пикам спектра с окном Ханна."""
    window = np.hanning(x.size)
    size = max(4096, 2 ** int(np.ceil(np.log2(x.size))))
    amplitude = 2 * np.abs(np.fft.rfft(x * window, size)) / window.sum()
    freqs = np.fft.rfftfreq(size, 1 / fs)
    result = []
    for f in ROWS + COLUMNS:
        near = np.abs(freqs - f) <= 0.015 * f      # допуск частоты 1,5 %
        result.append(amplitude[near].max() ** 2 / 2)
    return np.array(result)


def recognize(x: np.ndarray, fs: int, start: float, end: float,
              p: Params) -> Digit:
    """Распознаёт клавишу на участке сигнала."""
    piece = x[int(start * fs):int(end * fs)]
    estimate = powers_goertzel if p.method == "goertzel" else powers_fft
    powers = estimate(piece, fs)
    row = int(np.argmax(powers[:4]))
    column = int(np.argmax(powers[4:]))
    total = float(np.mean(piece ** 2)) + 1e-20
    purity = float((powers[row] + powers[4 + column]) / total)
    key = KEYS[row][column] if purity >= p.purity else "?"
    return Digit(start, end, key, ROWS[row], COLUMNS[column],
                 min(purity, 1.0), powers)


def process(x: np.ndarray, fs: int, p: Params) -> Result:
    """Полный конвейер: фильтр, энергия, сегментация, распознавание."""
    p.validate(fs)
    filtered = apply_filter(x, fs, p)
    times, energy = frame_energy(filtered, fs, p)
    found, level = segment(times, energy, p)
    digits = [recognize(filtered, fs, a, b, p) for a, b in found
              if int(b * fs) - int(a * fs) > 2]
    return Result(filtered, times, energy, level, digits)
