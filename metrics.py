"""Метрики: уровни сигнала, SNR, доля верных цифр, параметры фильтра."""
import numpy as np
from scipy import signal


def db(x: np.ndarray | float) -> np.ndarray | float:
    """Амплитуда в децибелах относительно полной шкалы."""
    return 20 * np.log10(np.abs(x) + 1e-12)


def levels(x: np.ndarray) -> dict:
    """Пиковый уровень, уровень RMS (дБFS) и пик-фактор."""
    peak = float(np.max(np.abs(x)))
    rms = float(np.sqrt(np.mean(x ** 2)))
    return {"peak_db": float(db(peak)), "rms_db": float(db(rms)),
            "crest": peak / rms if rms > 0 else 0.0}


def snr(reference: np.ndarray, test: np.ndarray) -> float:
    """Отношение сигнал/шум относительно эталона, дБ."""
    n = min(reference.size, test.size)
    error = np.sum((test[:n] - reference[:n]) ** 2) + 1e-20
    return float(10 * np.log10(np.sum(reference[:n] ** 2) / error))


def score(digits: list, number: str, segments: list) -> dict:
    """Сравнивает найденные цифры с разметкой по перекрытию во времени.

    correct - верно распознанные цифры; extra - лишние срабатывания;
    error_ms - средняя ошибка определения границ.
    """
    used, errors, correct = set(), [], 0
    for key, (start, end) in zip(number, segments):
        best, best_overlap = None, 0.0
        for index, d in enumerate(digits):
            overlap = min(end, d.end) - max(start, d.start)
            if index not in used and overlap > best_overlap:
                best, best_overlap = index, overlap
        # участок засчитывается, если перекрывает больше половины цифры
        if best is None or best_overlap < 0.5 * (end - start):
            continue
        used.add(best)
        found = digits[best]
        errors += [abs(found.start - start), abs(found.end - end)]
        correct += found.key == key
    return {"correct": correct, "total": len(number),
            "accuracy": correct / len(number),
            "extra": len(digits) - len(used),
            "error_ms": 1000 * float(np.mean(errors)) if errors else np.nan}


def filter_info(sos: np.ndarray, fs: int) -> dict:
    """Затухание фильтра при прямом и обратном проходе (filtfilt)."""
    def gain(freqs: list) -> np.ndarray:
        _, h = signal.sosfreqz(sos, worN=freqs, fs=fs)
        return 2 * db(h)        # двойной проход удваивает затухание в дБ

    tones = [697, 770, 852, 941, 1209, 1336, 1477, 1633]
    stop = [f for f in (50, 100, 300, 3000, 3500) if f < fs / 2]
    return {"passband_min": float(np.min(gain(tones))),
            "stopband": {f: float(g) for f, g in zip(stop, gain(stop))}}
