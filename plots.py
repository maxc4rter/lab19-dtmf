"""Построение графиков."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from metrics import db
from processing import COLUMNS, KEYS, ROWS, Params, Result

WINDOW_MS = 32      # окно спектрограммы: шаг по частоте 31 Гц


def _save(fig: plt.Figure, path: Path) -> None:
    """Компонует, сохраняет и закрывает рисунок."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def spectrum(x: np.ndarray, fs: int) -> tuple:
    """Амплитудный спектр с окном Ханна, дБFS."""
    w = np.hanning(x.size)
    amplitude = 2 * np.abs(np.fft.rfft(x * w)) / w.sum()
    return np.fft.rfftfreq(x.size, 1 / fs), db(amplitude)


def _spectrogram(ax: plt.Axes, x: np.ndarray, fs: int) -> None:
    """Спектрограмма с единой шкалой уровней."""
    size = min(int(WINDOW_MS * fs / 1000), x.size)
    f, t, z = signal.stft(x, fs, "hann", size, size * 3 // 4)
    # stft делит на сумму окна: для амплитуды синусоиды умножаем на 2
    image = ax.pcolormesh(t, f, db(2 * np.abs(z)), cmap="magma", vmin=-80,
                          vmax=-10, shading="auto")
    ax.set(xlabel="Время, с", ylabel="Частота, Гц", ylim=(0, min(fs / 2, 4000)))
    ax.figure.colorbar(image, ax=ax, label="дБFS")


def overview(path: Path, x: np.ndarray, fs: int, name: str,
             fragment: float) -> None:
    """Осциллограмма, фрагмент, спектр и спектрограмма (часть А)."""
    fig, ax = plt.subplots(4, 1, figsize=(10, 12))
    t = np.arange(x.size) / fs
    ax[0].plot(t, x, lw=0.4)
    ax[0].set(title=f"{name}: осциллограмма", xlabel="Время, с",
              ylabel="Амплитуда")
    first = int(fragment * fs)
    piece = slice(first, first + int(0.02 * fs))
    ax[1].plot(1000 * t[piece], x[piece], lw=0.8)
    ax[1].set(title="Фрагмент 20 мс", xlabel="Время, мс", ylabel="Амплитуда")
    f, level = spectrum(x, fs)
    ax[2].plot(f, level, lw=0.6)
    ax[2].set(title="Амплитудный спектр (окно Ханна)", xlabel="Частота, Гц",
              ylabel="Уровень, дБFS", ylim=(-120, 0))
    for freq in ROWS + COLUMNS:
        ax[2].axvline(freq, color="gray", lw=0.5, ls=":")
    ax[3].set_title(f"Спектрограмма (окно Ханна {WINDOW_MS} мс)")
    _spectrogram(ax[3], x, fs)
    for axis in ax:
        axis.grid(alpha=0.2)
    _save(fig, path)


def compare(path: Path, before: np.ndarray, after: np.ndarray,
            fs: int) -> None:
    """Сигнал до и после фильтра при одинаковых масштабах осей."""
    fig, ax = plt.subplots(3, 2, figsize=(14, 10))
    limit = 1.05 * max(np.abs(before).max(), np.abs(after).max(), 1e-3)
    t = np.arange(before.size) / fs
    for col, (title, x) in enumerate((("До фильтра", before),
                                      ("После фильтра", after))):
        ax[0, col].plot(t, x, lw=0.4)
        ax[0, col].set(title=title, xlabel="Время, с", ylabel="Амплитуда",
                       ylim=(-limit, limit))
        f, level = spectrum(x, fs)
        ax[1, col].plot(f, level, lw=0.5)
        ax[1, col].set(xlabel="Частота, Гц", ylabel="Уровень, дБFS",
                       ylim=(-140, 0))
        _spectrogram(ax[2, col], x, fs)
    _save(fig, path)


def response(path: Path, sos: np.ndarray, fs: int, p: Params) -> None:
    """АЧХ полосового фильтра: один проход и filtfilt."""
    f, h = signal.sosfreqz(sos, worN=4096, fs=fs)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(f, db(h), label="один проход")
    ax.plot(f, 2 * db(h), label="прямой и обратный проход")
    for freq in ROWS + COLUMNS:
        ax.axvline(freq, color="gray", lw=0.6, ls=":")
    ax.set(title=f"АЧХ фильтра Баттерворта {p.low:g}-{p.high:g} Гц, "
                 f"порядок прототипа {p.order} (пунктир - частоты DTMF)",
           xlabel="Частота, Гц", ylabel="Коэффициент передачи, дБ",
           ylim=(-80, 5))
    ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, path)


def segments(path: Path, result: Result, fs: int) -> None:
    """Сигнал, энергия, порог и распознанные цифры."""
    fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    t = np.arange(result.filtered.size) / fs
    ax[0].plot(t, result.filtered, lw=0.4)
    top = max(np.abs(result.filtered).max(), 1e-3)
    ax[0].set(ylabel="Амплитуда", ylim=(-1.4 * top, 1.4 * top),
              title=f"Распознано: {result.number or 'ничего'}")
    for d in result.digits:
        ax[0].axvspan(d.start, d.end, color="orange", alpha=0.25)
        ax[0].text((d.start + d.end) / 2, 1.15 * top, d.key, ha="center",
                   va="center", fontsize=14, fontweight="bold")
    ax[1].plot(result.times, result.energy, label="энергия кадра")
    ax[1].axhline(result.level, color="red", ls="--", label="порог")
    ax[1].set(xlabel="Время, с", ylabel="Средняя мощность")
    ax[1].legend(loc="upper right")
    for axis in ax:
        axis.grid(alpha=0.2)
    _save(fig, path)


def powers(path: Path, result: Result, method: str) -> None:
    """Тепловая карта мощностей на восьми частотах для каждой цифры."""
    if not result.digits:
        return
    table = np.array([d.powers for d in result.digits]).T
    table = 10 * np.log10(table / table.max(axis=0) + 1e-12)
    fig, ax = plt.subplots(figsize=(max(6, 0.7 * table.shape[1]), 4.5))
    image = ax.imshow(table, aspect="auto", cmap="viridis", vmin=-30, vmax=0)
    ax.set_yticks(range(8), [f"{f} Гц" for f in ROWS + COLUMNS])
    ax.set_xticks(range(table.shape[1]), [d.key for d in result.digits])
    ax.axhline(3.5, color="white", lw=1.5)
    name = "Гёрцель" if method == "goertzel" else "БПФ"
    ax.set(title=f"Мощность на частотах DTMF ({name})",
           xlabel="Найденная цифра")
    fig.colorbar(image, ax=ax, label="дБ относительно максимума")
    _save(fig, path)


def keypad(path: Path) -> None:
    """Таблица соответствия частот и клавиш."""
    fig, ax = plt.subplots(figsize=(6, 2.6))
    ax.axis("off")
    table = ax.table(cellText=[list(line) for line in KEYS],
                     rowLabels=[f"{f} Гц" for f in ROWS],
                     colLabels=[f"{f} Гц" for f in COLUMNS],
                     loc="center", cellLoc="center")
    table.scale(1, 1.6)
    _save(fig, path)


def experiments(path: Path, series: dict, snrs: tuple) -> None:
    """Графики «параметр - доля верных цифр» для каждой серии опытов."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, (name, rows) in zip(axes.ravel(), series.items()):
        labels = list(dict.fromkeys(r["variant"] for r in rows))
        for label in labels:
            part = [r for r in rows if r["variant"] == label]
            ax.plot(snrs, [r["accuracy_%"] for r in part], marker="o",
                    label=label)
        ax.set(title=name, xlabel="SNR, дБ", ylabel="Верных цифр, %",
               ylim=(-3, 103))
        ax.invert_xaxis()
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    for ax in axes.ravel()[len(series):]:
        ax.axis("off")
    _save(fig, path)
