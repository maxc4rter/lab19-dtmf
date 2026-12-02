"""Синтез тестовых сигналов тонального набора DTMF."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

import audioio
from processing import COLUMNS, KEYS, ROWS

FS = 8000
NUMBER = "12345678900"          # 11 цифр, встречаются все от 0 до 9
SEED = 19
AMPLITUDE = 0.18                # амплитуда каждого из двух тонов
TONE, PAUSE, EDGE = 0.10, 0.07, 0.30    # длительности, с


def frequencies(key: str) -> tuple[int, int]:
    """Пара частот (строка, столбец) для клавиши."""
    for row, line in enumerate(KEYS):
        if key in line:
            return ROWS[row], COLUMNS[line.index(key)]
    raise ValueError(f"нет такой клавиши: {key!r}")


def tone(key: str, fs: int = FS) -> np.ndarray:
    """Сигнал одной клавиши с плавными фронтами по 5 мс."""
    t = np.arange(int(TONE * fs)) / fs
    low, high = frequencies(key)
    y = AMPLITUDE * (np.sin(2 * np.pi * low * t)
                     + np.sin(2 * np.pi * high * t))
    ramp = int(0.005 * fs)
    fade = np.linspace(0, 1, ramp)
    y[:ramp] *= fade
    y[-ramp:] *= fade[::-1]
    return y


def dial(number: str, fs: int = FS) -> tuple[np.ndarray, list]:
    """Набор номера: сигнал и истинные границы цифр в секундах."""
    parts = [np.zeros(int(EDGE * fs))]
    position = parts[0].size
    segments = []
    for index, key in enumerate(number):
        y = tone(key, fs)
        segments.append([position / fs, (position + y.size) / fs])
        gap = EDGE if index == len(number) - 1 else PAUSE
        pause = np.zeros(int(gap * fs))
        parts += [y, pause]
        position += y.size + pause.size
    return np.concatenate(parts), segments


def add_noise(x: np.ndarray, snr: float,
              rng: np.random.Generator) -> np.ndarray:
    """Добавляет белый гауссов шум с заданным SNR, дБ."""
    noise = rng.standard_normal(x.size)
    noise *= np.sqrt(np.sum(x ** 2) / np.sum(noise ** 2) / 10 ** (snr / 10))
    return x + noise


def generate(folder: Path, number: str = NUMBER) -> None:
    """Создаёт чистый сигнал, три зашумлённых и разметку truth.json."""
    if len(number) != 11 or not number.isdigit():
        raise ValueError("--number должен состоять из 11 цифр")
    clean, segments = dial(number)
    rng = np.random.default_rng(SEED)
    signals = {"dtmf_clean.wav": clean,
               "dtmf_snr20.wav": add_noise(clean, 20, rng),
               "dtmf_snr10.wav": add_noise(clean, 10, rng),
               "dtmf_snr00.wav": add_noise(clean, 0, rng)}
    for name, x in signals.items():
        audioio.save(folder / name, FS, x)
    # эталон лежит отдельно, чтобы не обрабатываться дважды
    audioio.save(folder / "reference" / "clean.wav", FS, clean)
    truth = {name: {"number": number, "segments": segments,
                    "reference": "reference/clean.wav"} for name in signals}
    (folder / "truth.json").write_text(json.dumps(truth, indent=1),
                                       encoding="utf-8")


def main() -> int:
    """Точка входа генератора."""
    p = argparse.ArgumentParser(description="Синтез сигналов DTMF")
    p.add_argument("--output", default=str(Path(__file__).parent / "sounds"),
                   help="каталог для звуковых файлов")
    p.add_argument("--number", default=NUMBER, help="номер из 11 цифр")
    args = p.parse_args()
    try:
        generate(Path(args.output), args.number)
    except (OSError, ValueError) as error:
        print("ошибка:", error, file=sys.stderr)
        return 2
    print(f"сигналы записаны в {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
