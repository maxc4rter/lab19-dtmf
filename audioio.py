"""Ввод-вывод: поиск, чтение и запись звуковых файлов, запись CSV."""
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

SUPPORTED = {".wav", ".flac"}
SERVICE = {".json", ".txt"}       # служебные файлы, пропускаются молча
LONG_SECONDS = 600


@dataclass
class Sound:
    """Прочитанный звуковой файл."""

    x: np.ndarray       # моно, float64, диапазон -1...1
    fs: int             # частота дискретизации, Гц
    channels: int       # число каналов в файле
    subtype: str        # тип отсчётов (разрядность)
    clipped: int        # число отсчётов на полной шкале


def list_sounds(source: Path) -> list[Path]:
    """Возвращает список звуковых файлов из файла или каталога."""
    if not source.exists():
        raise FileNotFoundError(f"путь не найден: {source}")
    if source.is_file():
        if source.suffix.lower() not in SUPPORTED:
            raise ValueError(f"неподдерживаемый формат: {source.name} "
                             "(нужен WAV или FLAC)")
        return [source]
    files = []
    for path in sorted(source.iterdir()):
        if not path.is_file():
            continue
        if path.suffix.lower() in SUPPORTED:
            files.append(path)
        elif path.suffix.lower() not in SERVICE:
            print(f"пропуск (неподдерживаемый формат): {path.name}")
    if not files:
        raise ValueError(f"в каталоге нет звуковых файлов: {source}")
    return files


def load(path: Path) -> Sound:
    """Читает WAV/FLAC любой разрядности и сводит каналы в моно."""
    try:
        info = sf.info(str(path))
        if info.duration > LONG_SECONDS:
            megabytes = info.frames * info.channels * 8 / 1e6
            print(f"предупреждение: {path.name} длиннее 10 минут, "
                  f"потребуется не менее {megabytes:.0f} МБ памяти",
                  file=sys.stderr)
        data, fs = sf.read(str(path), dtype="float64", always_2d=True)
    except sf.LibsndfileError as error:
        raise ValueError(f"не удалось прочитать {path.name}: файл повреждён "
                         "или это не звук") from error
    if data.shape[0] == 0:
        raise ValueError(f"в файле нет отсчётов: {path.name}")
    if not np.all(np.isfinite(data)):
        raise ValueError(f"в файле есть нечисловые отсчёты: {path.name}")
    # у 16-битного файла наибольшее положительное значение равно 32767/32768
    clipped = int(np.sum(np.abs(data) >= 32767 / 32768))
    return Sound(data.mean(axis=1), fs, info.channels, info.subtype, clipped)


def save(path: Path, fs: int, x: np.ndarray) -> None:
    """Записывает 16-битный WAV, предварительно проверяя диапазон."""
    path.parent.mkdir(parents=True, exist_ok=True)
    peak = float(np.max(np.abs(x)))
    if peak > 1.0:
        print(f"предупреждение: перегрузка в {path.name} "
              f"(пик {peak:.2f}), сигнал нормирован", file=sys.stderr)
        x = x / peak
    sf.write(str(path), np.clip(x, -1.0, 1.0), fs, subtype="PCM_16")


def write_csv(path: Path, rows: list[dict]) -> None:
    """Записывает таблицу в CSV (разделитель «;», открывается в Excel)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter=";")
        writer.writeheader()
        writer.writerows(rows)
