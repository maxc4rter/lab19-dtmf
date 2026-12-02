"""Интерфейс командной строки: распознавание DTMF (вариант 4)."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import audioio
import experiments
import metrics
import plots
from processing import (COLUMNS, METHODS, ROWS, Params, Result,
                        design_filter, process)


def parse_args() -> argparse.Namespace:
    """Разбирает аргументы командной строки."""
    d = Params()
    here = Path(__file__).parent
    p = argparse.ArgumentParser(
        description="Распознавание тонального набора DTMF")
    p.add_argument("--input", default=str(here / "sounds"),
                   help="файл WAV/FLAC или каталог")
    p.add_argument("--output", default=str(here / "results"),
                   help="каталог результатов")
    p.add_argument("--no-experiments", action="store_true",
                   help="не проводить серии опытов")
    p.add_argument("--method", choices=METHODS, default=d.method,
                   help="метод распознавания (по умолчанию %(default)s)")
    p.add_argument("--low", type=float, default=d.low,
                   help="нижний срез фильтра, Гц (%(default)s)")
    p.add_argument("--high", type=float, default=d.high,
                   help="верхний срез фильтра, Гц (%(default)s)")
    p.add_argument("--order", type=int, default=d.order,
                   help="порядок фильтра, 0 - без фильтра (%(default)s)")
    p.add_argument("--frame", type=float, default=d.frame,
                   help="длина кадра энергии, мс (%(default)s)")
    p.add_argument("--hop", type=float, default=d.hop,
                   help="шаг кадров, мс (%(default)s)")
    p.add_argument("--threshold", type=float, default=d.threshold,
                   help="порог энергии от 0 до 1 (%(default)s)")
    p.add_argument("--min-duration", type=float, default=d.min_duration,
                   help="минимальная длительность цифры, мс (%(default)s)")
    p.add_argument("--purity", type=float, default=d.purity,
                   help="мин. доля энергии на двух частотах (%(default)s)")
    return p.parse_args()


def noise_description(x: np.ndarray, fs: int, result: Result) -> list[str]:
    """Уровень шума в паузах и наличие импульсных помех."""
    mask = np.ones(x.size, bool)
    for d in result.digits:
        mask[max(0, int((d.start - 0.015) * fs)):int((d.end + 0.015) * fs)] = False
    pause = x[mask]
    if pause.size < fs // 20:
        return ["паузы не выделены, шум не оценивался"]
    rms = float(np.sqrt(np.mean(pause ** 2)))
    if rms < 1e-4:
        return ["шум в паузах практически отсутствует"]
    impulses = int(np.sum(np.abs(pause) > 6 * rms))
    spectrum = np.abs(np.fft.rfft(pause)) ** 2
    freqs = np.fft.rfftfreq(pause.size, 1 / fs)
    total = spectrum.sum()
    upper = freqs[np.searchsorted(np.cumsum(spectrum), 0.95 * total)]
    return [f"шум в паузах: RMS {metrics.db(rms):.1f} дБFS",
            f"95 % мощности шума лежит ниже {upper:.0f} Гц "
            f"(частота Найквиста {fs / 2:.0f} Гц)",
            f"импульсных выбросов (больше 6 RMS) в паузах: {impulses}"]


def report(path: Path, name: str, sound: audioio.Sound, result: Result,
           params: Params, quality: dict) -> None:
    """Текстовый отчёт о сигнале, фильтре и результате распознавания."""
    level = metrics.levels(sound.x)
    used = sorted({f for d in result.digits if d.key != "?"
                   for f in (d.low, d.high)})
    lines = [
        f"Файл: {name}",
        "",
        "ПАРАМЕТРЫ СИГНАЛА",
        f"частота дискретизации: {sound.fs} Гц",
        f"тип отсчётов (разрядность): {sound.subtype}",
        f"число каналов: {sound.channels}",
        f"длительность: {sound.x.size / sound.fs:.3f} с",
        f"пиковый уровень: {level['peak_db']:.2f} дБFS",
        f"уровень RMS: {level['rms_db']:.2f} дБFS",
        f"пик-фактор: {level['crest']:.2f}",
        f"перегрузка: {'есть, отсчётов ' + str(sound.clipped) if sound.clipped else 'нет'}",
        "",
        "СОСТАВЛЯЮЩИЕ СИГНАЛА И ПОМЕХИ",
        "тональные частоты, Гц: "
        + (", ".join(map(str, used)) if used else "не найдены"),
        *noise_description(sound.x, sound.fs, result),
        f"окно спектрограммы {plots.WINDOW_MS} мс: шаг по частоте "
        f"{1000 / plots.WINDOW_MS:.0f} Гц меньше расстояния между частотами "
        f"DTMF ({min(np.diff(ROWS + COLUMNS))} Гц) и окно короче тона",
        "",
        "ФИЛЬТР",
    ]
    if params.order:
        info = metrics.filter_info(design_filter(sound.fs, params), sound.fs)
        lines += [
            "тип: полосовой БИХ Баттерворта, секции второго порядка, "
            "прямой и обратный проход",
            f"порядок прототипа: {params.order} "
            f"(полосового фильтра: {2 * params.order})",
            f"частоты среза: {params.low:g} и {params.high:g} Гц",
            f"наименьшее усиление на частотах DTMF: "
            f"{info['passband_min']:.2f} дБ",
            "затухание в полосе задерживания: " + ", ".join(
                f"{f} Гц - {-g:.1f} дБ" for f, g in info["stopband"].items()),
        ]
    else:
        lines.append("фильтр отключён (--order 0)")
    lines += ["", "РАСПОЗНАВАНИЕ", f"метод: {params.method}",
              f"результат: {result.number or 'ничего не найдено'}", "",
              " №  начало, с  конец, с  цифра  частоты, Гц  доля энергии"]
    lines += [f"{i:2}  {d.start:9.3f}  {d.end:8.3f}  {d.key:>5}  "
              f"{d.low:4}+{d.high:<4}    {d.purity:.2f}"
              for i, d in enumerate(result.digits, 1)]
    if quality:
        lines += ["", "КАЧЕСТВО"]
        lines += [f"{key}: {value}" for key, value in quality.items()]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def handle(path: Path, params: Params, output: Path, truth: dict) -> dict:
    """Обрабатывает один файл и возвращает строку сводной таблицы."""
    sound = audioio.load(path)
    start = time.perf_counter()
    result = process(sound.x, sound.fs, params)
    elapsed = (time.perf_counter() - start) * 1000

    quality, row = {}, {"file": path.name, "method": params.method,
                        "frame_ms": params.frame,
                        "threshold": params.threshold, "order": params.order,
                        "recognized": result.number, "expected": "",
                        "correct": "", "extra": "", "snr_before_db": "",
                        "snr_after_db": "", "time_ms": round(elapsed, 2)}
    known = truth.get(path.name)
    if known:
        marks = metrics.score(result.digits, known["number"],
                              known["segments"])
        row.update(expected=known["number"],
                   correct=f"{marks['correct']} из {marks['total']}",
                   extra=marks["extra"])
        quality["верно распознано цифр"] = row["correct"]
        quality["лишних срабатываний"] = marks["extra"]
        reference = path.parent / known["reference"]
        if reference.exists():
            clean = audioio.load(reference).x
            # чистый сигнал не сравнивается сам с собой: SNR бесконечен
            if not np.array_equal(clean, sound.x):
                row["snr_before_db"] = round(metrics.snr(clean, sound.x), 2)
                quality["SNR до фильтра, дБ"] = row["snr_before_db"]
            row["snr_after_db"] = round(metrics.snr(clean, result.filtered), 2)
            quality["SNR после фильтра, дБ"] = row["snr_after_db"]
    quality["время обработки, мс"] = row["time_ms"]

    base = output / path.stem
    audioio.save(Path(f"{base}_filtered.wav"), sound.fs, result.filtered)
    report(Path(f"{base}_info.txt"), path.name, sound, result, params, quality)
    fragment = result.digits[0].start + 0.02 if result.digits else 0.0
    plots.overview(Path(f"{base}_overview.png"), sound.x, sound.fs, path.name,
                   fragment)
    plots.compare(Path(f"{base}_compare.png"), sound.x, result.filtered,
                  sound.fs)
    if params.order:
        plots.response(Path(f"{base}_response.png"),
                       design_filter(sound.fs, params), sound.fs, params)
    plots.segments(Path(f"{base}_segments.png"), result, sound.fs)
    plots.powers(Path(f"{base}_powers.png"), result, params.method)
    return row


def main() -> int:
    """Точка входа; возвращает код завершения."""
    args = parse_args()
    params = Params(args.method, args.low, args.high, args.order, args.frame,
                    args.hop, args.threshold, args.min_duration, args.purity)
    try:
        source, output = Path(args.input), Path(args.output)
        files = audioio.list_sounds(source)
        folder = source if source.is_dir() else source.parent
        truth_file = folder / "truth.json"
        truth = (json.loads(truth_file.read_text(encoding="utf-8"))
                 if truth_file.exists() else {})
        rows, failed = [], 0
        for path in files:
            try:
                row = handle(path, params, output, truth)
            except ValueError as error:
                print(f"ошибка ({path.name}): {error}", file=sys.stderr)
                failed += 1
                continue
            rows.append(row)
            print(f"{row['file']:20} распознано: {row['recognized']:14} "
                  f"верно: {row['correct'] or '-':9} "
                  f"SNR: {row['snr_before_db']} -> {row['snr_after_db']} дБ")
        if rows:
            audioio.write_csv(output / "summary.csv", rows)
            plots.keypad(output / "keypad.png")
        print(f"обработано: {len(rows)}, ошибок: {failed}")
        if rows and source.is_dir() and not args.no_experiments:
            params.validate(8000)
            experiments.run(params, output)
        if rows:
            print(f"\nрезультаты сохранены в папке {output.name}")
        return 1 if failed else 0
    except (OSError, ValueError) as error:
        print("ошибка:", error, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
