"""Исследование параметров (часть В): таблицы CSV и графики."""
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

import audioio
import metrics
import plots
import synth
from processing import Params, process

SNRS = (20, 10, 0, -5, -10, -15)    # дБ; первые три заданы вариантом
TRIALS = 30                          # реализаций шума на каждую точку

# серия опытов -> список (подпись, изменяемые параметры)
SERIES = {
    "Длина кадра": [(f"{v} мс", {"frame": float(v)})
                    for v in (10, 20, 40, 80)],
    "Порог энергии": [(f"{v}", {"threshold": v}) for v in (0.1, 0.3, 0.5, 0.7)],
    "Порядок фильтра": [("без фильтра", {"order": 0}), ("2", {"order": 2}),
                        ("4", {"order": 4}), ("8", {"order": 8})],
    "Полоса фильтра": [(f"{a}-{b} Гц", {"low": float(a), "high": float(b)})
                       for a, b in ((300, 3000), (600, 1800), (680, 1660))],
    "Метод распознавания": [("Гёрцель", {"method": "goertzel"}),
                            ("БПФ", {"method": "fft"})],
}


def noisy_set(clean: np.ndarray, level: float) -> list[np.ndarray]:
    """Одни и те же реализации шума для всех сравниваемых параметров."""
    rng = np.random.default_rng([synth.SEED, int(level) + 100])
    return [synth.add_noise(clean, level, rng) for _ in range(TRIALS)]


def evaluate(signals: list, clean: np.ndarray, segments: list,
             params: Params) -> dict:
    """Средние показатели по всем реализациям шума."""
    scores, before, after, elapsed = [], [], [], []
    for x in signals:
        start = time.perf_counter()
        result = process(x, synth.FS, params)
        elapsed.append((time.perf_counter() - start) * 1000)
        scores.append(metrics.score(result.digits, synth.NUMBER, segments))
        before.append(metrics.snr(clean, x))
        after.append(metrics.snr(clean, result.filtered))
    errors = [s["error_ms"] for s in scores if not np.isnan(s["error_ms"])]
    whole = [s["correct"] == s["total"] and s["extra"] == 0 for s in scores]
    return {
        "accuracy_%": round(100 * float(np.mean([s["accuracy"]
                                                 for s in scores])), 1),
        "whole_number_%": round(100 * float(np.mean(whole)), 1),
        "extra": round(float(np.mean([s["extra"] for s in scores])), 2),
        "bound_error_ms": (round(float(np.mean(errors)), 1)
                           if errors else ""),
        "snr_before_db": round(float(np.mean(before)), 2),
        "snr_after_db": round(float(np.mean(after)), 2),
        "time_ms": round(float(np.mean(elapsed)), 2),
    }


def run(base: Params, output: Path) -> None:
    """Проводит все серии опытов на синтетическом сигнале с эталоном."""
    clean, segments = synth.dial(synth.NUMBER)
    sets = {level: noisy_set(clean, level) for level in SNRS}
    series, everything = {}, []
    print(f"\nОпыты: доля верных цифр, % ({TRIALS} реализаций шума)")
    header = "".join(f"{s:>8}" for s in SNRS)
    for name, variants in SERIES.items():
        print(f"\n{name:22}SNR, дБ:{header}")
        series[name] = []
        for label, change in variants:
            params = replace(base, **change)
            line = ""
            for level in SNRS:
                row = {"series": name, "variant": label,
                       "file": "synthetic_dtmf", "snr_db": level,
                       "method": params.method, "frame_ms": params.frame,
                       "threshold": params.threshold, "order": params.order,
                       "low_hz": params.low, "high_hz": params.high,
                       **evaluate(sets[level], clean, segments, params)}
                series[name].append(row)
                everything.append(row)
                line += f"{row['accuracy_%']:8}"
            print(f"  {label:28}{line}")
    audioio.write_csv(output / "experiments.csv", everything)
    plots.experiments(output / "experiments.png", series, SNRS)

    # главная таблица варианта: доля верных цифр при разных SNR
    main_table = []
    for level in SNRS:
        values = evaluate(sets[level], clean, segments, base)
        main_table.append({"SNR, дБ": level,
                           "верных цифр, %": values["accuracy_%"],
                           "номер целиком, %": values["whole_number_%"],
                           "лишних на сигнал": values["extra"],
                           "ошибка границ, мс": values["bound_error_ms"],
                           "SNR после фильтра, дБ": values["snr_after_db"]})
    audioio.write_csv(output / "accuracy_by_snr.csv", main_table)
    print("\nГлавная таблица (параметры запуска):")
    for row in main_table:
        print(f"  SNR {row['SNR, дБ']:>4} дБ: верных цифр "
              f"{row['верных цифр, %']:5} %, номер целиком "
              f"{row['номер целиком, %']:5} %")
