# audio-antispoofing-robustness

Оценка устойчивости детекторов аудиодипфейков к сдвигу распределения, искажениям сигнала и
состязательным атакам. Детектор рассматривается как индикатор: он запускается на «родных»,
соседних и искажённых данных, и измеряется, где и при какой силе воздействия он начинает ошибаться.

## Состав

- `src/adfd/` — фреймворк (CLI `adfd`): адаптеры детекторов, искажения, атаки, метрики, конвейер.
- `tests/` — тесты фреймворка (`pytest`, без GPU и без скачивания данных).
- `configs/` — реестр моделей, сетки искажений и атак, конвейеры прогонов.
- `scripts/` — скрипты кластера (Slurm): окружение, загрузка корпусов, запуск конвейеров.
- `results/report/` — сводные таблицы первой волны (июль 2026).
- `results/degradation_grid_ci.csv` — сетка деградации ΔEER первой волны с 95 % ДИ.
- `results/wave2/` — сводные таблицы второй волны (сентябрь 2026), см. ниже.
- `analysis/` — воспроизведение ключевых чисел статьи из сводных таблиц.
- `figures/` — скрипты, которые строят рисунки; `figures/article/` — готовые рисунки статьи.
- `docs/` — блок-схемы методики и конвейера.

## Установка

```
python3.12 -m venv .venv
.venv/bin/pip install -e .
.venv/bin/pip install -r requirements-gpu.txt
make test
```

Вторая строка достаточна для тестов и анализа; третья нужна для нейросетевых детекторов.
Подготовка кластера и тяжёлых моделей — `RUNBOOK.md` и `HEAVY_MODELS.md`.

## Модели

reference (LFCC + логистическая регрессия), RawNet2, AASIST, AASIST (базовая система ASVspoof 5),
AASIST3 (KAN; энкодер XLSR-53 по коду чекпойнта), Spectra-AASIST3 (XLS-R 300M),
SSL-AASIST (XLS-R 300M), XLSR-Mamba (XLS-R 300M),
Nes2Net (WavLM), Nes2Net-X (XLS-R 300M), линейные зонды на замороженных энкодерах
XLS-R 300M, WavLM-large, HuBERT-large, wav2vec2-large-lv60, WavLM-base-plus.
Реестр и источники чекпойнтов — `configs/models.yaml`, сильные и слабые стороны — `ARCHITECTURES.md`.

## Данные

ASVspoof 2019 LA, ASVspoof 2021 LA, In-the-Wild, ASVspoof 5 (оценочная часть, подвыборка
16 атак × 1500 + 6000 подлинных), корпуса шумов MUSAN, RIRS, ESC-50. В репозиторий не входят,
загружаются скриптами `scripts/download_*.sh` и `scripts/fetch_asvspoof5.py`.

## Эксперименты второй волны

Каждый эксперимент — конвейер в `configs/`, запускается одной задачей:
`sbatch scripts/slurm_pipeline.sh configs/<конвейер>.yaml`.

| Что | Конвейеры |
|---|---|
| Перенос атак, матрица 10 × 9 на ASVspoof 2019 и тонкая сетка на ITW и ASVspoof 2021 | `pipeline_matrix_*`, `pipeline_fine`, `pipeline_spectra_fix` |
| Согласованность градиентов источника и жертвы | `pipeline_align` |
| Зонды на других энкодерах | `pipeline_probes` |
| Чистое качество на 4000 записей на класс | `pipeline_large` |
| Сила атаки и пороги устойчивости | `pipeline_strength*`, `pipeline_thr_*` |
| Проверки маскировки градиента: SPSA, Square, диагностика градиента, функция потерь по разности логитов, старт от суррогата | `pipeline_blackbox`, `pipeline_square`, `pipeline_nes2net_diag`, `pipeline_margin_control`, `pipeline_warm*` |
| Защиты на входе и адаптивная атака (EOT) | `pipeline_defence*`, `pipeline_eot*` |
| ASVspoof 5, включая состязательные атаки Malafide и Malacopula | `pipeline_asv5*` |
| Перцептивное качество возмущений (PESQ, STOI) | `pipeline_thr_xlsr_linear_perc` |
| Разброс по случайным зёрнам у зондов | `pipeline_seeds_*` |
| Повторный прогон AASIST3 с предыскажением 0,97 и атак, где она источник или жертва | `pipeline_aasist3_fix` |
| Телефонный кодек G.711 на 8 кГц для остальных десяти моделей | `pipeline_g711` |

Два последних конвейера запускаются скриптом `scripts/rerun.sh`: `check` проверяет данные и веса,
`submit` ставит задачи в очередь, `status` показывает готовность, `collect` собирает таблицы.

## Результаты второй волны

`results/wave2/` собирается из каталогов прогонов скриптом `analysis/collect_wave2.py`.
Каждая строка помечена группой и именем прогона (`run_group`, `run`), поэтому таблицы
можно фильтровать по эксперименту.

| Файл | Содержимое |
|---|---|
| `clean.csv` | чистые метрики: EER, AUC, minDCF, Cllr, min-Cllr |
| `sweep.csv` | деградация по искажениям, ΔEER с 95 % ДИ парного бутстрэпа |
| `attack.csv` | атаки: EER, ΔEER с ДИ, доля успеха атаки, фактический SNR |
| `transfer.csv` | перенос атак: источник, жертва, EER, ΔEER, AUC, Cllr |
| `defence.csv` | защиты: доля успеха до и после защиты, цена защиты на чистых данных |
| `alignment.csv` | косинус и знаковая согласованность градиентов по парам моделей |
| `gradcheck.csv` | диагностика градиента: детерминированность, точность линейного прогноза, сводка траекторий PGD |
| `perceptual.csv` | PESQ-WB и STOI атаки и шума той же энергии при разной силе возмущения |
| `asv5_per_attack.csv` | EER на ASVspoof 5 по каждой атаке |
| `encoders.csv` | близость весов энкодеров к публичным XLS-R 300M и wav2vec2-large-lv60 (скрипт `analysis/compare_encoders.py`) |

Строки AASIST3 взяты из повторного прогона (`runs_aasist3fix`). В первом прогоне модель получала
сигнал без предыскажения 0,97, которое применяют её авторы, и её EER на ASVspoof 2019 LA был
0,182 вместо 0,096. Кодек G.711 в первом прогоне работал на 16 кГц, теперь на 8 кГц: условия
`telephony_g711a_8k` и `telephony_g711u_8k`. Скрипт `collect_wave2.py` убирает заменённые строки,
прежние значения остались в теге `v2.1`. Для AASIST3 не повторялись PGD с ограничением по L2-норме
и изменение громкости на 4000 записей на класс, поэтому таких строк в таблицах нет.
Таблицы первой волны (`results/report/`, `results/degradation_grid_ci.csv`) не пересчитывались:
AASIST3 в них без предыскажения, G.711 на 16 кГц.

## Рисунки статьи

Готовые файлы лежат в `figures/article/`: PNG 300 точек на дюйм и PDF с векторной графикой
(рисунок 1 — только PNG).

![Схема эксперимента](figures/article/fig03_design.png)

![Перенос возмущения PGD между детекторами](figures/article/fig13_transfer_matrix.png)

| Рисунок | Содержание | Файл |
|---|---|---|
| 1 | спектрограммы исходного и искажённых сигналов | [fig01_spectrogram](figures/article/fig01_spectrogram.png) |
| 2 | пара детекторов с общим исходным чекпойнтом | [fig02_pair](figures/article/fig02_pair.png) |
| 3 | схема эксперимента и обозначения моделей | [fig03_design](figures/article/fig03_design.png) |
| 4 | ΔEER при розовом шуме и реверберации | [fig04_noise_reverb](figures/article/fig04_noise_reverb.png) |
| 5 | наибольший ΔEER по видам искажений | [fig05_worst_by_type](figures/article/fig05_worst_by_type.png) |
| 6 | наибольший ΔEER по всем искажениям с 95 % ДИ | [fig06_worst_overall](figures/article/fig06_worst_overall.png) |
| 7 | ΔEER после EnCodec при разном битрейте | [fig07_encodec](figures/article/fig07_encodec.png) |
| 8 | синтетические и записанные искажения | [fig08_synthetic_recorded](figures/article/fig08_synthetic_recorded.png) |
| 9 | качество на трёх корпусах | [fig09_dataset_shift](figures/article/fig09_dataset_shift.png) |
| 10 | атака PGD и шум при равном отношении сигнал/шум | [fig10_attack_noise](figures/article/fig10_attack_noise.png) |
| 11 | доля успеха атаки и пороги устойчивости | [fig11_thresholds](figures/article/fig11_thresholds.png) |
| 12 | EER и Cllr на In-the-Wild | [fig12_calibration](figures/article/fig12_calibration.png) |
| 13 | матрица переноса PGD между детекторами | [fig13_transfer_matrix](figures/article/fig13_transfer_matrix.png) |
| 14 | перенос при разной силе возмущения | [fig14_transfer_levels](figures/article/fig14_transfer_levels.png) |
| C1 | состав измерений по моделям и корпусам | [figC1_coverage](figures/article/figC1_coverage.png) |

## Воспроизведение

```
python analysis/verify_stats.py --report results/report
python analysis/verify_wave2.py --results results/wave2
python figures/make_figures.py --results results/report --out figures/out
python figures/make_figures_wave2.py --results results/wave2 --out figures/out/wave2
python figures/make_figures_article.py --results results/wave2 --out figures/article
```

`make_figures_article.py` строит рисунки 2–14 и C1 статьи. Спектрограммы рисунка 1 рассчитаны скриптом
`make_spectrogram.py` (нужны eSpeak NG и ffmpeg), оси и подписи затем оформлены в стиле остальных рисунков.

`verify_wave2.py` пересчитывает по таблицам `results/wave2` оценки, приведённые в статье:

- чистое качество одиннадцати моделей на трёх корпусах и корреляцию порядка моделей между корпусами;
- ухудшение при искажениях, сравнение PGD с шумом при том же номинальном отношении сигнал/шум;
- PESQ и STOI, доли успеха слабой и сильнейшей атаки, пороги устойчивости, проверки маскировки;
- перенос при общем и разном исходном чекпойнте энкодера: медианы, знаковый критерий по источникам,
  регрессию с поправкой на чистый EER жертвы, точный перестановочный критерий по всем разбиениям
  моделей на группы;
- связь переноса с согласованностью градиентов, близость весов энкодеров, разброс по зёрнам;
- A17 и A18 на ASVspoof 5, защиты на входе, адаптивную атаку и поправку Холма для трёх основных проверок.

Трёх контрольных проверок в таблицах нет, и скрипт их не выводит: SPSA и Square Attack на SSL-AASIST
(обработаны 49 и 190 записей из 200, прогоны не завершены) и доля успеха атаки после сохранения
записи с разрядностью 16 бит.

Пересборка `results/wave2` из своих прогонов:
`python analysis/collect_wave2.py --root <каталог с runs*> --out results/wave2` (нужен установленный пакет `adfd`).

## Метрики

EER, ΔEER с 95 % ДИ парного бутстрэпа, AUC, Cllr и min-Cllr, minDCF, доля успеха атаки (ASR),
перенос атак, знаковая согласованность градиентов, PESQ-WB, STOI.
