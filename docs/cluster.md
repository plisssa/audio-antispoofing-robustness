# Работа на кластере

Эксперименты рассчитаны на кластер со Slurm и узлами с видеокартами. Скрипты в `scripts/` настроены на cHARISMa НИУ ВШЭ:
папка проекта — `~/adfd-robustness`, проект Slurm — `proj_1912`, окружение Python — `/opt/software/python/envs/pytorch2_4`.
Для другого кластера нужно изменить строки `#SBATCH` и переменную `PYTORCH_ENV`.

## Окружение

```bash
bash scripts/sync_to_cluster.sh
```

Команда выполняется на своём компьютере и копирует код на кластер. Адрес задают переменные `CHARISMA_HOST`
(по умолчанию `charisma` из `~/.ssh/config`) и `CHARISMA_PATH`. Остальные команды выполняются на кластере в папке проекта.

```bash
bash scripts/setup_cluster.sh
source .venv/bin/activate
```

## Данные

На вычислительных узлах нет интернета, поэтому корпуса и веса загружаются на узле входа:

```bash
DOWNLOAD_ASV2021=1 bash scripts/prepare_login.sh
sbatch scripts/slurm_manifests.sh
```

Первая команда загружает ASVspoof 2019 LA, ASVspoof 2021 LA, In-the-Wild, MUSAN, ESC-50, RIRS и веса AASIST3 и EnCodec,
затем составляет списки записей по 800 на класс. Вторая составляет списки по 4000 и 100 записей на класс. Веса остальных
моделей описаны в [models.md](models.md).

Для ASVspoof 5 нужен файл `ASVspoof5.eval.track_1.tsv` из архива протоколов
[jungjee/asvspoof5](https://huggingface.co/datasets/jungjee/asvspoof5). Скрипт загружает архивы по одному и оставляет
только записи подвыборки:

```bash
python scripts/fetch_asvspoof5.py --workspace <папка с протоколом> --project .
```

Список записей — файл CSV со столбцами `file_id`, `path`, `label` (`bona_fide` или `spoof`), `split` (`train` или `eval`),
`dataset`, `source`. Полноту корпуса проверяет команда `verify-dataset`:

```bash
adfd verify-dataset --manifest data/in_the_wild/manifest.csv \
    --expect-total 31779 --expect-bona 19963 --expect-spoof 11816
```

| Корпус | Записей | Подлинных | Поддельных |
|---|---|---|---|
| ASVspoof 2019 LA, оценочная часть | 71 237 | 7 355 | 63 882 |
| ASVspoof 2019 LA, обучающая часть | 25 380 | 2 580 | 22 800 |
| In-the-Wild | 31 779 | 19 963 | 11 816 |

## Запуск

```bash
python scripts/submit_pipeline.py configs/pipelines/spectra.yaml --dry-run
python scripts/submit_pipeline.py configs/pipelines/spectra.yaml
python scripts/submit_pipeline.py configs/pipelines/spectra.yaml --status
```

Первая команда показывает задачи Slurm и недостающие файлы, вторая ставит задачи в очередь, третья показывает, сколько
этапов готово, чем закончилась последняя попытка и какие этапы завершились с ошибкой. После имени файла можно перечислить
отдельные задачи из раздела `jobs`, например `spectra.yaml itw asv21`.

Журналы задач сохраняются в папке `logs/`. Код завершения `0:53` означает, что Slurm не смог открыть файл журнала: папки нет
или она недоступна с вычислительного узла.

Готовый этап отмечается файлом `<папка прогонов>/pipeline/<этап>.done`, внутри этапа результаты записываются по мере
расчёта. Если задача прервана или не уложилась во время, ту же команду можно выполнить снова: расчёт продолжится с места
остановки. Уровни искажений и состав моделей в файле эксперимента при этом менять нельзя.

Отдельную команду `adfd` на узле с видеокартой запускает `slurm_gpu.sh`:

```bash
sbatch scripts/slurm_gpu.sh verify-model --detector aasist --manifest data/reference/native.csv
```

## Таблицы

```bash
python analysis/collect_results.py
```

Скрипт собирает таблицы в `results/` из прогонов, описанных в `configs/pipelines/`, и перечисляет прогоны, которых нет.
Веса энкодеров сравнивает отдельный скрипт, ему нужны загруженные модели:

```bash
python analysis/compare_encoders.py --out results/encoders.csv
```
