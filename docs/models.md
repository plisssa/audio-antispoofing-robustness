# Модели

Параметры моделей заданы в `configs/models.yaml`, код подключения — в `src/adfd/models/`. Исходный код
авторов и веса лежат в папке `third_party/`, которая в репозиторий не входит.

| Модель | Имя в командах | Код | Веса |
|---|---|---|---|
| LFCC-LR | `reference` | этот репозиторий | обучается в начале прогона |
| RawNet2 | `rawnet2` | [asvspoof-challenge/2021](https://github.com/asvspoof-challenge/2021), `LA/Baseline-RawNet2` | [pre_trained_DF_RawNet2.zip](https://www.asvspoof.org/asvspoof2021/pre_trained_DF_RawNet2.zip) |
| AASIST | `aasist` | [clovaai/aasist](https://github.com/clovaai/aasist) | там же, `models/weights/AASIST.pth` |
| AASIST (B02) | `aasist_asv5` | [asvspoof-challenge/asvspoof5](https://github.com/asvspoof-challenge/asvspoof5), `Baseline-AASIST` | там же, `models/weights/AASIST/best.pth` |
| SSL-AASIST | `ssl_aasist` | [TakHemlata/SSL_Anti-spoofing](https://github.com/TakHemlata/SSL_Anti-spoofing) | `LA_model.pth` по ссылке авторов |
| XLSR-Mamba | `xlsr_mamba` | [swagshaw/XLSR-Mamba](https://github.com/swagshaw/XLSR-Mamba) | [AustinXiao/XLSR-Mamba-LA](https://huggingface.co/AustinXiao/XLSR-Mamba-LA) |
| Nes2Net-X | `nes2net_v2` | [Liu-Tianchi/Nes2Net_ASVspoof_ITW](https://github.com/Liu-Tianchi/Nes2Net_ASVspoof_ITW) | по ссылке авторов |
| Nes2Net | `nes2net` | [Liu-Tianchi/Nes2Net](https://github.com/Liu-Tianchi/Nes2Net) | [nielsr/nes2net-checkpoints](https://huggingface.co/nielsr/nes2net-checkpoints), файл `WavLM_Nes2Net_X_…` |
| AASIST3 | `aasist3` | [mtuciru/AASIST3](https://github.com/mtuciru/AASIST3) | [MTUCI/AASIST3](https://huggingface.co/MTUCI/AASIST3) |
| Spectra-AASIST3 | `spectra_aasist3` | [lab260/Spectra-AASIST3](https://huggingface.co/lab260/Spectra-AASIST3) | там же |
| Зонд XLS-R | `xlsr_linear` | этот репозиторий | энкодер [XLS-R 300M](https://huggingface.co/facebook/wav2vec2-xls-r-300m), линейный слой обучается в начале прогона |
| Зонд WavLM | `wavlm_linear` | этот репозиторий | энкодер [WavLM-large](https://huggingface.co/microsoft/wavlm-large), линейный слой обучается в начале прогона |

Ещё шесть зондов на HuBERT-large, wav2vec2-large-lv60 и WavLM-base-plus нужны только для проверки переноса:
`hubert_linear`, `hubert_mlp`, `w2v2lv60_linear`, `w2v2lv60_mlp`, `wavlmbase_linear`, `wavlmbase_mlp`.
Окончания `_s2`, `_s3` и `_s4` у зондов XLS-R и WavLM означают обучение с другим начальным значением генератора.
Модели `melspec` и `torch_reference` помогают проверить программу без весов и корпусов.

LFCC-LR и зонды обучаются на 2000 подлинных и 2000 поддельных записях из обучающей части ASVspoof 2019 LA.
Остальные модели используются с опубликованными весами без изменений.

## Подготовка

Скрипты выполняются на узле с доступом в интернет: на вычислительных узлах кластера его нет.

```bash
bash scripts/precache_aasist3.sh
bash scripts/setup_heavy_models.sh
```

Первый скрипт загружает веса AASIST3. Второй ставит пакеты, загружает SSL-AASIST, клонирует XLSR-Mamba
и сообщает, каких весов не хватает. Пути, по которым должны лежать файлы, указаны в `configs/models.yaml`.

Для XLSR-Mamba нужны `mamba-ssm` 1.1.4 и `causal-conv1d` 1.1.3.post1, собранные на узле с видеокартой:

```bash
git clone --branch v1.1.4 https://github.com/state-spaces/mamba third_party/mamba
git clone --branch v1.1.3.post1 https://github.com/Dao-AILab/causal-conv1d third_party/causal-conv1d
sbatch scripts/build_mamba.sh
```

Веса XLSR-Mamba опубликованы в формате safetensors, их нужно сохранить как `xlsr_mamba_LA.pth`:

```python
import safetensors.torch
import torch

torch.save(safetensors.torch.load_file("model.safetensors"), "xlsr_mamba_LA.pth")
```

## Особенности

- LFCC-LR обрабатывает запись целиком. На вход остальных моделей поступают первые 64 600 отсчётов при 16 кГц, более
  короткая запись повторяется. У Nes2Net вход короче, 64 000 отсчётов, и дополняется нулями.
- AASIST3 и Spectra-AASIST3 ожидают сигнал с предыскажением 0,97, как в коде авторов. Программа применяет его сама.
  Без предыскажения EER модели AASIST3 на ASVspoof 2019 LA примерно вдвое больше.
- SSL-AASIST, XLSR-Mamba и Nes2Net-X написаны для fairseq. Здесь энкодер загружается через `transformers`:
  имена весов переводятся в `src/adfd/models/xlsr_hf.py`, число совпавших имён печатается при загрузке.
- `spoof_index` — номер выхода, который соответствует поддельной записи. Если EER больше 0,5, номер указан неверно.
- Энкодер AASIST3 указан по коду чекпойнта: XLSR-53. В статьях авторов назван XLS-R 300M, но веса с ним не совпадают
  (`results/encoders.csv`).

## Проверка

```bash
adfd verify-model --detector aasist3 --manifest data/asvspoof2019_la/eval_large.csv \
    --expected-eer 0.0944 --tolerance 0.015
```

Команда считает EER и сравнивает его с ожидаемым. Ожидаемые значения взяты с площадки
[Speech Anti-Spoofing Arena](https://huggingface.co/spaces/SpeechAntiSpoofingBenchmarks/SpeechAntiSpoofingArena), где те же веса
проверены на полных корпусах. У SSL-AASIST, XLSR-Mamba, Nes2Net-X, Spectra-AASIST3 и AASIST3 расхождение на трёх
корпусах не больше 0,43 процентного пункта.

## Новая модель

Для модели, которая принимает звуковой сигнал, достаточно описать её построение:

```python
@register_detector("my_model")
class MyDetector(RawWaveformTorchDetector):
    name = "my_model"

    def build_model(self, torch):
        from my_package import MyModel

        return MyModel()
```

Класс нужно импортировать в `src/adfd/models/__init__.py`, а в `configs/models.yaml` указать `repo_path`, `checkpoint`,
`spoof_index` и `crop`. Модель должна возвращать два логита на запись. После этого для неё доступны все команды,
включая атаки.
