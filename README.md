# Практика 2 · PandaPickCube

Робот Panda учится переносить куб к цели в симуляторе MuJoCo Playground. После 200 итераций базовая политика выполнила задачу в 0 из 10 попыток. Продолжение до 500 итераций дало **7 успешных переносов из 10** на тех же стартовых состояниях. Куб поднялся во всех десяти эпизодах.

[Отчёт с разбором экспериментов](REPORT.md) · [Таблица](results/summary.csv) · [60 эпизодов](results/episodes.csv) · [Лучшие веса](logs/baseline_500/model_499.pt)

![Конечное расстояние между кубом и целью по эпизодам](results/distance.png)

## Результаты

В основной серии пять конфигураций с коротким бюджетом. Последняя строка показывает отдельное дообучение базы. SR — число успешных доставок из десяти при пороге 5 см.

| Имя запуска | Изменение | Итерации | SR | Средняя ошибка |
|---|---|---:|---:|---:|
| baseline_short | Базовая политика | 200 | 0/10 | 36,80 см |
| scale_100 | Вдвое меньше итераций | 100 | 0/10 | 36,83 см |
| box_target_retry | box_target = 40 | 200 | 0/10 | 36,41 см |
| qpos_strong | robot_target_qpos = 30 | 200 | 0/10 | 36,80 см |
| gripper_box_8 | gripper_box = 8 | 200 | 0/10 | 34,08 см |
| baseline_500 | Ещё 300 итераций от baseline_short | 500 | 7/10 | 4,28 см |

## Проверка результатов без GPU

Из корня проекта в окружении Python 3.10+ выполните

```bash
python -m pip install tensorboard pillow
python analyze.py
python charts.py
python verify.py
```

Первый скрипт собирает CSV из журналов и JSON. Второй строит графики с шрифтом DejaVu Sans. Для проверки уже собранного проекта достаточно `python verify.py` без сторонних библиотек.

## Запуск в Colab или Linux с NVIDIA GPU

В Colab выберите T4 и распакуйте ZIP в /content. Откройте [ноутбук практики](practice2.ipynb). Для локального запуска создайте окружение Python 3.10 с CUDA 12 и выполните команды ниже из папки проекта. Зависимости взяты из [учебного ноутбука](train.ipynb).

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python evaluate_run.py baseline_500
```

Для видео первого эпизода добавьте флаг `--video`. Чтобы проверить другую модель, подставьте имя из таблицы. Скрипт выбирает последние веса по номеру, использует seed 42–51 и записывает результат в `evaluations/<имя>/model_N/inference.json`. Исходные замеры лежат отдельно в `experiments/<имя>/inference.json`. При первоначальном запуске в Colab не хватило imageio для видео. Метрики всех эпизодов сохранились.

## Повторное обучение

Каждая команда запускает один опыт. Для независимого повторения всей серии выполните из корня проекта

```bash
python train.py baseline_short
python train.py scale_100
python train.py box_target_retry
python train.py qpos_strong
python train.py gripper_box_8
python train.py baseline_500
python evaluate_run.py baseline_500 --root replay
```

Рабочая папка по умолчанию — `replay/`. Для другой папки укажите `--out` при обучении и `--root` при оценке. Продолжение baseline_500 загружает `logs/baseline_short/model_199.pt` из рабочей папки. Каждая политика имеет собственный каталог. Готовые модели и журналы в `logs/` остаются доступны для оценки. Для просмотра кривых выполните `tensorboard --logdir logs`.

## Состав проекта

- [train.py](train.py) выбирает конфигурацию из [experiments](experiments). В каждой папке лежат параметры запуска и результаты проверки.
- [logs](logs) содержит шесть моделей, конфигурации PPO и оригинальные события TensorBoard.
- [inference.py](inference.py), [config.py](config.py) и [device_utils.py](device_utils.py) реализуют загрузку политики, настройку среды и критерии успеха.
- [results](results) содержит таблицы, графики и [1186 измерений награды](results/rewards.csv). [Файл SHA256SUMS](SHA256SUMS) позволяет проверить целостность исходных данных и весов.
- [Первоначальный скрипт Colab](experiments/evaluate_colab_original.py) сохранён для сверки. Команда `evaluate_run.py` использует относительные пути и отдельную папку результатов.

Исходные материалы взяты из [учебного репозитория](https://github.com/novikov-denis/ap-physicalai-1) и его [train.ipynb](train.ipynb). Варианты обучения адаптированы из встроенной ячейки. Скрипт короткой базы восстановлен по настройкам запуска и исходному ноутбуку. Для него в архиве есть события TensorBoard и выдержка финального вывода Colab. Имена промежуточных каталогов в исходных журналах относятся к Colab.


## Окружение

Обучение и оценка выполнены в Colab на Tesla T4. Для проверки проекта подходит Python 3.10 или новее. Версии пакетов GPU зафиксированы в [requirements.txt](requirements.txt).
