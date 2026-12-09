# Распознавание стульев и рюкзаков

Сервис принимает фотографию JPG или PNG и показывает класс и оценку модели. `model.keras` — модель для обучения. Сервис загружает модель и порядок классов из `model_litert.zip`. Модель обучена на 250 снимках из Open Images. На тесте она распознала 13 из 20 снимков.

## Запуск в VS Code

Открой папку `vision-lab-vscode`. В терминале VS Code на macOS или Linux выполни команды с Python 3.13:

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py
```

В Windows создай окружение через `py -3.13 -m venv .venv`, затем используй `.\.venv\Scripts\python.exe` для установки зависимостей и запуска `app.py`.

В VS Code также можно выбрать интерпретатор из `.venv` командой **Python: Select Interpreter** и нажать **F5**. Страница доступна по адресу [127.0.0.1:8080](http://127.0.0.1:8080).

## Деплой на Render

1. Опубликуй содержимое папки `vision-lab-vscode` в корне репозитория GitHub. Добавь `render.yaml` и `model_litert.zip`. Папка `dataset/` исключена из Git.
2. Открой [панель Render](https://dashboard.render.com/), выбери **New → Blueprint** и подключи репозиторий. Render прочитает `render.yaml` и создаст Python Web Service на тарифе Free.
3. После деплоя открой адрес `onrender.com`, который покажет Render. Загрузи фото и проверь ответ. Проверка готовности сервиса доступна по пути `/health`.

Для ручной настройки через **New → Web Service** используй эти значения:

| Поле | Значение |
| --- | --- |
| Language | Python 3 |
| Instance Type | Free |
| Build Command | `python -m pip install -r requirements.txt` |
| Start Command | `python -m uvicorn app:app --host 0.0.0.0 --port "$PORT" --limit-concurrency 4` |
| Health Check Path | `/health` |

На тарифе Free первый запрос после простоя может занять около минуты. [Ограничения тарифа Free](https://render.com/docs/free).

## Обучение и обновление модели

Установи зависимости для обучения и запусти скрипт. В VS Code для него есть конфигурация **Обучить модель** в разделе **Выполнение и отладка**.

```bash
.venv/bin/python -m pip install -r requirements-training.txt
.venv/bin/python train_flowers.py
.venv/bin/python export_model.py
```

Скрипт читает фотографии из `dataset/train`, подбирает эпоху по `dataset/val` и проверяет точность на `dataset/test`. В каждом разделе есть папки `chair` и `backpack`. Данные об открытых снимках лежат в `dataset/sources.csv`. Добавляй личные фотографии в папки нужных классов. Все кадры одного и того же предмета держи в одной выборке.

Скрипт обучения сохраняет `model.keras` рядом с `app.py`. Скрипт экспорта обновляет `model_litert.zip`. Перезапусти локальное приложение для проверки, затем отправь новый `model_litert.zip` в ветку, подключённую к Render.
