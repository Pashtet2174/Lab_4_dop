# Дополнительное задание MLOps. Вариант 15

## Запуск в терминале VS Code на Windows

Открой папку проекта в VS Code. В меню **Терминал → Создать терминал** выбери PowerShell. Запусти Docker Desktop в режиме Linux containers, затем проверь подключение.

```powershell
docker info --format '{{.OSType}}'
docker compose version
Get-Item .\compose.extra.yaml
```

Первая команда должна вывести `linux`. Для учебного прогона отдельное виртуальное окружение Windows не требуется. Python и зависимости установятся при сборке Docker-образов.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\run-extra.ps1
```

Скрипт запускает MLflow, выполняет шесть экспериментов, регистрирует две модели с минимальной MAE на валидации и назначает лучшей alias `champion`. Затем он фиксирует состояние Registry и SHA-256 скачанного артефакта, пересоздаёт контейнер MLflow и повторяет проверку. После экспорта и оценки модели скрипт собирает API, ждёт `healthy`, проверяет предсказания, отправляет партии для анализа дрейфа, измеряет нагрузку и сохраняет журнал. При ошибке обязательной проверки скрипт завершается с ошибкой.

Для повторной демонстрации с текущим `champion` используй параметр `-SkipTraining`. Для изменения объёма теста используй `-Requests`, который задаёт количество запросов **на каждый режим параллельности**.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\run-extra.ps1 -SkipTraining
```

## Адреса и результаты

| Сервис | Из PowerShell или браузера Windows | Из контейнера `trainer` |
|---|---|---|
| MLflow | [127.0.0.1:5001](http://127.0.0.1:5001) | `http://mlflow:5000` |
| API | [127.0.0.1:8001/docs](http://127.0.0.1:8001/docs) | `http://api:8000` |

| Пункт | Файлы в `outputs/extra` и что показать |
|---|---|
| 1. MLflow и том | `compose_check.json` содержит разные ID контейнеров. В `mlflow-before.json` и `mlflow-after.json` совпадают идентификаторы запусков, версия `champion` и SHA-256 артефакта. В UI открой список запусков и артефакт `validation_predictions.csv`. |
| 2. Обучение в Compose | В `training.json` шесть экспериментов с MAE на валидации и две версии Registry. Сервис `trainer` запускается командой `docker compose run --rm` и завершается после выполнения задания. |
| 3. Проверка API | `compose-status.txt` показывает состояние `healthy`, а `api_check.json` — ответы HTTP 200 и 422 и предсказания. |
| 4. SHA-256 | `exported_model/metadata.json` содержит хеш `model.pkl`. API сверяет его перед десериализацией. |
| 5. Нагрузка | `load_test.json` содержит измерения при параллельности 1 и 8. По умолчанию по 200 запросов, три объекта в запросе. Сохраняются p50, p95, максимум, пропускная способность, число ошибок и их типы. |
| 6. Аудит | `api_audit.log` содержит JSON-события `prediction`. Успешные события содержат поля X1–X8 и прогноз. Для ошибок сохраняются идентификатор запроса, время, версия, статус и длительность. |
| 7. Дрейф | `drift.png` и `drift_distributions.csv` сравнивают распределения по всем восьми признакам. В `drift.json` указаны размеры партий, TV и идентификаторы запросов для сопоставления с журналом. |
| Краткий отчёт | Открой `report.md` в предпросмотре VS Code с помощью **Ctrl+Shift+V**. Скрипт подставляет измеренные значения текущего прогона. |

В отчёте о дрейфе сначала сравниваются 460 обучающих строк и 154 отложенных объекта, отправленных в API. Во второй партии отправляются 45 отложенных объектов с `X6 = 2`. Такой отбор моделирует изменение распределения ориентации зданий. Для оценки распределений используются признаки X1–X8.

## Команды для демонстрации

```powershell
docker compose -f compose.extra.yaml ps
docker volume inspect mlops-var15-extra_mlflow_data
Invoke-RestMethod http://127.0.0.1:8001/health
$actualHash = (Get-FileHash .\outputs\extra\exported_model\model.pkl -Algorithm SHA256).Hash
$expectedHash = (Get-Content .\outputs\extra\exported_model\metadata.json -Raw | ConvertFrom-Json).model_sha256
$actualHash -eq $expectedHash
Get-Content .\outputs\extra\api_audit.log | Select-String '"status":422' | Select-Object -First 1
Get-Content .\outputs\extra\api_audit.log | Select-String '"status":200' | Select-Object -First 1
Get-Content .\outputs\extra\load_test.json -Raw
```

Для отчёта сделай скриншоты списка экспериментов и alias `champion` в MLflow, вывода проверки API и SHA-256 в терминале и графика `drift.png`. После завершения демонстрации останови сервисы. Команда сохраняет том SQLite и артефактов.

```powershell
docker compose -f compose.extra.yaml down
```
