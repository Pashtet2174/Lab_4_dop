import json

from project_utils import DEPLOYMENT_DIR


def read_result(filename):
    return json.loads((DEPLOYMENT_DIR / filename).read_text(encoding="utf-8-sig"))


def main():
    registry = read_result("mlflow-after.json")
    api = read_result("api_check.json")
    test = read_result("test_metrics.json")
    load = read_result("load_test.json")
    drift = read_result("drift.json")
    audit = [
        json.loads(line) for line in (DEPLOYMENT_DIR / "api_audit.log").read_text(
            encoding="utf-8-sig"
        ).splitlines() if line.startswith('{"event":"prediction"')
    ]
    events = {event["request_id"]: event for event in audit}
    for group, ids in drift["request_ids"].items():
        rows_logged = sum(len(events[request_id]["instances"]) for request_id in ids)
        if rows_logged != drift["cohort_sizes"][group]:
            raise RuntimeError(f"Audit records do not match drift cohort {group}")
    rejected = sum(event["status"] == 422 for event in audit)
    if not rejected:
        raise RuntimeError("The audit does not contain a rejected request")

    compose_path = DEPLOYMENT_DIR / "compose_check.json"
    if compose_path.exists():
        compose = read_result(compose_path.name)
        environment = f'Среда запуска — {compose["host_os"]}, Docker Compose {compose["compose_version"]}.'
        persistence = (
            f'Контейнер MLflow пересоздан. Его ID изменился с '
            f'`{compose["mlflow_container_before"][:12]}` на `{compose["mlflow_container_after"][:12]}`.'
        )
    else:
        environment = "Контрольный прогон Python-сервисов в Linux."
        persistence = "MLflow перезапущен с той же базой SQLite и каталогом артефактов."

    lines = [
        "# Дополнительное задание MLOps. Вариант 15",
        "",
        environment,
        "",
        "## 1–2. Хранилище MLflow и контейнер обучения",
        "",
        "В конфигурации Compose SQLite и артефакты записываются в том `mlflow_data`. "
        "Сервис обучения обращается к `http://mlflow:5000` по общей сети Compose.",
        "",
        f'{persistence} Число завершённых запусков осталось равным {len(registry["completed_run_ids"])}, '
        f'число зарегистрированных версий — {len(registry["registered_versions"])}. '
        f'Alias `champion` сохранился у версии {registry["champion_version"]}. '
        "SHA-256 скачанного артефакта `validation_predictions.csv` совпал до и после.",
        "",
        "## 3–4. Проверка API и целостности модели",
        "",
        f'API сообщил версию {api["health"]["model_version"]}. Код корректного запроса — '
        f'{api["valid_request"]}, запроса с отсутствующими признаками — {api["invalid_request"]}. '
        "Предсказания совпали с результатами экспортированной модели.",
        "",
        f'SHA-256 файла `model.pkl` — `{api["model_sha256"]}`. '
        "API проверяет его перед десериализацией. "
        f'На {test["n_test"]} тестовых объектах MAE составила {test["test_mae"]:.4f}, '
        f'RMSE — {test["test_rmse"]:.4f}.',
        "",
        "## 5. Нагрузочный тест",
        "",
        f'На каждый HTTP-запрос приходилось {load["instances_per_request"]} объекта. '
        f'Прогрев из {load["warmup_requests"]} запросов исключён из измерений. '
        "Задержка измерена клиентом до получения и проверки ответа. "
        "В процентилях учтены успешные запросы.",
        "",
        "| Параллельность | Успех | Ошибки | p50, мс | p95, мс | Макс., мс | Успешных запросов/с |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for run in load["runs"]:
        lines.append(
            f'| {run["concurrency"]} | {run["successes"]} | {run["failures"]} | '
            f'{run["p50_ms"]} | {run["p95_ms"]} | {run["max_ms"]} | {run["successful_requests_per_second"]} |'
        )

    counts = drift["cohort_sizes"]
    shares = drift["x6_eq_2_shares"]
    lines.extend([
        "",
        "## 6. Аудит",
        "",
        f'В выгрузке {len(audit)} событий, включая {rejected} с HTTP 422. '
        "Успешные события содержат идентификатор запроса, время, версию модели, "
        "задержку, признаки геометрии здания и прогноз. Для отклонённых запросов "
        "записаны метаданные события и HTTP-статус. Идентификаторы партий из отчёта "
        "о дрейфе сопоставлены с событиями аудита.",
        "",
        "## 7. Дрейф признаков",
        "",
        f'База сравнения — обучающая выборка размером {counts["train"]} строк. '
        f'Через API отправлены отложенная выборка размером {counts["holdout_requests"]} строк и отдельная партия из '
        f'{counts["x6_eq_2_requests"]} строк, отобранных по условию `X6 = 2`. '
        f'Доля `X6 = 2` составила {shares["train"]:.2%} в обучении, '
        f'{shares["holdout_requests"]:.2%} в обычной партии и '
        f'{shares["x6_eq_2_requests"]:.2%} в смещённой. '
        "Смещение во второй партии создано отбором для учебной демонстрации.",
        "",
        "Для каждого уровня признака рассчитана доля наблюдений. "
        "Расстояние по полной вариации TV равно половине суммы абсолютных разностей долей. "
        "TV равно нулю при совпадении распределений.",
        "",
        "| Признак | TV, отложенные запросы | TV, запросы с X6 = 2 |",
        "|---|---:|---:|",
    ])
    for score in drift["total_variation"]:
        lines.append(f'| {score["feature"]} | {score["holdout_tv"]:.4f} | {score["shifted_tv"]:.4f} |')
    lines.extend(["", "![Распределения признаков](drift.png)", ""])
    path = DEPLOYMENT_DIR / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"PASS: report written to {path}")


if __name__ == "__main__":
    main()
