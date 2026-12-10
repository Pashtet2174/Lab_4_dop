FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

ARG MODEL_EXPORT_DIR=exported_model
COPY src/app.py src/project_utils.py /app/
COPY ${MODEL_EXPORT_DIR} /app/exported_model

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
