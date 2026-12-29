FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml ./
COPY sovereign_ai ./sovereign_ai
RUN pip install --no-cache-dir . && useradd --create-home appuser
USER appuser
EXPOSE 8000
CMD ["uvicorn", "sovereign_ai:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
