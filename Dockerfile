FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml requirements.txt ./
COPY ragrouter ./ragrouter
RUN pip install --no-cache-dir -e . && python -m spacy download en_core_web_sm
EXPOSE 8080
CMD ["uvicorn", "ragrouter.serving.app:app", "--host", "0.0.0.0", "--port", "8080"]
