FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN python -m pip install --no-cache-dir .

EXPOSE 8501
CMD ["python", "-m", "streamlit", "run", "src/f1_strategy/app/main.py", "--server.address=0.0.0.0", "--server.port=8501"]

