FROM python:3.10-slim AS dependencies
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/home/demo
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements-deploy.txt requirements-v2.txt ./
RUN pip install --no-cache-dir -r requirements-v2.txt

FROM dependencies AS runtime
RUN useradd --create-home --uid 10001 demo
COPY --chown=demo:demo src ./src
COPY --chown=demo:demo configs ./configs
COPY --chown=demo:demo dashboard/app_v2.py ./dashboard/app_v2.py
COPY --chown=demo:demo dashboard/data_v2 ./dashboard/data_v2
COPY --chown=demo:demo .streamlit ./.streamlit
RUN mkdir -p /app/mlruns && chown -R demo:demo /app
USER demo
EXPOSE 8501 8000 5000
CMD ["python", "-m", "streamlit", "run", "dashboard/app_v2.py", "--server.address=0.0.0.0"]
