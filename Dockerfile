FROM python:3.11-slim

WORKDIR /workspace/artifact
COPY requirements.lock .
RUN pip install --no-cache-dir -r requirements.lock

COPY . .
RUN pip install --no-cache-dir --no-deps -e .

CMD ["bash", "run_all.sh"]
