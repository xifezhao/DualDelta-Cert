FROM python:3.11-slim

WORKDIR /workspace/artifact
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN pip install --no-cache-dir -e .

CMD ["bash", "run_all.sh"]
