FROM python:3.12-slim
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV PARAM_DIR=/srv/params STATE_DIR=/srv/state SHARD_INDEX=0 WEIGHT_SET=uniform PORT=5000
EXPOSE 5000
CMD ["python", "app.py"]
