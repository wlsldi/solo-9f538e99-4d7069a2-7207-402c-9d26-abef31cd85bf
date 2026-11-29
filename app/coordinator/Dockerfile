FROM python:3.12-slim
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV SHARD_A_URL=http://shard-a:5000 SHARD_B_URL=http://shard-b:5000 PORT=5000
EXPOSE 5000
CMD ["python", "app.py"]
