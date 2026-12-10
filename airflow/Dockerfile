
FROM apache/airflow:3.3.1

COPY --chown=airflow:root requirements.txt /requirements.txt

RUN pip install --no-cache-dir \
    "apache-airflow==3.3.1" \
    --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-3.3.1/constraints-3.13.txt" \
    -r /requirements.txt
