FROM python:3.11-slim

RUN useradd --create-home --shell /usr/sbin/nologin runner

WORKDIR /runner
COPY simulator.py evaluate.py /runner/
COPY baseline /runner/baseline
COPY tests /runner/tests

RUN chown -R runner:runner /runner

USER runner
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

ENTRYPOINT ["python3", "/runner/evaluate.py"]
