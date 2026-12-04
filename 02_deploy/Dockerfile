FROM python:3.14-slim

RUN pip install pipenv

WORKDIR /app

COPY ["Pipfile", "Pipfile.lock", "./"]

# install dependencies
RUN pipenv install --system --deploy


COPY ["predict.py", "model_C=10.bin", "app.py", "./"]

EXPOSE 9696

ENTRYPOINT ["gunicorn", "--bind=0.0.0.0:9696", "app:app"]
