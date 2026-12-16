
FROM public.ecr.aws/lambda/python:3.12

RUN pip install uv

ENV UV_PYTHON=3.12

COPY pyproject.toml uv.lock ./

RUN uv sync --system --no-install-project

COPY model_C=10.bin .
COPY predict.py .
COPY lambda_function.py .

CMD ["lambda_function.lambda_handler"]
