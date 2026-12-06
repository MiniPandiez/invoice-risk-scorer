FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY riskscorer ./riskscorer
COPY train.py .
# The data is synthetic and seeded, so the model can be built into the image.
RUN python train.py && useradd --create-home appuser

USER appuser
EXPOSE 8000
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "riskscorer.api:create_app()"]
