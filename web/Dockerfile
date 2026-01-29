# Lightweight Dockerfile for LantBot Web App
FROM python:3.11-slim

WORKDIR /app

# Install only web app dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy web app files
COPY app.py .
COPY templates/ templates/
COPY static/ static/

# Copy config from scripts folder
COPY config.py .

# Expose port
EXPOSE 8080

# Run with gunicorn
CMD ["gunicorn", "app:app", "--bind", "0.0.0.0:8080", "--workers", "1", "--timeout", "120"]
