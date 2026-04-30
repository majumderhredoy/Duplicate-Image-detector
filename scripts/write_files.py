import os

# Write Dockerfile
with open('Dockerfile', 'w') as f:
    f.write('FROM python:3.12-slim\n')
    f.write('\n')
    f.write('WORKDIR /app\n')
    f.write('\n')
    f.write('RUN apt-get update && apt-get install -y \\\n')
    f.write('    libglib2.0-0 \\\n')
    f.write('    libsm6 \\\n')
    f.write('    libxext6 \\\n')
    f.write('    libxrender-dev \\\n')
    f.write('    libgomp1 \\\n')
    f.write('    && rm -rf /var/lib/apt/lists/*\n')
    f.write('\n')
    f.write('COPY requirements.txt .\n')
    f.write('RUN pip install --no-cache-dir -r requirements.txt\n')
    f.write('\n')
    f.write('COPY . .\n')
    f.write('\n')
    f.write('RUN mkdir -p data/uploads data/models data/sample_images\n')
    f.write('\n')
    f.write('ENV KMP_DUPLICATE_LIB_OK=TRUE\n')
    f.write('ENV PYTHONUNBUFFERED=1\n')
    f.write('\n')
    f.write('EXPOSE 8000\n')
    f.write('\n')
    f.write('CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]\n')

print('Dockerfile written!')

# Write .dockerignore
with open('.dockerignore', 'w') as f:
    f.write('__pycache__\n')
    f.write('*.pyc\n')
    f.write('*.pyo\n')
    f.write('.env\n')
    f.write('data/images.db\n')
    f.write('data/models/faiss.index\n')
    f.write('data/models/faiss_ids.pkl\n')
    f.write('.git\n')
    f.write('.vscode\n')
    f.write('tests/\n')

print('.dockerignore written!')

# Write .env
with open('.env', 'w') as f:
    f.write('KMP_DUPLICATE_LIB_OK=TRUE\n')
    f.write('GDRIVE_MODEL_PATH=\n')
    f.write('API_HOST=0.0.0.0\n')
    f.write('API_PORT=8000\n')
    f.write('DEBUG=True\n')

print('.env written!')
print('All done!')