#!/usr/bin/env python3
import os
import zipfile

project = 'd:\\Project\\apple-ripeness-classification'
zip_path = os.path.join(project, 'apple-ripeness-classification-deploy.zip')

# Remove old zip
if os.path.exists(zip_path):
    os.remove(zip_path)

exclude = {'.git', '__pycache__', '.venv', 'venv', 'env', '.idea', '.vscode', 'notebooks', 'data', 'models', '.gitignore', 'create_zip.ps1', 'create_deployment_zip.py', 'main.py', 'cek_segmentasi.py', 'quick_train.py', 'test_train.py', 'make_zip.py'}

with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
    for root, dirs, files in os.walk(project):
        dirs[:] = [d for d in dirs if d not in exclude]
        for f in files:
            if f.endswith(('.pyc', '.pyo', '.zip', '.bat', '.sh', '.md')) or f in exclude:
                continue
            file_path = os.path.join(root, f)
            arc_path = os.path.relpath(file_path, project).replace(os.sep, '/')
            zf.write(file_path, arc_path)

size = os.path.getsize(zip_path) / (1024*1024)
print('[OK] ZIP created: ' + zip_path)
print('[OK] Size: {:.2f} MB'.format(size))
