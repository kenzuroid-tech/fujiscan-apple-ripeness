# Script untuk membuat ZIP deployment
$ProjectRoot = "D:\Project\apple-ripeness-classification"
$ZipPath = "$ProjectRoot\apple-ripeness-classification-deploy.zip"

# Hapus ZIP lama jika ada
if (Test-Path $ZipPath) {
    Remove-Item $ZipPath
    Write-Host "[*] ZIP lama dihapus"
}

Write-Host "[*] Membuat deployment ZIP..."

# Kompres folder dengan exclusions
$exclude = @(
    "__pycache__",
    ".git",
    ".venv",
    "venv",
    "env",
    ".idea",
    ".vscode",
    "notebooks",
    "data",
    "models",
    "*.pyc",
    "*.pyo",
    "*.zip",
    "*.bat",
    "*.sh",
    "*.md",
    "test_train.py",
    "quick_train.py",
    "cek_segmentasi.py",
    "main.py",
    "create_deployment_zip.py",
    "create_zip.ps1",
    ".gitignore"
)

$items = Get-ChildItem $ProjectRoot -Recurse | Where-Object {
    $path = $_.FullName
    $shouldExclude = $false
    
    foreach ($pattern in $exclude) {
        if ($path -like "*\$pattern*" -or $_.Name -eq $pattern -or $_.Name -like $pattern) {
            $shouldExclude = $true
            break
        }
    }
    
    return -not $shouldExclude
}

Compress-Archive -Path $items -DestinationPath $ZipPath -Force

$size = (Get-Item $ZipPath).Length / 1MB
Write-Host "[✓] ZIP created successfully!"
Write-Host "[✓] File: $ZipPath"
Write-Host "[✓] Size: $([math]::Round($size, 2)) MB"
