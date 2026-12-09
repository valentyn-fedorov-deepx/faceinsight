<#
  FaceInsight - встановлення на Windows 10/11 одним запуском (правою кнопкою -> «Виконати в PowerShell»):
      powershell -ExecutionPolicy Bypass -File install.ps1
  Усе ставиться в теку програми, системних налаштувань скрипт не змінює:
    1. віртуальне середовище Python 3.11 (.venv), якщо його ще немає;
    2. залежності, а за наявності відеокарти NVIDIA - ще й бібліотеки CUDA для мови;
    3. модель облич MediaPipe (3.7 МБ); модель мови завантажиться сама при першому запуску;
    4. ярлики «FaceInsight» на робочому столі й у меню «Пуск».
  -ShortcutsOnly - лише ярлики (коли все інше вже стоїть).
#>
param([switch]$ShortcutsOnly)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$venv = Join-Path $root '.venv'
$python = Join-Path $venv 'Scripts\python.exe'
$pythonw = Join-Path $venv 'Scripts\pythonw.exe'

if (-not $ShortcutsOnly) {
  if (-not (Test-Path $python)) {
    if (Get-Command py -ErrorAction SilentlyContinue) { & py -3.11 -m venv $venv } else { & python -m venv $venv }
    if (-not (Test-Path $python)) { throw 'Потрібен Python 3.11: https://www.python.org/downloads/' }
  }
  & $python -m pip install --upgrade pip
  & $python -m pip install -r (Join-Path $root 'requirements.txt')
  if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    & $python -m pip install -r (Join-Path $root 'requirements-gpu.txt')
  }
  $model = Join-Path $root 'app\faceinsight\models\face_landmarker.task'
  if (-not (Test-Path $model)) {
    New-Item -ItemType Directory -Force (Split-Path $model) | Out-Null
    Invoke-WebRequest -OutFile $model -Uri 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task'
  }
}

$shell = New-Object -ComObject WScript.Shell
foreach ($folder in @([Environment]::GetFolderPath('Desktop'), [Environment]::GetFolderPath('Programs'))) {
  $link = $shell.CreateShortcut((Join-Path $folder 'FaceInsight.lnk'))
  $link.TargetPath = $pythonw
  $link.Arguments = '"' + (Join-Path $root 'app\launch.py') + '"'
  $link.WorkingDirectory = $root
  $link.IconLocation = (Join-Path $root 'app\faceinsight\assets\faceinsight.ico') + ',0'
  $link.Description = 'FaceInsight - аналіз облич на відео: камера, дзвінок, запис'
  $link.Save()
}
Write-Host 'Готово: ярлик FaceInsight на робочому столі й у меню «Пуск».'
