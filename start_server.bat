@echo off
rem Запуск сервісу FaceInsight у WSL. Вікно лишається відкритим - сервіс працює, поки воно відкрите.
title FaceInsight server
echo Запускаю FaceInsight на http://127.0.0.1:8750 ...
wsl -d face -u root -e bash -c "source /opt/miniforge/etc/profile.d/conda.sh && conda activate hravatar && cd /mnt/g/faceinsight/server && python faceinsight_server.py"
pause
