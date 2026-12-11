@echo off
setlocal
set "FF="
for /f "delims=" %%i in ('where ffmpeg 2^>nul') do if not defined FF set "FF=%%i"
if not defined FF if exist "D:\software\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe" set "FF=D:\software\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe"
if not defined FF if exist "%~dp0tools\ffmpeg\bin\ffmpeg.exe" set "FF=%~dp0tools\ffmpeg\bin\ffmpeg.exe"
if not defined FF (
  echo Khong tim thay ffmpeg.
  pause
  exit /b 1
)
if "%~1"=="" (
  echo Keo tha mot hoac nhieu file video vao file nay de doi sang 1080p.
  pause
  exit /b
)
:loop
if "%~1"=="" goto done
echo === Dang doi: %~nx1
"%FF%" -hide_banner -y -i "%~1" -vf scale=1920:-2 -c:v h264_nvenc -preset p5 -cq 21 -c:a aac -b:a 128k "%~dpn1_1080p.mp4"
if errorlevel 1 (
  echo GPU khong doi duoc, chuyen sang CPU...
  "%FF%" -hide_banner -y -i "%~1" -vf scale=1920:-2 -c:v libx264 -preset fast -crf 20 -c:a aac -b:a 128k "%~dpn1_1080p.mp4"
)
echo Da luu: %~dpn1_1080p.mp4
shift
goto loop
:done
echo Xong.
pause
