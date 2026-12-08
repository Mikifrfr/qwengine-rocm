@echo off
setlocal
rem qwengine-rocm launcher. Defaults to 127.0.0.1:8092 and NEVER uses :8091
rem (the live llama-server.exe on this box owns :8091 and must stay untouched).
set "ROOT=%~dp0"
set "MODELS=%ROOT%..\models\qwen4_true"
set "PORT=8092"
if defined QWR_PORT set "PORT=%QWR_PORT%"
if "%PORT%"=="8091" (
  echo [qwengine-rocm] refusing port 8091: that port is reserved for the existing llama-server.
  exit /b 3
)

set "SHARD=%MODELS%\RDNA3-WMMA-IQ2"
set "PLE=%MODELS%\UD-IQ2_XXS\Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"
set "DFLASH=%MODELS%\dflash2\dflash2-Qwen4-35B-A3B-Q8_0.gguf"

set "ARGS=--gguf "%SHARD%" --host 127.0.0.1 --port %PORT% --ctx 131072 --prefill-chunk 512 --spec auto --kv q4_0"
if exist "%PLE%" set "ARGS=%ARGS% --ple "%PLE%""
if exist "%DFLASH%" set "ARGS=%ARGS% --dflash "%DFLASH%""

if not exist "%ROOT%build\apps\qwengine-rocm-serve.exe" (
  echo [qwengine-rocm] build\apps\qwengine-rocm-serve.exe not found; run build-local.bat first
  exit /b 2
)
"%ROOT%build\apps\qwengine-rocm-serve.exe" %ARGS%
