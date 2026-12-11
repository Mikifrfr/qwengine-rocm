@echo off
rem Portable local build helper.
rem Set QWR_ROCM_SDK to the ROCm SDK root (the directory that contains include\hip).
rem Set QWR_THIRD_PARTY if the third-party trees are not in .\third_party.
setlocal EnableExtensions
cd /d "%~dp0"

if not defined QWR_ROCM_SDK if exist "%~dp0rocm-sdk\lib\llvm\bin\clang.exe" set "QWR_ROCM_SDK=%~dp0rocm-sdk"
if not defined QWR_ROCM_SDK (
  echo [build] set QWR_ROCM_SDK to the ROCm SDK root ^(contains include\hip and lib\llvm\bin\clang++.exe^)
  exit /b 1
)
set "SDK=%QWR_ROCM_SDK%"

if not defined VCVARS set "VCVARS=%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if exist "%VCVARS%" call "%VCVARS%" >nul

if "%1"=="configure" goto configure
if "%1"=="build" goto build
if "%1"=="test" goto test
echo usage: build-local.bat configure ^| build ^| test
exit /b 1

:configure
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DQWR_BUILD_TESTS=ON -DQWR_BUILD_BENCH=ON ^
  -DCMAKE_C_COMPILER="%SDK%\lib\llvm\bin\clang.exe" ^
  -DCMAKE_CXX_COMPILER="%SDK%\lib\llvm\bin\clang++.exe" ^
  -DCMAKE_HIP_COMPILER="%SDK%\lib\llvm\bin\clang++.exe" ^
  -DCMAKE_PREFIX_PATH="%SDK%" -DCMAKE_HIP_ARCHITECTURES=gfx1101
exit /b %errorlevel%

:build
cmake --build build -j 6
exit /b %errorlevel%

:test
set "PATH=%SDK%\bin;%PATH%"
ctest --test-dir build --output-on-failure
exit /b %errorlevel%
