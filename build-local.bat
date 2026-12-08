@echo off
rem Developer build for this machine (Gate G0/G1). Mirrors blueprint §5.6.
setlocal
set "SDK=C:\Users\brawl\llm\rocm-venv\Lib\site-packages\_rocm_sdk_devel"
set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
call "%VCVARS%" >nul
if errorlevel 1 exit /b 1
cd /d "%~dp0"

if "%1"=="configure" goto configure
if "%1"=="build" goto build
if "%1"=="test" goto test

:configure
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DQWR_BUILD_TESTS=ON -DQWR_BUILD_BENCH=ON ^
  -DCMAKE_C_COMPILER="%SDK%\lib\llvm\bin\clang.exe" ^
  -DCMAKE_CXX_COMPILER="%SDK%\lib\llvm\bin\clang++.exe" ^
  -DCMAKE_HIP_COMPILER="%SDK%\lib\llvm\bin\clang++.exe" ^
  -DCMAKE_PREFIX_PATH="%SDK%" -DCMAKE_HIP_ARCHITECTURES=gfx1101
exit /b %errorlevel%

:build
cmake --build build %2 %3 %4 %5 %6 -j 6
exit /b %errorlevel%

:test
set "PATH=%SDK%\bin;%PATH%"
ctest --test-dir build --output-on-failure
exit /b %errorlevel%
