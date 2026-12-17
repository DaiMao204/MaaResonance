@echo off
setlocal
rem Called from the repository root. Keep compiler intermediates out of plugins.
if not defined MAA_PLUGIN_BUILD exit /b 1
if /i "%VSCMD_ARG_TGT_ARCH%"=="x64" goto compile
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto missing
for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS_PATH=%%i"
if not defined VS_PATH goto missing
call "%VS_PATH%\VC\Auxiliary\Build\vcvars64.bat" || exit /b 1
:compile
cl /nologo /utf-8 /std:c++17 /EHsc /W4 /O2 /MD /LD /I deps\include tools\reco_cache.cpp deps\lib\MaaFramework.lib /Fo"%MAA_PLUGIN_BUILD%\reco_cache.obj" /Fe"%MAA_PLUGIN_BUILD%\MaaResonanceCache.dll"
exit /b %errorlevel%
:missing
echo Building the recognition cache plugin requires Visual Studio C++ x64 Build Tools. 1>&2
exit /b 1
