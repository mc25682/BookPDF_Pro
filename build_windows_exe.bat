@echo off
chcp 65001 >nul
setlocal

echo ==================================================
echo   BookPDF Pro Windows EXE 一键打包脚本
echo ==================================================
echo.

where py >nul 2>&1
if %errorlevel%==0 (
    set "PY_CMD=py -3.12"
    py -3.12 --version >nul 2>&1
    if errorlevel 1 set "PY_CMD=py -3"
) else (
    set "PY_CMD=python"
)

echo [1/4] 检查 Python 环境...
%PY_CMD% --version
if errorlevel 1 (
    echo [错误] 未检测到 Python，请先安装 64 位 Python 3.12（安装时勾选 Add Python to PATH）。
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [2/4] 创建虚拟环境 .venv ...
    %PY_CMD% -m venv .venv
    if errorlevel 1 (
        echo [错误] 创建虚拟环境失败。
        pause
        exit /b 1
    )
)

call .venv\Scripts\activate.bat

echo [3/4] 安装运行依赖与 PyInstaller...
python -m pip install --upgrade pip
python -m pip install -r requirements.txt pyinstaller
if errorlevel 1 (
    echo [错误] 依赖安装失败，请检查网络连接或配置国内镜像源。
    pause
    exit /b 1
)

echo [4/4] 开始打包 BookPDF.exe ...
pyinstaller --clean --noconfirm BookPDF.spec
if errorlevel 1 (
    echo [错误] PyInstaller 打包失败。
    pause
    exit /b 1
)

echo.
echo ==================================================
echo   打包成功！输出目录：dist\BookPDF\BookPDF.exe
echo   可将整个 dist\BookPDF 文件夹拷贝到任意 Windows 电脑双击运行。
echo ==================================================
explorer "dist\BookPDF"
pause
