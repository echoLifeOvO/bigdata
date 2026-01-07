@echo off
chcp 65001 >nul
echo ========================================
echo 大数据项目依赖安装脚本
echo ========================================
echo.

REM 检查 Python 是否安装
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [错误] 未检测到 Python！
    echo 请先安装 Python 3.9 或更高版本
    echo 下载地址: https://www.python.org/downloads/
    pause
    exit /b 1
)

echo [√] 检测到 Python:
python --version
echo.

REM 检查 pip
echo [*] 检查 pip...
python -m pip --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [错误] pip 不可用，尝试修复...
    python -m ensurepip --default-pip
)

echo.
echo ========================================
echo 开始安装依赖包...
echo ========================================
echo.

REM 升级 pip
echo [*] 升级 pip 到最新版本...
python -m pip install --upgrade pip
echo.

REM 安装依赖
echo [*] 正在安装项目依赖，请耐心等待...
python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

if %errorlevel% neq 0 (
    echo.
    echo [错误] 依赖安装失败！
    echo 可能的解决方案：
    echo 1. 检查网络连接
    echo 2. 手动运行: python -m pip install -r requirements.txt
    pause
    exit /b 1
)

echo.
echo ========================================
echo [√] 依赖安装完成！
echo ========================================
echo.
echo 现在可以运行项目了
pause
