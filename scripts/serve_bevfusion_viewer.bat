@echo off
setlocal
where.exe node.exe >nul 2>&1
if errorlevel 1 (
    echo Node.js 18 or later is required on the Windows PATH. >&2
    exit /b 1
)
node.exe "%~dp0..\tools\serve_bevfusion_viewer.js" %*
exit /b %ERRORLEVEL%
