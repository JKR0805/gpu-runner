@echo off
rem Runs gpu.py inside WSL, using the current folder as the project.
setlocal
set "GPU_RUNNER=%~dp0gpu.py"
set "WSLENV=GPU_RUNNER/p:%WSLENV%"
wsl.exe -d Ubuntu-24.04 --cd "%CD%" --exec sh -c "exec python3 \"$GPU_RUNNER\" \"$@\"" gpu %*
