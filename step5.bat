@echo off
setlocal enabledelayedexpansion

REM ============================================================================
REM Step 5: Face Detection + Landmarks + ArcFace Alignment + Biometric Recognition
REM With systemd autostart support for Yocto Linux
REM ============================================================================

REM Service configuration
set SERVICE_NAME=face-recognition
set SERVICE_FILE=/etc/systemd/system/%SERVICE_NAME%.service
set WORK_DIR=/data/face_recognition
set FLAG_FILE=%WORK_DIR%/.autostart_enabled
set LOG_DIR=%WORK_DIR%/logs
set QNN_ENV_FILE=/etc/qnn-env.conf
set WRAPPER_SCRIPT=%WORK_DIR%/run_ai_wrapper.sh
set SETUP_GROUPS_SCRIPT=%WORK_DIR%/setup_groups.sh
set GROUPS_SERVICE_NAME=setup-hw-groups
set GROUPS_SERVICE_FILE=/etc/systemd/system/%GROUPS_SERVICE_NAME%.service
set SERVICE_DIR=service

:menu
cls
echo === Step 5: Face Detection + Landmarks + ArcFace Biometric ===
echo.
echo Architecture:
echo   Pipeline A: Display (split-view) + H.264 distribution
echo   Pipeline B: ML Inference (face detection on HTP)
echo   Pipeline C: GPU Crop+Undistort + HRNet Landmarks + ArcFace Align
echo   Pipeline D: ArcFace Biometric (embedding + matching)
echo.
echo HRNet wrapper: NPU landmark inference (29 points)
echo ArcFace wrapper: NPU biometric embedding (512-dim)
echo.
echo Options:
echo   1. Full setup: Push all + compile wrappers + run (with ADB preview)
echo   2. Run only (with ADB preview)
echo   3. Pull Faces folder
echo   4. Clear Faces folder only
echo   5. Push Anchors only (LEGACY - use 5a for new system)
echo   6. Compile wrappers + push config (HRNet + ArcFace)
echo   7. Push models only (stops running script)
echo   8. Pull FOR_QUANTIZATION only
echo   9. Clear FOR_QUANTIZATION only
echo.
echo  --- Biometric Pool System ---
echo  5a. Push BiometricData (new anchor database)
echo  5b. Pull BiometricData (backup pools + queues)
echo.
echo  --- Autonomous Mode ---
echo  10. Enable autonomous mode (run in background, autostart ON)
echo  11. Disable autonomous mode (stop script, autostart OFF)
echo  12. Show service status ^& recent logs
echo.
echo  --- SwitchBot Lock Ultra ---
echo  14. Push SwitchBot Lock module
echo  15. SwitchBot Lock menu (debug)
echo.
echo  13. Exit
echo.
set /p choice="Select option (1-15, 5a, 5b): "

REM Trim any whitespace from choice
set "choice=%choice: =%"

REM Debug: show what was selected
echo.
echo DEBUG: Selected option [%choice%]

if "%choice%"=="1" goto full_setup
if "%choice%"=="2" goto run_only
if "%choice%"=="3" goto pull_faces
if "%choice%"=="4" goto clear_faces
if "%choice%"=="5" goto push_anchors
if "%choice%"=="5a" goto push_biometric_data
if "%choice%"=="5b" goto pull_biometric_data
if "%choice%"=="6" goto compile_wrapper
if "%choice%"=="7" goto push_models
if "%choice%"=="8" goto pull_calibration
if "%choice%"=="9" goto clear_calibration
if "%choice%"=="10" goto enable_autonomous
if "%choice%"=="11" goto disable_autonomous
if "%choice%"=="12" goto show_status
if "%choice%"=="13" goto end
if "%choice%"=="14" goto push_switchbot
if "%choice%"=="15" goto switchbot_menu
goto menu

REM ============================================================================
REM Helper: Stop service and disable autostart
REM ============================================================================
:stop_service_helper
echo.
echo [SERVICE] Stopping all instances...
REM 1. Remove flag first (prevents systemd restart loop)
adb shell "rm -f %FLAG_FILE%"
REM 2. Stop systemd service (if running)
adb shell "systemctl stop %SERVICE_NAME% 2>/dev/null || true"
REM 3. Send SIGTERM to ANY step5.py process (including manual ones)
adb shell "pkill -TERM -f 'python3.*step5.py' 2>/dev/null || true"
REM 4. Wait for graceful shutdown
echo [SERVICE] Waiting for graceful shutdown (3s)...
adb shell "sleep 3"
REM 5. Verify and force kill if needed (using ps|grep to avoid pgrep self-match)
adb shell "if [ $(ps aux | grep 'python3.*step5.py' | grep -v grep | wc -l) -gt 0 ]; then echo '[SERVICE] Force killing remaining...' && pkill -KILL -f 'python3.*step5.py'; else echo '[SERVICE] All instances stopped.'; fi"
goto :eof

REM ============================================================================
REM Helper: Install systemd service (if not exists or masked)
REM ============================================================================
:install_service_helper
echo.
echo [SERVICE] Installing systemd service from %SERVICE_DIR%\ folder...

REM Validate service folder exists with all required files
if not exist "%SERVICE_DIR%\face-recognition.service" (
    echo [ERROR] %SERVICE_DIR%\face-recognition.service not found!
    echo [ERROR] Ensure the service\ folder exists with all required files.
    goto :eof
)
if not exist "%SERVICE_DIR%\qnn-env.conf" (
    echo [ERROR] %SERVICE_DIR%\qnn-env.conf not found!
    goto :eof
)
if not exist "%SERVICE_DIR%\run_ai_wrapper.sh" (
    echo [ERROR] %SERVICE_DIR%\run_ai_wrapper.sh not found!
    goto :eof
)
if not exist "%SERVICE_DIR%\setup_groups.sh" (
    echo [ERROR] %SERVICE_DIR%\setup_groups.sh not found!
    goto :eof
)
if not exist "%SERVICE_DIR%\setup-hw-groups.service" (
    echo [ERROR] %SERVICE_DIR%\setup-hw-groups.service not found!
    goto :eof
)

REM Clean previous installation
echo [SERVICE] Cleaning up previous installation...
adb shell "systemctl stop %SERVICE_NAME% 2>/dev/null || true"
adb shell "systemctl disable %SERVICE_NAME% 2>/dev/null || true"
adb shell "systemctl unmask %SERVICE_NAME% 2>/dev/null || true"
adb shell "rm -f %SERVICE_FILE%"
adb shell "rm -f %QNN_ENV_FILE%"
adb shell "rm -f %WRAPPER_SCRIPT%"
adb shell "rm -f %SETUP_GROUPS_SCRIPT%"
adb shell "systemctl disable %GROUPS_SERVICE_NAME% 2>/dev/null || true"
adb shell "rm -f %GROUPS_SERVICE_FILE%"
adb shell "systemctl daemon-reload"

REM Push QNN environment file
echo [SERVICE] Pushing QNN environment config...
adb push "%SERVICE_DIR%\qnn-env.conf" %QNN_ENV_FILE%

REM Push wrapper script and set executable
echo [SERVICE] Pushing AI wrapper script...
adb push "%SERVICE_DIR%\run_ai_wrapper.sh" %WRAPPER_SCRIPT%
adb shell "chmod +x %WRAPPER_SCRIPT%"

REM Push group setup script and create groups immediately
echo [SERVICE] Pushing group setup script...
adb push "%SERVICE_DIR%\setup_groups.sh" %SETUP_GROUPS_SCRIPT%
adb shell "chmod +x %SETUP_GROUPS_SCRIPT%"
echo [SERVICE] Creating Android GID groups (if missing)...
adb shell "%SETUP_GROUPS_SCRIPT%"

REM Push systemd unit files (groups service + main service)
echo [SERVICE] Pushing systemd service files...
adb push "%SERVICE_DIR%\setup-hw-groups.service" %GROUPS_SERVICE_FILE%
adb push "%SERVICE_DIR%\face-recognition.service" %SERVICE_FILE%

REM Reload and enable both services
echo [SERVICE] Reloading systemd and enabling services...
adb shell "systemctl daemon-reload"
adb shell "systemctl enable %GROUPS_SERVICE_NAME%"
adb shell "systemctl enable %SERVICE_NAME%"

REM Verify installation
echo [SERVICE] Verifying installation...
adb shell "test -f %QNN_ENV_FILE% && echo '  qnn-env.conf:            OK' || echo '  qnn-env.conf:            MISSING'"
adb shell "test -f %WRAPPER_SCRIPT% && echo '  run_ai_wrapper.sh:       OK' || echo '  run_ai_wrapper.sh:       MISSING'"
adb shell "test -f %SERVICE_FILE% && echo '  face-recognition.service: OK' || echo '  face-recognition.service: MISSING'"
adb shell "test -f %GROUPS_SERVICE_FILE% && echo '  setup-hw-groups.service:  OK' || echo '  setup-hw-groups.service:  MISSING'"
adb shell "test -f %SETUP_GROUPS_SCRIPT% && echo '  setup_groups.sh:          OK' || echo '  setup_groups.sh:          MISSING'"
echo [SERVICE] Service installed and enabled.
goto :eof

REM ============================================================================
REM Helper: Setup log directory and rotation
REM ============================================================================
:setup_logs_helper
echo [SERVICE] Setting up log directory...
adb shell "mkdir -p %LOG_DIR%"

echo [SERVICE] Creating log rotation script locally...
set "TEMP_ROTATE=%TEMP%\rotate_logs.sh"

(
echo #!/bin/sh
echo LOG_FILE=/data/face_recognition/logs/face_recognition.log
echo MAX_SIZE=10485760
echo.
echo if [ -f "$LOG_FILE" ]; then
echo     SIZE=$(stat -c%%s "$LOG_FILE" 2^>/dev/null ^|^| echo 0^)
echo     if [ "$SIZE" -gt "$MAX_SIZE" ]; then
echo         mv -f "${LOG_FILE}.2" "${LOG_FILE}.3" 2^>/dev/null
echo         mv -f "${LOG_FILE}.1" "${LOG_FILE}.2" 2^>/dev/null
echo         mv -f "$LOG_FILE" "${LOG_FILE}.1"
echo         touch "$LOG_FILE"
echo     fi
echo fi
) > "%TEMP_ROTATE%"

echo [SERVICE] Pushing rotation script to device...
adb push "%TEMP_ROTATE%" %WORK_DIR%/rotate_logs.sh
del "%TEMP_ROTATE%"

adb shell "chmod +x %WORK_DIR%/rotate_logs.sh"
echo [SERVICE] Log rotation script installed.
goto :eof

REM ============================================================================
REM Helper: Ask for autonomous mode after interactive run
REM ============================================================================
:ask_autonomous_helper
echo.
echo ============================================================
echo Script finished.
echo.
set /p enable_auto="Enable autonomous mode (auto-restart on crash/reboot)? [y/n]: "
if /i "!enable_auto!"=="y" (
    echo.
    echo [SERVICE] Enabling autonomous mode...
    adb shell "touch %FLAG_FILE%"
    adb shell "systemctl unmask %SERVICE_NAME% 2>/dev/null"
    adb shell "systemctl start %SERVICE_NAME%"
    echo [SERVICE] Autonomous mode ENABLED. Script will auto-restart.
    echo [SERVICE] Logs: %LOG_DIR%/face_recognition.log
) else (
    echo.
    echo [SERVICE] Autonomous mode NOT enabled.
    echo [SERVICE] Script will not restart automatically.
)
goto :eof

REM ============================================================================
REM Option 1: Full Setup
REM ============================================================================
:full_setup
echo.

REM Stop any running service first
call :stop_service_helper

REM Verify no instance is still running (using ps|grep to avoid pgrep self-match)
for /f %%i in ('adb shell "ps aux | grep 'python3.*step5.py' | grep -v grep | wc -l"') do set PROC_COUNT=%%i
if not "%PROC_COUNT%"=="0" (
    echo.
    echo [ERROR] Failed to stop all instances! %PROC_COUNT% still running.
    echo [ERROR] Try manually: adb shell "pkill -KILL -f step5.py"
    pause
    goto menu
)

REM Check if BiometricData folder exists - warn but continue
if exist "BiometricData" goto biometric_check_ok
echo WARNING: BiometricData folder not found in current directory!
echo Biometric matching will be DISABLED without anchor data.
echo.
echo To enable biometric recognition, create:
echo   BiometricData\username\Anchors\Day\*.jpg
echo   BiometricData\username\Anchors\Night\*.jpg
echo.
set /p continue_anyway="Continue without BiometricData? [y/n]: "
if /i not "!continue_anyway!"=="y" goto menu

:biometric_check_ok
REM Check if model files exist
if not exist "face_det_lite-lightweight-face-detection-w8a8.tflite" goto missing_det_model
if not exist "hrnet_face-hrnetface-w8a8.tflite" goto missing_hrnet_model
if not exist "arcface_full_int8.tflite" goto missing_arcface_model
goto models_ok

:missing_det_model
echo ERROR: Face detection model not found!
echo Expected: face_det_lite-lightweight-face-detection-w8a8.tflite
pause
goto menu

:missing_hrnet_model
echo ERROR: HRNet model not found!
echo Expected: hrnet_face-hrnetface-w8a8.tflite
pause
goto menu

:missing_arcface_model
echo ERROR: ArcFace biometric model not found!
echo Expected: arcface_full_int8.tflite
pause
goto menu

:models_ok
echo.
echo WARNING: Full setup will COMPLETELY WIPE /data/face_recognition folder!
echo This includes: old Faces, logs, cached models, anchors on device, etc.
echo.
set /p confirm_wipe="Are you sure you want to continue? [y/n]: "
if /i not "!confirm_wipe!"=="y" goto menu

echo.
echo [1/17] Cleaning project folder on device...
adb shell "rm -rf /data/face_recognition/*"
adb shell "rm -rf /data/face_recognition/.[!.]*" 2>nul
echo Project folder cleaned.

echo.
echo [2/17] Installing systemd service...
call :install_service_helper

echo.
echo [3/17] Setting up log directory...
call :setup_logs_helper

echo.
echo [4/18] Pushing Python code...
adb push step5.py /data/face_recognition/
adb push hrnet_inference.py /data/face_recognition/
adb push arcface_inference.py /data/face_recognition/
adb push face_landmark_processor.py /data/face_recognition/
adb push biometric_pool_manager.py /data/face_recognition/
adb push pool_integrity.py /data/face_recognition/
adb push door_access_controller.py /data/face_recognition/
adb push config.yaml /data/face_recognition/

echo.
echo [5/18] Pushing SwitchBot Lock module...
if exist "switchbot_lock" (
    adb shell "mkdir -p /data/face_recognition/switchbot_lock"
    adb push switchbot_lock\__init__.py /data/face_recognition/switchbot_lock/
    adb push switchbot_lock\lock_ble.py /data/face_recognition/switchbot_lock/
    adb push switchbot_lock\lock_crypto.py /data/face_recognition/switchbot_lock/
    adb push switchbot_lock\lock_controller.py /data/face_recognition/switchbot_lock/
    adb push switchbot_lock\lock_menu.py /data/face_recognition/switchbot_lock/
    adb push switchbot_lock\switchbot_access.py /data/face_recognition/switchbot_lock/
    adb push switchbot_lock\config_switchbot.yaml /data/face_recognition/switchbot_lock/
    echo SwitchBot Lock module uploaded.
) else (
    echo WARNING: switchbot_lock folder not found - skipping.
    echo SwitchBot Lock integration will be DISABLED.
)

echo.
echo [6/18] Pushing wrapper sources...
adb push hrnet_wrapper.c /data/face_recognition/
adb push arcface_wrapper.c /data/face_recognition/

echo.
echo [7/18] Creating directories...
adb shell "mkdir -p /data/face_recognition/qnn_cache"
adb shell "mkdir -p /data/face_recognition/Faces"
adb shell "mkdir -p /data/face_recognition/Faces/FOR_QUANTIZATION/aligned_112x112"
adb shell "mkdir -p /data/face_recognition/Faces/FOR_QUANTIZATION/raw_crops"
adb shell "mkdir -p /data/face_recognition/BiometricData"
adb shell "mkdir -p /data/face_recognition/logs"

echo.
echo [8/18] Pushing TFLite models...
adb push face_det_lite-lightweight-face-detection-w8a8.tflite /data/face_recognition/
adb push hrnet_face-hrnetface-w8a8.tflite /data/face_recognition/
adb push arcface_full_int8.tflite /data/face_recognition/
echo Models uploaded.

echo.
echo [9/18] Compiling HRNet wrapper on device...
adb shell "cd /data/face_recognition && gcc -O3 -o hrnet_wrapper hrnet_wrapper.c -ldl -lpthread"
if errorlevel 1 (
    echo ERROR: Failed to compile HRNet wrapper!
    pause
    goto menu
)
echo HRNet wrapper compiled successfully.

echo.
echo [10/18] Compiling ArcFace wrapper on device...
adb shell "cd /data/face_recognition && gcc -O3 -o arcface_wrapper arcface_wrapper.c -ldl -lpthread -lm"
if errorlevel 1 (
    echo ERROR: Failed to compile ArcFace wrapper!
    pause
    goto menu
)
echo ArcFace wrapper compiled successfully.

echo.
echo [11/18] Verifying wrappers...
adb shell "ls -la /data/face_recognition/hrnet_wrapper /data/face_recognition/arcface_wrapper"

echo.
echo [12/18] Pushing BiometricData folder...
if not exist "BiometricData" goto skip_biometric_full
adb shell "mkdir -p /data/face_recognition/BiometricData"
adb push BiometricData /data/face_recognition/
echo BiometricData uploaded.
adb shell "find /data/face_recognition/BiometricData -name '*.jpg' 2>/dev/null | wc -l"
goto biometric_done_full

:skip_biometric_full
echo Skipping BiometricData - folder not found.
echo NOTE: Create BiometricData/User/Anchors/Day/*.jpg for biometric recognition.

:biometric_done_full
echo.
echo [13/18] Verifying models on device...
adb shell "ls -lh /data/face_recognition/*.tflite"

echo.
echo [14/18] Clearing Faces folder...
adb shell "rm -rf /data/face_recognition/Faces && mkdir -p /data/face_recognition/Faces"
adb shell "mkdir -p /data/face_recognition/Faces/FOR_QUANTIZATION/aligned_112x112"
adb shell "mkdir -p /data/face_recognition/Faces/FOR_QUANTIZATION/raw_crops"
echo Faces folder cleared.

echo.
echo [15/18] Verifying all files...
adb shell "ls -la /data/face_recognition/"

echo.
echo [16/18] Testing wrappers (quick check)...
echo Testing HRNet wrapper...
adb shell "cd /data/face_recognition && timeout 5 ./hrnet_wrapper hrnet_face-hrnetface-w8a8.tflite < /dev/null 2>&1 | head -20 || true"
echo.
echo Testing ArcFace wrapper...
adb shell "cd /data/face_recognition && timeout 5 ./arcface_wrapper arcface_full_int8.tflite < /dev/null 2>&1 | head -20 || true"

echo.
echo [17/18] Starting Step 5 pipeline (interactive mode)...
echo NOTE: First run may take 30-60s (HTP model compilation)
echo NOTE: HRNet wrapper will initialize (~3s for NPU)
echo NOTE: ArcFace wrapper will initialize (~3s for NPU)
echo NOTE: Headless mode: auto-restart on HDMI connect/disconnect
echo.
echo Press q+Enter to quit cleanly.
echo ============================================================
echo.

:run_loop_full
adb shell "cd /data/face_recognition && python3 step5.py"
adb shell "cat /tmp/step5_exit_code 2>/dev/null || echo 0" > "%TEMP%\exit_code.txt"
set /p EXIT_CODE=<"%TEMP%\exit_code.txt"

if "%EXIT_CODE%"=="42" (
    echo.
    echo [DISPLAY] HDMI state changed - restarting in 2 seconds...
    timeout /t 2 /nobreak >nul
    goto run_loop_full
)

if "%EXIT_CODE%"=="43" (
    echo.
    echo [RTSP-ERROR] Connection lost - restarting in 3 seconds...
    timeout /t 3 /nobreak >nul
    goto run_loop_full
)

REM After script exits, ask about autonomous mode
call :ask_autonomous_helper
pause
goto menu

REM ============================================================================
REM Option 2: Run Only
REM ============================================================================
:run_only
echo.

REM Stop any running service first
call :stop_service_helper

REM Verify no instance is still running (using ps|grep to avoid pgrep self-match)
for /f %%i in ('adb shell "ps aux | grep 'python3.*step5.py' | grep -v grep | wc -l"') do set PROC_COUNT=%%i
if not "%PROC_COUNT%"=="0" (
    echo.
    echo [ERROR] Failed to stop all instances! %PROC_COUNT% still running.
    echo [ERROR] Try manually: adb shell "pkill -KILL -f step5.py"
    pause
    goto menu
)

echo.
echo Checking if wrappers exist...
adb shell "test -f /data/face_recognition/hrnet_wrapper && echo 'HRNet wrapper: OK' || echo 'HRNet wrapper: MISSING'"
adb shell "test -f /data/face_recognition/arcface_wrapper && echo 'ArcFace wrapper: OK' || echo 'ArcFace wrapper: MISSING'"
echo.
echo Ensuring directories exist...
adb shell "mkdir -p /data/face_recognition/qnn_cache"
adb shell "mkdir -p /data/face_recognition/logs"
echo.
echo Starting Step 5 pipeline (interactive mode, keeping existing Faces)...
echo NOTE: Headless mode: auto-restart on HDMI connect/disconnect
echo Press q+Enter to quit cleanly.
echo ============================================================
echo.

:run_loop_only
adb shell "cd /data/face_recognition && python3 step5.py"
adb shell "cat /tmp/step5_exit_code 2>/dev/null || echo 0" > "%TEMP%\exit_code.txt"
set /p EXIT_CODE=<"%TEMP%\exit_code.txt"

if "%EXIT_CODE%"=="42" (
    echo.
    echo [DISPLAY] HDMI state changed - restarting in 2 seconds...
    timeout /t 2 /nobreak >nul
    goto run_loop_only
)

if "%EXIT_CODE%"=="43" (
    echo.
    echo [RTSP-ERROR] Connection lost - restarting in 3 seconds...
    timeout /t 3 /nobreak >nul
    goto run_loop_only
)

REM After script exits, ask about autonomous mode
call :ask_autonomous_helper
pause
goto menu

REM ============================================================================
REM Option 3: Pull Faces
REM ============================================================================
:pull_faces
echo.
echo Pulling Faces folder (does not stop running script)...
if not exist "Faces_pulled" mkdir "Faces_pulled"

for /f %%I in ('powershell -command "Get-Date -Format \"yyyy-MM-dd_HH-mm-ss\""') do set "timestamp=%%I"

set "dest=Faces_pulled\%timestamp%"
mkdir "%dest%"

adb pull /data/face_recognition/Faces/ "%dest%/"

echo.
echo Faces pulled to: %dest%
echo.
pause
goto menu

REM ============================================================================
REM Option 4: Clear Faces
REM ============================================================================
:clear_faces
echo.
echo Clearing Faces folder on device...
adb shell "rm -rf /data/face_recognition/Faces && mkdir -p /data/face_recognition/Faces"
adb shell "mkdir -p /data/face_recognition/Faces/FOR_QUANTIZATION/aligned_112x112"
adb shell "mkdir -p /data/face_recognition/Faces/FOR_QUANTIZATION/raw_crops"
echo Faces folder cleared.
echo.
pause
goto menu

REM ============================================================================
REM Option 5: Push Anchors
REM ============================================================================
:push_anchors
echo.
if not exist "Anchors" goto no_anchors_folder

REM Stop service before pushing anchors
call :stop_service_helper

echo.
echo Pushing Anchors folder...
adb shell "mkdir -p /data/face_recognition/Anchors"
adb push Anchors /data/face_recognition/

echo.
echo Clearing anchor cache (will be rebuilt on next run)...
adb shell "rm -f /data/face_recognition/Anchors/.anchor_cache.json"

echo.
echo Anchors uploaded successfully.
echo.
echo NOTE: Script was stopped. Use option 2 to run with preview,
echo       or option 10 to enable autonomous mode.
echo.
pause
goto menu

:no_anchors_folder
echo ERROR: Anchors folder not found in current directory!
echo.
pause
goto menu

REM ============================================================================
REM Option 5a: Push BiometricData (New Pool System)
REM ============================================================================
:push_biometric_data
echo.
if not exist "BiometricData" goto no_biometric_data_folder

REM Stop service before pushing
call :stop_service_helper

echo.
echo ============================================================
echo UPLOADING BIOMETRIC POOL DATA
echo ============================================================
echo.
echo Expected structure:
echo   BiometricData/
echo   +-- User1/
echo   ^|   +-- Anchors/
echo   ^|       +-- Day/*.jpg
echo   ^|       +-- Night/*.jpg
echo   +-- User2/
echo       +-- Anchors/
echo           +-- ...
echo.

echo Pushing BiometricData folder...
adb shell "mkdir -p /data/face_recognition/BiometricData"
adb shell "mkdir -p /data/face_recognition/logs"
adb push BiometricData /data/face_recognition/

echo.
echo Verifying uploaded structure...
adb shell "find /data/face_recognition/BiometricData -name '*.jpg' | head -30"
echo.
adb shell "find /data/face_recognition/BiometricData -name '*.jpg' | wc -l"
echo anchor images found.

echo.
echo ============================================================
echo BiometricData uploaded successfully.
echo ============================================================
echo.
echo NOTE: On first run, the system will automatically generate
echo       .emb embedding files for any anchor images.
echo.
echo NOTE: Script was stopped. Use option 2 to run with preview,
echo       or option 10 to enable autonomous mode.
echo.
pause
goto menu

:no_biometric_data_folder
echo.
echo ERROR: BiometricData folder not found!
echo.
echo To create the folder structure:
echo   1. Create BiometricData folder
echo   2. Create subfolder for each user (e.g., User_1, User_2)
echo   3. Inside each user, create: Anchors/Day and Anchors/Night
echo   4. Place JPG face images in Day/Night folders
echo.
echo Example:
echo   BiometricData\User_1\Anchors\Day\anchor_0.jpg
echo   BiometricData\User_1\Anchors\Night\anchor_0.jpg
echo.
pause
goto menu

REM ============================================================================
REM Option 5b: Pull BiometricData (Backup)
REM ============================================================================
:pull_biometric_data
echo.
echo ============================================================
echo PULLING BIOMETRIC POOL DATA (BACKUP)
echo ============================================================
echo.
echo This will backup:
echo   - Anchors (images + generated .emb files)
echo   - Dynamic pools (adaptive patterns with scores)
echo   - Queues (pending calibration-quality faces)
echo.

if not exist "BiometricData_pulled" mkdir "BiometricData_pulled"

for /f %%I in ('powershell -command "Get-Date -Format \"yyyy-MM-dd_HH-mm-ss\""') do set "timestamp=%%I"

set "dest=BiometricData_pulled\%timestamp%"
mkdir "%dest%"

echo Pulling from device...
adb pull /data/face_recognition/BiometricData/ "%dest%/"

echo.
echo BiometricData pulled to: %dest%
echo.
pause
goto menu

REM ============================================================================
REM Option 6: Compile Wrappers (HRNet + ArcFace)
REM ============================================================================
:compile_wrapper
echo.

REM Stop service before compiling
call :stop_service_helper

echo.
echo Pushing Python code and config...
adb push step5.py /data/face_recognition/
adb push hrnet_inference.py /data/face_recognition/
adb push arcface_inference.py /data/face_recognition/
adb push face_landmark_processor.py /data/face_recognition/
adb push biometric_pool_manager.py /data/face_recognition/
adb push pool_integrity.py /data/face_recognition/
adb push door_access_controller.py /data/face_recognition/
adb push config.yaml /data/face_recognition/

echo.
echo Pushing wrapper sources...
adb push hrnet_wrapper.c /data/face_recognition/
adb push arcface_wrapper.c /data/face_recognition/

echo.
echo Compiling HRNet wrapper on device...
adb shell "cd /data/face_recognition && gcc -O3 -o hrnet_wrapper hrnet_wrapper.c -ldl -lpthread"
if errorlevel 1 (
    echo ERROR: HRNet compilation failed!
) else (
    echo HRNet wrapper compiled successfully.
)

echo.
echo Compiling ArcFace wrapper on device...
adb shell "cd /data/face_recognition && gcc -O3 -o arcface_wrapper arcface_wrapper.c -ldl -lpthread -lm"
if errorlevel 1 (
    echo ERROR: ArcFace compilation failed!
) else (
    echo ArcFace wrapper compiled successfully.
)

echo.
echo Verifying wrappers...
adb shell "ls -la /data/face_recognition/hrnet_wrapper /data/face_recognition/arcface_wrapper"

echo.
echo NOTE: Script was stopped. Use option 2 to run with preview,
echo       or option 10 to enable autonomous mode.
echo.
pause
goto menu

REM ============================================================================
REM Option 7: Push Models
REM ============================================================================
:push_models
echo.

REM Stop service before pushing models
call :stop_service_helper

echo.
echo Pushing TFLite models to device...

if not exist "face_det_lite-lightweight-face-detection-w8a8.tflite" goto push_models_missing_det
if not exist "hrnet_face-hrnetface-w8a8.tflite" goto push_models_missing_hrnet
if not exist "arcface_full_int8.tflite" goto push_models_missing_arcface
goto push_models_ok

:push_models_missing_det
echo ERROR: Face detection model not found!
echo Expected: face_det_lite-lightweight-face-detection-w8a8.tflite
pause
goto menu

:push_models_missing_hrnet
echo ERROR: HRNet model not found!
echo Expected: hrnet_face-hrnetface-w8a8.tflite
pause
goto menu

:push_models_missing_arcface
echo ERROR: ArcFace model not found!
echo Expected: arcface_full_int8.tflite
pause
goto menu

:push_models_ok
echo.
echo Uploading face detection model...
adb push face_det_lite-lightweight-face-detection-w8a8.tflite /data/face_recognition/

echo.
echo Uploading HRNet landmark model...
adb push hrnet_face-hrnetface-w8a8.tflite /data/face_recognition/

echo.
echo Uploading ArcFace biometric model...
adb push arcface_full_int8.tflite /data/face_recognition/

echo.
echo Verifying models on device...
adb shell "ls -lh /data/face_recognition/*.tflite"

echo.
echo Models uploaded successfully.
echo.
echo NOTE: Script was stopped. Use option 2 to run with preview,
echo       or option 10 to enable autonomous mode.
echo.
pause
goto menu

REM ============================================================================
REM Option 8: Pull Calibration Data
REM ============================================================================
:pull_calibration
echo.
echo Pulling FOR_QUANTIZATION folder (does not stop running script)...
if not exist "Calibration_pulled" mkdir "Calibration_pulled"

for /f %%I in ('powershell -command "Get-Date -Format \"yyyy-MM-dd_HH-mm-ss\""') do set "timestamp=%%I"

set "dest=Calibration_pulled\%timestamp%"
mkdir "%dest%"
mkdir "%dest%\aligned_112x112"
mkdir "%dest%\raw_crops"

adb pull /data/face_recognition/Faces/FOR_QUANTIZATION/aligned_112x112/ "%dest%/aligned_112x112/"
adb pull /data/face_recognition/Faces/FOR_QUANTIZATION/raw_crops/ "%dest%/raw_crops/"

echo.
echo Calibration data pulled to: %dest%
echo.
echo Contents:
echo   aligned_112x112\  - Use for ArcFace PTQ calibration
echo   raw_crops\        - Use for Anchor optimization
echo.
echo File naming: img_{timestamp_ms}_{tracker_id}_{confidence}_{day^|night}.jpg
echo.
pause
goto menu

REM ============================================================================
REM Option 9: Clear Calibration Data
REM ============================================================================
:clear_calibration
echo.
echo Clearing FOR_QUANTIZATION folder on device...
adb shell "rm -rf /data/face_recognition/Faces/FOR_QUANTIZATION"
adb shell "mkdir -p /data/face_recognition/Faces/FOR_QUANTIZATION/aligned_112x112"
adb shell "mkdir -p /data/face_recognition/Faces/FOR_QUANTIZATION/raw_crops"
echo FOR_QUANTIZATION folder cleared.
echo.
pause
goto menu

REM ============================================================================
REM Option 10: Enable Autonomous Mode
REM ============================================================================
:enable_autonomous
echo.
echo ============================================================
echo ENABLING AUTONOMOUS MODE
echo ============================================================
echo.
echo This will:
echo   - Install systemd service (if not already installed)
echo   - Enable autostart flag
echo   - Start the script in background
echo   - Script will auto-restart on crash or reboot
echo.

REM Install service if needed
call :install_service_helper

REM Setup logs
call :setup_logs_helper

REM Enable autostart and start service
echo.
echo [SERVICE] Enabling autostart...
adb shell "touch %FLAG_FILE%"

echo [SERVICE] Ensuring service is not masked...
adb shell "systemctl unmask %SERVICE_NAME% 2>/dev/null"

echo [SERVICE] Starting service...
adb shell "systemctl start %SERVICE_NAME%"

echo.
echo [SERVICE] Checking status...
adb shell "systemctl is-active %SERVICE_NAME%"

echo.
echo ============================================================
echo AUTONOMOUS MODE ENABLED
echo ============================================================
echo.
echo Script is now running in background.
echo It will auto-restart on crash or system reboot.
echo.
echo Logs location: %LOG_DIR%/face_recognition.log
echo.
set /p view_logs="View live logs now? [y/n]: "
if /i not "!view_logs!"=="y" goto skip_logs_autonomous
echo.
echo Showing live logs (Ctrl+C to stop viewing, script continues)...
echo ============================================================
adb shell "tail -f %LOG_DIR%/face_recognition.log"
:skip_logs_autonomous
echo.
pause
goto menu

REM ============================================================================
REM Option 11: Disable Autonomous Mode
REM ============================================================================
:disable_autonomous
echo.
echo ============================================================
echo DISABLING AUTONOMOUS MODE
echo ============================================================
echo.

call :stop_service_helper

echo.
echo [SERVICE] Verifying...
adb shell "systemctl is-active %SERVICE_NAME% || echo Service is stopped"
adb shell "test -f %FLAG_FILE% && echo 'Autostart: ENABLED' || echo 'Autostart: DISABLED'"

echo.
echo ============================================================
echo AUTONOMOUS MODE DISABLED
echo ============================================================
echo.
echo Script is stopped and will NOT auto-restart.
echo Use option 2 to run with preview, or option 10 to re-enable.
echo.
pause
goto menu

REM ============================================================================
REM Option 12: Show Status
REM ============================================================================
:show_status
echo.
echo ============================================================
echo SERVICE STATUS
echo ============================================================
echo.

echo --- Service State ---
adb shell "systemctl is-active %SERVICE_NAME% 2>/dev/null || echo 'inactive'"

echo.
echo --- Autostart Flag ---
adb shell "test -f %FLAG_FILE% && echo 'ENABLED' || echo 'DISABLED'"

echo.
echo --- Wrapper Status ---
adb shell "test -f /data/face_recognition/hrnet_wrapper && echo 'HRNet wrapper: OK' || echo 'HRNet wrapper: MISSING'"
adb shell "test -f /data/face_recognition/arcface_wrapper && echo 'ArcFace wrapper: OK' || echo 'ArcFace wrapper: MISSING'"

echo.
echo --- QNN Environment ---
adb shell "test -f %QNN_ENV_FILE% && echo 'qnn-env.conf:       OK' || echo 'qnn-env.conf:       MISSING'"
adb shell "test -f %WRAPPER_SCRIPT% && echo 'run_ai_wrapper.sh:  OK' || echo 'run_ai_wrapper.sh:  MISSING'"
adb shell "test -f %SERVICE_FILE% && echo 'systemd service:    OK' || echo 'systemd service:    MISSING'"
adb shell "cat %QNN_ENV_FILE% 2>/dev/null | grep -v '^#' | grep -v '^$' || echo '(no env file)'"

echo.
echo --- Service Details ---
adb shell "systemctl status %SERVICE_NAME% --no-pager -l 2>/dev/null || echo 'Service not running'"

echo.
echo --- Recent Logs (last 30 lines) ---
adb shell "tail -30 %LOG_DIR%/face_recognition.log 2>/dev/null || echo 'No logs yet'"

echo.
echo --- Log File Size ---
adb shell "ls -lh %LOG_DIR%/face_recognition.log 2>/dev/null || echo 'No log file'"

echo.
echo ============================================================
echo.
set /p view_more="View live logs? [y/n]: "
if /i not "!view_more!"=="y" goto skip_logs_status
echo.
echo Showing live logs (Ctrl+C to stop viewing)...
adb shell "tail -f %LOG_DIR%/face_recognition.log"
:skip_logs_status
echo.
pause
goto menu

REM ============================================================================
REM Option 14: Push SwitchBot Lock module
REM ============================================================================
:push_switchbot
echo.
echo ============================================================
echo PUSH SWITCHBOT LOCK MODULE
echo ============================================================
echo.

if not exist "switchbot_lock" (
    echo ERROR: switchbot_lock folder not found!
    echo.
    echo Expected structure:
    echo   switchbot_lock\
    echo     __init__.py
    echo     lock_ble.py
    echo     lock_crypto.py
    echo     lock_controller.py
    echo     lock_menu.py
    echo     switchbot_access.py
    echo     config.yaml
    echo.
    pause
    goto menu
)

echo Creating directory on device...
adb shell "mkdir -p /data/face_recognition/switchbot_lock"

echo.
echo Pushing SwitchBot Lock files...
adb push switchbot_lock\__init__.py /data/face_recognition/switchbot_lock/
adb push switchbot_lock\lock_ble.py /data/face_recognition/switchbot_lock/
adb push switchbot_lock\lock_crypto.py /data/face_recognition/switchbot_lock/
adb push switchbot_lock\lock_controller.py /data/face_recognition/switchbot_lock/
adb push switchbot_lock\lock_menu.py /data/face_recognition/switchbot_lock/
adb push switchbot_lock\switchbot_access.py /data/face_recognition/switchbot_lock/
adb push switchbot_lock\config_switchbot.yaml /data/face_recognition/switchbot_lock/

echo.
echo Verifying files on device...
adb shell "ls -la /data/face_recognition/switchbot_lock/"

echo.
echo SwitchBot Lock module uploaded successfully.
echo.
echo NOTE: Remember to update config.yaml with switchbot_lock section
echo       and restart the face recognition service.
echo.
pause
goto menu

REM ============================================================================
REM Option 15: SwitchBot Lock menu (debug)
REM ============================================================================
:switchbot_menu
echo.
echo ============================================================
echo SWITCHBOT LOCK MENU (DEBUG)
echo ============================================================
echo.
echo Running SwitchBot Lock menu on device...
echo (Use this to test lock/unlock manually)
echo.
adb shell "cd /data/face_recognition/switchbot_lock && python3 lock_menu.py"
echo.
pause
goto menu

REM ============================================================================
REM Exit
REM ============================================================================
:end
echo.
echo Goodbye!
exit /b 0
