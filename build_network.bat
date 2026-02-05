@echo off
REM Build SUMO Network from node and edge files

echo Building SUMO network...
cd sumo_files

netconvert --node-files=intersection.nod.xml --edge-files=intersection.edg.xml --output-file=intersection.net.xml --tls.guess=true

if %ERRORLEVEL% EQU 0 (
    echo.
    echo Network built successfully!
    echo.
    echo Testing network...
    sumo -n intersection.net.xml --duration-log.statistics --end 10
    
    if %ERRORLEVEL% EQU 0 (
        echo.
        echo ========================================
        echo SUCCESS! Network is ready.
        echo ========================================
        echo.
        echo You can now run:
        echo   cd ..
        echo   python main_sumo.py --train --episodes 10
    ) else (
        echo.
        echo ERROR: Network validation failed
    )
) else (
    echo.
    echo ERROR: Failed to build network
)

cd ..
pause
