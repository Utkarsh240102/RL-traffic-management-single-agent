# Build SUMO Network from node and edge files

Write-Host "Building SUMO network..." -ForegroundColor Cyan
Set-Location sumo_files

# Build network using netconvert
netconvert --node-files=intersection.nod.xml --edge-files=intersection.edg.xml --output-file=intersection.net.xml --tls.guess=true

if ($LASTEXITCODE -eq 0) {
    Write-Host "`nNetwork built successfully!" -ForegroundColor Green
    
    Write-Host "`nTesting network..." -ForegroundColor Cyan
    sumo -n intersection.net.xml --duration-log.statistics --end 10
    
    if ($LASTEXITCODE -eq 0) {
        Write-Host "`n========================================"  -ForegroundColor Green
        Write-Host "SUCCESS! Network is ready." -ForegroundColor Green
        Write-Host "========================================" -ForegroundColor Green
        Write-Host "`nYou can now run:" -ForegroundColor Yellow
        Write-Host "  cd .." -ForegroundColor White
        Write-Host "  python main_sumo.py --train --episodes 10" -ForegroundColor White
    } else {
        Write-Host "`nERROR: Network validation failed" -ForegroundColor Red
    }
} else {
    Write-Host "`nERROR: Failed to build network" -ForegroundColor Red
}

Set-Location ..
