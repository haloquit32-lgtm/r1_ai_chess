#Requires -Version 5.1
<#
.SYNOPSIS
    One-shot setup for chess-vlm on Windows.

.DESCRIPTION
    1. Downloads Stockfish for Windows (x86-64, avx2) into .\bin\stockfish\
    2. Runs a UCI smoke test on it
    3. Checks the local CNN weights (boardvlm\data\cnn.npz) - the default board reader
    4. Optionally checks whether Ollama + a Qwen-VL model are available (--backend ollama)

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
#>

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"   # much faster Invoke-WebRequest on PowerShell 5.1

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root
Write-Host "== chess-vlm setup (Windows) =="
Write-Host "project: $root"

# --- 1. Stockfish -----------------------------------------------------------
$binDir = Join-Path $root "bin"
$sfDir = Join-Path $binDir "stockfish"
New-Item -ItemType Directory -Force -Path $sfDir | Out-Null

$exe = Get-ChildItem -Path $binDir -Recurse -Filter "stockfish-windows-*.exe" -ErrorAction SilentlyContinue |
    Select-Object -First 1

if ($exe) {
    Write-Host "[ok] Stockfish already present: $($exe.FullName)"
}
else {
    $url = "https://github.com/official-stockfish/Stockfish/releases/download/sf_17.1/stockfish-windows-x86-64-avx2.zip"
    $zip = Join-Path $binDir "stockfish-windows-x86-64-avx2.zip"
    if (-not (Test-Path $zip)) {
        Write-Host "[..] downloading Stockfish 17.1 (windows-x86-64-avx2)..."
        try {
            [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        }
        catch { }
        Invoke-WebRequest -Uri $url -OutFile $zip -UseBasicParsing
    }
    Write-Host "[..] extracting..."
    Expand-Archive -Path $zip -DestinationPath $binDir -Force

    $exe = Get-ChildItem -Path $binDir -Recurse -Filter "stockfish-windows-*.exe" |
        Select-Object -First 1
    if (-not $exe) {
        throw "Stockfish executable not found after extraction. Check $binDir."
    }
    Write-Host "[ok] Stockfish installed: $($exe.FullName)"
}

# --- 2. UCI smoke test ------------------------------------------------------
try {
    $uci = "uci`nquit`n" | & $exe.FullName 2>$null | Select-Object -First 3
    Write-Host "[ok] UCI reply: $($uci -join ' | ')"
}
catch {
    Write-Warning "Could not run $($exe.FullName): $_"
}

# --- 3. local CNN weights -----------------------------------------------------
$cnn = Join-Path $root "boardvlm\data\cnn.npz"
$sprites = Join-Path $root "boardvlm\data\sprites.npz"
if (Test-Path $cnn) {
    Write-Host "[ok] CNN weights present: $cnn"
    if (Test-Path $sprites) { Write-Host "[ok] piece sprites present: $sprites" }
}
else {
    Write-Host "[!] CNN weights missing: $cnn"
    Write-Host "    Rebuild from your own screenshot of the starting position:"
    Write-Host "      python tools\make_sprites.py shot.png"
    Write-Host "      python tools\train_cnn.py --boards 420 --val-boards 40 --epochs 14"
}

# --- 4. Ollama (optional: only for --backend ollama) -------------------------
$ollama = Get-Command ollama -ErrorAction SilentlyContinue
if ($ollama) {
    Write-Host "[ok] ollama found: $($ollama.Source)"
    try {
        $list = & ollama list 2>$null
        if ($LASTEXITCODE -eq 0) {
            Write-Host "[ok] installed models:"
            $list | ForEach-Object { Write-Host "       $_" }
        }
        else {
            Write-Host "[!] 'ollama list' failed - start the server first:  ollama serve"
        }
    }
    catch {
        Write-Host "[!] cannot talk to Ollama - start it with:  ollama serve"
    }
}
else {
    Write-Host "[!] ollama is not in PATH."
    Write-Host "    Install: https://ollama.com/download"
    Write-Host "    Then:    ollama pull qwen3-vl:8b"
    Write-Host "    (or use any OpenAI-compatible server with --backend openai --base-url http://localhost:8080/v1)"
}

Write-Host ""
Write-Host "Next steps (no server needed - the CNN reader is the default):"
Write-Host '  1) analyse a screenshot:       python cli.py screenshot.png --png out.png'
Write-Host '  2) live arrows over the board: python live.py'
Write-Host "     (Esc closes the overlay, Ctrl+C stops the loop; use --overlay cv2 if the transparent window is hidden)"
Write-Host "  optional VLM reader instead:   python live.py --backend ollama --model qwen3-vl:8b   (needs: ollama serve)"
Write-Host ""
Write-Host "Done."
