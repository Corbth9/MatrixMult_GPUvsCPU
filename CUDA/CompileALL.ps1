
$ErrorActionPreference = "Stop"

$MatrixSizes = @(32, 64, 256, 512, 1024, 2048, 4096)
$TileSizes = @(8, 16, 32)

# Source files inside MatrixComparison
$CPUSource = ".\MatrixComparison\CPPmatrix_mult.cpp"
$GPUSource = ".\MatrixComparison\matrix_mult_CUDA.cu"

# Output directly into C:\CUDA\build
$BuildDir = ".\build"

if (!(Test-Path $BuildDir)) {
    New-Item -ItemType Directory -Path $BuildDir | Out-Null
}

if (!(Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    throw "MSVC compiler not found. Open Developer PowerShell."
}

if (!(Get-Command nvcc -ErrorAction SilentlyContinue)) {
    throw "NVCC compiler not found."
}

# CPU compilation
foreach ($N in $MatrixSizes) {
    Write-Host "Compiling CPU N=$N"

    $Output = "$BuildDir\cpu_$N.exe"

    cl.exe /nologo /O2 /EHsc "/DN=$N" $CPUSource "/Fe:$Output"

    if ($LASTEXITCODE -ne 0) {
        throw "CPU compilation failed: N=$N"
    }
}

# GPU compilation
foreach ($N in $MatrixSizes) {
    foreach ($Tile in $TileSizes) {
        Write-Host "Compiling GPU N=$N TILE=$Tile"

        $Output = "$BuildDir\gpu_${N}_${Tile}.exe"

        nvcc -O3 "-DN=$N" "-DTILE=$Tile" $GPUSource -o $Output

        if ($LASTEXITCODE -ne 0) {
            throw "GPU compilation failed: N=$N TILE=$Tile"
        }
    }
}

Write-Host "`nAll 28 executables compiled successfully!" -ForegroundColor Green
