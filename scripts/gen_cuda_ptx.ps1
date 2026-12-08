param(
    [string]$InputCu = 'src\backends\cuda_compute\kernels\cuda_decode_kernels.cu',
    [string]$OutputHeader = 'src\backends\cuda_compute\generated\cuda_decode_ptx.hpp',
    [ValidatePattern('^sm_[0-9]+[a-z]?$')]
    [string]$Arch = 'sm_75',
    [string]$NvccPath = ''
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path

function Get-RepoPath([string]$Path) {
    if (-not [IO.Path]::IsPathRooted($Path)) {
        $Path = Join-Path $root $Path
    }
    return [IO.Path]::GetFullPath($Path)
}

function Invoke-Nvcc([string[]]$Arguments) {
    # Windows PowerShell can treat redirected native stderr as PowerShell errors.
    $ErrorActionPreference = 'Continue'
    $output = @(& $nvcc @Arguments 2>&1)
    $exitCode = $LASTEXITCODE
    $output | ForEach-Object { Write-Host $_ }
    if ($exitCode -ne 0) {
        throw "nvcc exited with code $exitCode."
    }
    return $output
}

$inputPath = Get-RepoPath $InputCu
$headerPath = Get-RepoPath $OutputHeader
if (-not (Test-Path -LiteralPath $inputPath -PathType Leaf)) {
    throw "CUDA source not found: $inputPath"
}
if ($inputPath -eq $headerPath) {
    throw 'InputCu and OutputHeader must be different files.'
}

. (Join-Path $PSScriptRoot 'find_vs.ps1')
$vsRoot = Find-Vs2022Path
$vcvars = Join-Path $vsRoot 'VC\Auxiliary\Build\vcvars64.bat'
if (-not (Test-Path -LiteralPath $vcvars -PathType Leaf)) {
    throw "Visual Studio environment script not found: $vcvars"
}
$compilerEnvironment = & cmd.exe /d /c ('call "{0}" >nul & if errorlevel 1 (exit /b 1) else (set)' -f $vcvars)
if ($LASTEXITCODE -ne 0) {
    throw "vcvars64.bat exited with code $LASTEXITCODE."
}

$tmpDir = Join-Path $root 'build\ptx_tmp'
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null
$tempBase = Join-Path $tmpDir ([guid]::NewGuid().ToString('N'))
$ptxPath = "$tempBase.ptx"
$cubinPath = "$tempBase.cubin"
$computeArch = $Arch -replace '^sm_', 'compute_'
$savedEnvironment = @{}
try {
    foreach ($line in $compilerEnvironment) {
        if ($line -match '^([^=]+)=(.*)$') {
            $name = $Matches[1]
            $value = $Matches[2]
            $previous = [Environment]::GetEnvironmentVariable($name, 'Process')
            if ($previous -cne $value) {
                $savedEnvironment[$name] = $previous
                [Environment]::SetEnvironmentVariable($name, $value, 'Process')
            }
        }
    }
    $null = Get-Command cl.exe -CommandType Application
    if ($NvccPath) {
        $nvcc = (Resolve-Path -LiteralPath $NvccPath).Path
    } else {
        $cudaRoot = Join-Path $env:ProgramFiles 'NVIDIA GPU Computing Toolkit\CUDA'
        $nvcc = Get-ChildItem -Path (Join-Path $cudaRoot 'v12.*\bin\nvcc.exe') -File -ErrorAction SilentlyContinue |
            Sort-Object { [version]$_.Directory.Parent.Name.Substring(1) } -Descending |
            Select-Object -First 1 -ExpandProperty FullName
        if (-not $nvcc) {
            $nvcc = (Get-Command nvcc.exe -CommandType Application | Select-Object -First 1).Source
        }
    }
    Write-Host "Using $nvcc."
    $null = Invoke-Nvcc -Arguments @('-ptx', '-O3', "-arch=$computeArch", '-o', $ptxPath, $inputPath)
    $stats = Invoke-Nvcc -Arguments @('-cubin', '-O3', "-arch=$Arch", '-Xptxas=-v', '-o', $cubinPath, $inputPath)
    foreach ($line in $stats) {
        if ([string]$line -match '\b0*[1-9][0-9]*\s+bytes?\s+spill\s+(?:stores|loads)\b') {
            throw "CUDA register spills detected: $line"
        }
    }

    $bytes = [IO.File]::ReadAllBytes($ptxPath)
    $lines = [System.Collections.Generic.List[string]]::new()
    $lines.AddRange([string[]]@(
        '// SPDX-License-Identifier: Apache-2.0', '// Copyright 2026 OpsiClear Research',
        '', '#pragma once', '', '#include <cstddef>', '', 'namespace litejpeg::detail {',
        'inline constexpr unsigned char kCudaDecodePtx[] = {'
    ))
    for ($offset = 0; $offset -lt $bytes.Length; $offset += 20) {
        $last = [Math]::Min($offset + 19, $bytes.Length - 1)
        $lines.Add('    ' + ($bytes[$offset..$last] -join ', ') + ',')
    }
    $lines.AddRange([string[]]@(
        '    0', '};', 'inline constexpr size_t kCudaDecodePtxSize = sizeof(kCudaDecodePtx) - 1;',
        '} // namespace litejpeg::detail'
    ))
    New-Item -ItemType Directory -Path ([IO.Path]::GetDirectoryName($headerPath)) -Force | Out-Null
    [IO.File]::WriteAllLines($headerPath, $lines, [Text.Encoding]::ASCII)
    Write-Host "Generated $headerPath for $Arch."
}
finally {
    foreach ($name in $savedEnvironment.Keys) {
        [Environment]::SetEnvironmentVariable($name, $savedEnvironment[$name], 'Process')
    }
    [IO.File]::Delete($ptxPath)
    [IO.File]::Delete($cubinPath)
}
