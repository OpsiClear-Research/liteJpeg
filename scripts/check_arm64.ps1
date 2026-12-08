param([string]$BuildDir = 'build\arm64_check')

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
. (Join-Path $PSScriptRoot 'find_vs.ps1')
$vsRoot = Find-Vs2022Path
$devShell = Join-Path $vsRoot 'Common7\Tools\Microsoft.VisualStudio.DevShell.dll'
$clang = Join-Path $vsRoot 'VC\Tools\Llvm\x64\bin\clang-cl.exe'
if (-not (Test-Path -LiteralPath $clang -PathType Leaf)) {
    $clangCmd = Get-Command clang-cl.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($clangCmd) { $clang = $clangCmd.Source }
}
foreach ($tool in $devShell, $clang) {
    if (-not (Test-Path -LiteralPath $tool -PathType Leaf)) {
        throw "Visual Studio tool not found: $tool"
    }
}

$cmake = (Get-Content -Raw -LiteralPath (Join-Path $root 'CMakeLists.txt')) -replace '(?m)#[^\r\n]*', ''
$processorBranch = [regex]::Match($cmake, '(?im)^\s*if\s*\(\s*CMAKE_SYSTEM_PROCESSOR\b')
if (-not $processorBranch.Success) {
    throw 'Could not find the CMAKE_SYSTEM_PROCESSOR branch in CMakeLists.txt.'
}
$coreSources = [regex]::Match($cmake.Substring(0, $processorBranch.Index),
    '(?ims)^\s*set\s*\(\s*LJ_CORE_SOURCES\s+(?<sources>[^)]+)\)')
if (-not $coreSources.Success) {
    throw 'Could not find the LJ_CORE_SOURCES list before the processor branch.'
}
$sourceList = $coreSources.Groups['sources'].Value.Trim()
if (-not $sourceList) {
    throw 'The LJ_CORE_SOURCES list is empty.'
}
$sources = @($sourceList -split '\s+') + 'src/kernels/arm/neon_kernels.cpp'

# This compile-only check uses the SDK headers from the x64 developer environment.
# clang-cl selects ARM64 code generation with --target.
Import-Module $devShell
Enter-VsDevShell -VsInstallPath $vsRoot -SkipAutomaticLocation -DevCmdArguments '-arch=amd64 -host_arch=amd64'
$outputDir = Join-Path $root $BuildDir

Push-Location -LiteralPath $root
try {
    foreach ($source in $sources) {
        $source = $source.Trim('"')
        if ($source -notmatch '^src/(?:[\w.-]+/)*[\w.-]+\.cpp$' -or
            $source -match '(?:^|/)\.\.?/' -or -not (Test-Path -LiteralPath $source -PathType Leaf)) {
            throw "Invalid or missing CMake source: $source"
        }
        $objectPath = Join-Path $outputDir ([IO.Path]::ChangeExtension($source, '.obj'))
        New-Item -ItemType Directory -Path ([IO.Path]::GetDirectoryName($objectPath)) -Force | Out-Null
        Write-Host "Compiling $source for ARM64."
        $diagnostics = @(& {
            $ErrorActionPreference = 'Continue'
            & $clang /nologo -Iinclude -Isrc /EHsc /clang:-std=c++20 --target=aarch64-pc-windows-msvc `
                /O2 /W4 /WX -DLITEJPEG_STATIC=1 -DLITEJPEG_HAS_ARM_NEON=1 /c $source "/Fo$objectPath" 2>&1 |
                ForEach-Object {
                    $line = [string]$_
                    Write-Host $line
                    $line
                }
            if ($LASTEXITCODE -ne 0) {
                throw "ARM64 compilation of $source failed with exit code $LASTEXITCODE."
            }
        })
        if ($diagnostics -match '\bwarning(?:\s+[A-Z]+[0-9]+)?:') {
            throw "ARM64 compilation of $source emitted a warning."
        }
    }
}
finally {
    Pop-Location
}
