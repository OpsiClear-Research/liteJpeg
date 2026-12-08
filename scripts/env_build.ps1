param(
    [ValidateSet("Release", "Debug", "RelWithDebInfo")]
    [string]$BuildType = "Release",
    [switch]$EnableUBSan,
    [switch]$EnableASan,
    [switch]$Native,
    [string]$BuildDir = ""
)

$ErrorActionPreference = "Stop"

$RootDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if ([string]::IsNullOrWhiteSpace($BuildDir)) {
    $BuildDir = Join-Path $RootDir "build\$BuildType"
} elseif (-not [System.IO.Path]::IsPathRooted($BuildDir)) {
    $BuildDir = Join-Path $RootDir $BuildDir
}

# 1. Ensure portable NASM 2.16.03 is present in build/tools/nasm
$NasmToolsDir = Join-Path $RootDir "build\tools\nasm"
$NasmExe = Get-ChildItem -Path $NasmToolsDir -Filter "nasm.exe" -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $NasmExe) {
    Write-Host "[liteJpeg] Downloading portable NASM 2.16.03..."
    New-Item -ItemType Directory -Force -Path $NasmToolsDir | Out-Null
    $NasmZip = Join-Path $NasmToolsDir "nasm-2.16.03-win64.zip"
    $NasmUrl = "https://www.nasm.us/pub/nasm/releasebuilds/2.16.03/win64/nasm-2.16.03-win64.zip"
    & curl.exe -fL --retry 3 -o $NasmZip $NasmUrl
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to download NASM from $NasmUrl (exit $LASTEXITCODE)"
    }
    Expand-Archive -Path $NasmZip -DestinationPath $NasmToolsDir -Force
    Remove-Item $NasmZip -Force -ErrorAction SilentlyContinue
    $NasmExe = Get-ChildItem -Path $NasmToolsDir -Filter "nasm.exe" -Recurse | Select-Object -First 1
    if (-not $NasmExe) {
        throw "nasm.exe not found after extracting archive in $NasmToolsDir"
    }
}
$NasmPathForward = $NasmExe.FullName -replace '\\', '/'
Write-Host "[liteJpeg] Using NASM: $NasmPathForward"

# 2. Locate VS2022 toolchain paths
. (Join-Path $PSScriptRoot 'find_vs.ps1')
$VsRoot = Find-Vs2022Path
$Vcvars = Join-Path $VsRoot "VC\Auxiliary\Build\vcvars64.bat"
$ClangCl = (Join-Path $VsRoot "VC\Tools\Llvm\x64\bin\clang-cl.exe") -replace '\\', '/'
$LldLink = (Join-Path $VsRoot "VC\Tools\Llvm\x64\bin\lld-link.exe") -replace '\\', '/'
$CmakeExe = Join-Path $VsRoot "Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
$NinjaExe = (Join-Path $VsRoot "Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe") -replace '\\', '/'

if (-not (Test-Path $Vcvars)) { throw "vcvars64.bat not found at $Vcvars" }
if (-not (Test-Path $ClangCl)) { throw "clang-cl.exe not found at $ClangCl" }
if (-not (Test-Path $CmakeExe)) { throw "cmake.exe not found at $CmakeExe" }

# 2b. Cache libjpeg-turbo 3.1.2 archive locally once so multiple build dirs don't re-download
$TurboTar = Join-Path $RootDir "build\tools\libjpeg-turbo-3.1.2.tar.gz"
if (-not (Test-Path $TurboTar)) {
    Write-Host "[liteJpeg] Downloading libjpeg-turbo 3.1.2 source archive..."
    $TurboUrl = "https://github.com/libjpeg-turbo/libjpeg-turbo/archive/refs/tags/3.1.2.tar.gz"
    & curl.exe -fL --retry 3 -o $TurboTar $TurboUrl
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to download libjpeg-turbo from $TurboUrl (exit $LASTEXITCODE)"
    }
}
$TurboTarForward = $TurboTar -replace '\\', '/'

$UbsanVal = if ($EnableUBSan) { "ON" } else { "OFF" }
$AsanVal = if ($EnableASan) { "ON" } else { "OFF" }
$NativeVal = if ($Native) { "ON" } else { "OFF" }

$ConfigureCmd = "`"$CmakeExe`" -G Ninja -S `"$RootDir`" -B `"$BuildDir`" " +
    "-DCMAKE_BUILD_TYPE=$BuildType " +
    "-DCMAKE_C_COMPILER=`"$ClangCl`" " +
    "-DCMAKE_CXX_COMPILER=`"$ClangCl`" " +
    "-DCMAKE_LINKER=`"$LldLink`" " +
    "-DCMAKE_MAKE_PROGRAM=`"$NinjaExe`" " +
    "-DCMAKE_ASM_NASM_COMPILER=`"$NasmPathForward`" " +
    "-DLITEJPEG_TURBO_URL=`"$TurboTarForward`" " +
    "-DLITEJPEG_ENABLE_UBSAN=$UbsanVal " +
    "-DLITEJPEG_ENABLE_ASAN=$AsanVal " +
    "-DLITEJPEG_NATIVE=$NativeVal"

$BuildCmd = "`"$CmakeExe`" --build `"$BuildDir`" --parallel"

Write-Host "[liteJpeg] Configuring ($BuildType, UBSan=$UbsanVal, ASan=$AsanVal, Native=$NativeVal)..."
$FullCmd = "`"$Vcvars`" && $ConfigureCmd && $BuildCmd"
& cmd.exe /c $FullCmd
if ($LASTEXITCODE -ne 0) {
    throw "CMake configure/build failed with exit code $LASTEXITCODE"
}
Write-Host "[liteJpeg] Build succeeded in $BuildDir"
