param(
    [string]$CorpusDir = 'build\corpus',
    [string]$PgoGenDir = 'build\ReleasePgoGen',
    [string]$ExtremeDir = 'build\ReleaseExtreme'
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
. (Join-Path $PSScriptRoot 'find_vs.ps1')
$vsRoot = Find-Vs2022Path
$devShell = Join-Path $vsRoot 'Common7\Tools\Microsoft.VisualStudio.DevShell.dll'
$llvmBin = Join-Path $vsRoot 'VC\Tools\Llvm\x64\bin'
$vsCmake = Join-Path $vsRoot 'Common7\IDE\CommonExtensions\Microsoft\CMake'

function Get-RepoPath([string]$Path) {
    if (-not [IO.Path]::IsPathRooted($Path)) {
        $Path = Join-Path $root $Path
    }
    return [IO.Path]::GetFullPath($Path)
}

function Invoke-Checked([string]$Executable, [string[]]$Arguments) {
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Executable exited with code ${LASTEXITCODE} ($($Arguments -join ' '))."
    }
}

function Set-PgoBuild([string]$BuildDir, [string]$Generate, [string]$Profile) {
    $configure = @(
        '-S', $root, '-B', $BuildDir,
        '-DLITEJPEG_BUILD_TESTS=ON', '-DLITEJPEG_BUILD_BENCH=ON',
        "-DLITEJPEG_PGO_GENERATE=$Generate", "-DLITEJPEG_PGO_USE:FILEPATH=$Profile"
    )
    $cache = Join-Path $BuildDir 'CMakeCache.txt'
    if (Test-Path -LiteralPath $cache -PathType Leaf) {
        if (-not (Select-String -LiteralPath $cache -Quiet -Pattern '^CMAKE_CXX_COMPILER:[^=]+=(?:.*[\\/])?clang-cl(?:\.exe)?$')) {
            throw "The build at $BuildDir must be configured with clang-cl. Pass an empty build directory to configure it automatically."
        }
    }
    else {
        $clang = Join-Path $llvmBin 'clang-cl.exe'
        $linker = Join-Path $llvmBin 'lld-link.exe'
        $ninja = Join-Path $vsCmake 'Ninja\ninja.exe'
        foreach ($tool in $clang, $linker, $ninja) {
            if (-not (Test-Path -LiteralPath $tool -PathType Leaf)) {
                throw "Tool required to configure $BuildDir was not found: $tool"
            }
        }

        $nasm = Get-ChildItem -LiteralPath (Join-Path $root 'build\tools\nasm') -Filter 'nasm.exe' `
            -File -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty FullName
        if (-not $nasm) {
            $nasm = (Get-Command nasm.exe -CommandType Application -ErrorAction SilentlyContinue |
                Select-Object -First 1).Source
        }
        if (-not $nasm) {
            throw 'NASM is required to configure the build. Install nasm.exe on PATH or put it under build\tools\nasm.'
        }
        $configure += @(
            '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
            "-DCMAKE_C_COMPILER=$clang", "-DCMAKE_CXX_COMPILER=$clang", "-DCMAKE_LINKER=$linker",
            "-DCMAKE_MAKE_PROGRAM=$ninja", "-DCMAKE_ASM_NASM_COMPILER=$nasm",
            '-DLITEJPEG_NATIVE=ON', '-DLITEJPEG_ENABLE_LTO=ON'
        )
        $turboArchive = Join-Path $root 'build\tools\libjpeg-turbo-3.1.2.tar.gz'
        if (Test-Path -LiteralPath $turboArchive -PathType Leaf) {
            $configure += "-DLITEJPEG_TURBO_URL=$turboArchive"
        }
    }
    Invoke-Checked $cmake $configure
}

function Get-BuildExecutable([string]$BuildDir, [string]$Name) {
    $executable = Join-Path $BuildDir $Name
    if (-not (Test-Path -LiteralPath $executable -PathType Leaf)) {
        $executable = Join-Path (Join-Path $BuildDir 'Release') $Name
    }
    if (-not (Test-Path -LiteralPath $executable -PathType Leaf)) {
        throw "Could not find $Name in $BuildDir or its Release subdirectory."
    }
    return $executable
}

$corpusPath = Get-RepoPath $CorpusDir
if (-not (Test-Path -LiteralPath $corpusPath -PathType Container) -and $CorpusDir -eq 'build\corpus') {
    $fallbackCorpus = Get-RepoPath 'build\Release\corpus'
    if (Test-Path -LiteralPath $fallbackCorpus -PathType Container) {
        $corpusPath = $fallbackCorpus
    }
}
$pgoGenPath = Get-RepoPath $PgoGenDir
$extremePath = Get-RepoPath $ExtremeDir
if (-not (Test-Path -LiteralPath $corpusPath -PathType Container)) {
    throw "Corpus directory not found: $corpusPath"
}
if ($pgoGenPath.TrimEnd('\', '/') -eq $extremePath.TrimEnd('\', '/')) {
    throw 'PgoGenDir and ExtremeDir must be different directories.'
}
if (-not (Test-Path -LiteralPath $devShell -PathType Leaf)) {
    throw "Visual Studio DevShell not found: $devShell"
}

Import-Module $devShell
Enter-VsDevShell -VsInstallPath $vsRoot -SkipAutomaticLocation -DevCmdArguments '-arch=amd64 -host_arch=amd64'
$cmake = Join-Path $vsCmake 'CMake\bin\cmake.exe'
if (-not (Test-Path -LiteralPath $cmake -PathType Leaf)) {
    $cmake = (Get-Command cmake.exe -CommandType Application | Select-Object -First 1).Source
}
$profdata = (Get-Command llvm-profdata.exe -CommandType Application -ErrorAction SilentlyContinue |
    Select-Object -First 1).Source
if (-not $profdata) {
    $profdata = Join-Path $llvmBin 'llvm-profdata.exe'
}
if (-not (Test-Path -LiteralPath $profdata -PathType Leaf)) {
    throw "llvm-profdata.exe not found on PATH or at $profdata."
}

$rawDir = Join-Path $root 'build\pgo_raw'
$mergedProfile = Join-Path $root 'build\pgo_merged.profdata'
New-Item -ItemType Directory -Path $rawDir -Force | Out-Null
Get-ChildItem -LiteralPath $rawDir -File -Force -Filter '*.profraw' |
    ForEach-Object { Remove-Item -LiteralPath $_.FullName -Force }

Set-PgoBuild $pgoGenPath 'ON' ''
Invoke-Checked $cmake @('--build', $pgoGenPath, '--config', 'Release', '--parallel')
$correctness = Get-BuildExecutable $pgoGenPath 'litejpeg_test_correctness.exe'
$bench = Get-BuildExecutable $pgoGenPath 'litejpeg_bench.exe'
$previousProfileFile = [Environment]::GetEnvironmentVariable('LLVM_PROFILE_FILE', 'Process')
try {
    $env:LLVM_PROFILE_FILE = Join-Path $rawDir 'pgo_%p_%m.profraw'
    Invoke-Checked $correctness @($corpusPath)
    foreach ($mode in '--1t-suite', '--fast-modes', '--mt', '--efficiency', '--traffic') {
        Invoke-Checked $bench @($corpusPath, $mode)
    }
}
finally {
    [Environment]::SetEnvironmentVariable('LLVM_PROFILE_FILE', $previousProfileFile, 'Process')
}

$rawProfiles = @(Get-ChildItem -LiteralPath $rawDir -File -Filter '*.profraw' |
    Select-Object -ExpandProperty FullName)
if ($rawProfiles.Count -eq 0) {
    throw "No raw LLVM profiles were generated in $rawDir."
}
Invoke-Checked $profdata (@('merge', '-o', $mergedProfile) + $rawProfiles)

Set-PgoBuild $extremePath 'OFF' $mergedProfile
$warnings = @(& {
    # Capture native stderr without letting Windows PowerShell turn it into terminating errors.
    $ErrorActionPreference = 'Continue'
    & $cmake --build $extremePath --config Release --clean-first --parallel 2>&1 | ForEach-Object {
        $line = [string]$_
        Write-Host $line
        if ($line -match '\bwarning(?:\s+[A-Z]+[0-9]+)?:' -and $line -notmatch '^\s*CMake Warning\b') {
            $line
        }
    }
    if ($LASTEXITCODE -ne 0) {
        throw "ReleaseExtreme build exited with code $LASTEXITCODE."
    }
})
if ($warnings.Count -gt 0) {
    throw "ReleaseExtreme build emitted $($warnings.Count) compiler warning(s)."
}

Invoke-Checked (Get-BuildExecutable $extremePath 'litejpeg_test_correctness.exe') @($corpusPath)
Invoke-Checked (Get-BuildExecutable $extremePath 'litejpeg_test_durability.exe') @($corpusPath)
