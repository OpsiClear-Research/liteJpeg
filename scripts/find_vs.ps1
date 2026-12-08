function Find-Vs2022Path {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (Test-Path -LiteralPath $vswhere -PathType Leaf) {
        $detected = @(& $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null)
        if ($LASTEXITCODE -eq 0 -and $detected -and (Test-Path -LiteralPath $detected[0] -PathType Container)) {
            return $detected[0]
        }
    }
    foreach ($edition in 'Community', 'Enterprise', 'Professional', 'BuildTools') {
        $candidate = Join-Path $env:ProgramFiles "Microsoft Visual Studio\2022\$edition"
        if (Test-Path -LiteralPath $candidate -PathType Container) {
            return $candidate
        }
    }
    throw 'Visual Studio 2022 installation with VC++ tools was not found.'
}
