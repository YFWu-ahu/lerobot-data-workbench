[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [string] $LeRobotWheel,
    [Parameter(Mandatory)]
    [string] $OutputRoot,
    [string] $Uv = 'uv',
    [string] $PythonArchive,
    [switch] $Offline,
    [switch] $NoZip
)

$ErrorActionPreference = 'Stop'
$wheel = Get-Item -LiteralPath $LeRobotWheel
if ($wheel.Name -ne 'lerobot-0.7.2-py3-none-any.whl') {
    throw 'Provide the LeRobot 0.7.2 wheel used by the desktop editor.'
}
$tool = Split-Path -Parent $PSScriptRoot
$compiler = Join-Path $env:SystemRoot 'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
if (-not (Test-Path -LiteralPath $compiler)) {
    throw 'The Windows .NET Framework 4.x C# compiler is required to build the launcher.'
}
New-Item -ItemType Directory -Path $OutputRoot -Force | Out-Null
$output = (Resolve-Path -LiteralPath $OutputRoot).Path
$bundle = Join-Path $output 'LeRobotPostprocess-v0.3.2'
$archive = Join-Path $output 'LeRobotPostprocess-v0.3.2-Windows-x64.zip'
if ((Test-Path -LiteralPath $bundle) -or (Test-Path -LiteralPath $archive)) {
    throw 'Choose a fresh output directory to preserve the existing release.'
}
if (-not $PythonArchive) {
    if ($Offline) { throw 'Supply the Python embeddable ZIP for an offline build.' }
    $PythonArchive = Join-Path $output 'python-3.12.10-embed-amd64.zip'
    if (-not (Test-Path -LiteralPath $PythonArchive)) {
        Invoke-WebRequest -Uri 'https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip' -OutFile $PythonArchive
    }
}
$pythonHash = '4ACBED6DD1C744B0376E3B1CF57CE906F9DC9E95E68824584C8099A63025A3C3'
if ((Get-FileHash -LiteralPath $PythonArchive -Algorithm SHA256).Hash -ne $pythonHash) {
    throw 'The CPython embeddable ZIP checksum does not match.'
}

$runtime = Join-Path $bundle 'runtime'
Expand-Archive -LiteralPath $PythonArchive -DestinationPath $runtime
@('python312.zip', '.', 'packages', 'app', 'import site') |
    Set-Content -LiteralPath (Join-Path $runtime 'python312._pth') -Encoding ascii
$packages = Join-Path $runtime 'packages'
$python = Join-Path $runtime 'python.exe'
$dependencies = Join-Path $PSScriptRoot 'requirements-windows.txt'
$options = @('--index', 'https://download.pytorch.org/whl/cpu', '--index-strategy', 'unsafe-best-match')
if ($Offline) { $options += '--offline' }
& $Uv pip install --python $python --target $packages --no-deps @options -r $dependencies $wheel.FullName
if ($LASTEXITCODE -ne 0) { throw 'Installing the runtime dependencies failed.' }

$app = Join-Path $runtime 'app/tools/lerobot_postprocess_v03'
$desktop = Join-Path $app 'desktop'
New-Item -ItemType Directory -Path $desktop -Force | Out-Null
foreach ($file in '__init__.py', 'edits.py', 'export.py', 'lineage.py', 'media.py', 'partition.py', 'source.py', 'quality.py', 'returns.py', 'review.py', 'manager.py') {
    Copy-Item -LiteralPath (Join-Path $tool $file) -Destination $app
}
Get-ChildItem -LiteralPath (Join-Path $tool 'desktop') -File | Where-Object { $_.Extension -in '.py','.svg','.qss' } | Copy-Item -Destination $desktop

# Make the CPU wheel's app-local C++ runtime available to the Qt and Arrow DLLs as well.
Get-ChildItem -LiteralPath (Join-Path $packages 'torch/lib') -File |
    Where-Object { $_.Name -match '^(msvcp140.*|concrt140|vcomp140)\.dll$' } |
    Copy-Item -Destination $runtime

$icon = Join-Path $desktop 'app.ico'
& $python -B (Join-Path $PSScriptRoot 'make-icon.py') $icon
if ($LASTEXITCODE -ne 0) { throw 'Generating the application icon failed.' }
$launcher = Join-Path $bundle 'LeRobotPostprocess.exe'
& $compiler /nologo /codepage:65001 /target:winexe /platform:x64 /optimize+ '/reference:System.Windows.Forms.dll' "/win32icon:$icon" "/out:$launcher" (Join-Path $PSScriptRoot 'Launcher.cs')
if ($LASTEXITCODE -ne 0) { throw 'Building the desktop launcher failed.' }

Copy-Item -LiteralPath (Join-Path $PSScriptRoot '使用说明.txt') -Destination $bundle
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'THIRD-PARTY.txt') -Destination $bundle
$projectLicense = Join-Path (Split-Path -Parent (Split-Path -Parent $tool)) 'LICENSE'
Copy-Item -LiteralPath $projectLicense -Destination (Join-Path $bundle 'LICENSE.txt')
& $python -B -c "from PySide6.QtWidgets import QApplication; from lerobot import __version__; from tools.lerobot_postprocess_v03.export import export_dataset; assert __version__ == '0.7.2'; print('Bundled desktop and export imports OK.')"
if ($LASTEXITCODE -ne 0) { throw 'The packaged interpreter could not load the desktop and exporter.' }
if (-not $NoZip) {
    & $python -B (Join-Path $PSScriptRoot 'archive-release.py') $bundle $archive
    if ($LASTEXITCODE -ne 0) { throw 'Creating the distribution ZIP failed.' }
}
Write-Output $launcher
