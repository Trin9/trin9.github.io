param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string] $File,
    [switch] $Local
)

$ErrorActionPreference = 'Stop'
$nodePath = Join-Path $PSScriptRoot '.tools/node-path'
$javaPath = Join-Path $PSScriptRoot '.tools/java-path'
$node = if (Test-Path -LiteralPath $nodePath) { (Get-Content -LiteralPath $nodePath -Raw).Trim() } else { 'node' }
$arguments = @((Join-Path $PSScriptRoot 'scripts/publish.mjs'), $File)
if ($Local) { $arguments += '--local' }

$previousJava = $env:PLANTUML_JAVA
try {
    if (!$previousJava -and (Test-Path -LiteralPath $javaPath)) {
        $env:PLANTUML_JAVA = (Get-Content -LiteralPath $javaPath -Raw).Trim()
    }
    & $node @arguments
    $result = $LASTEXITCODE
} finally {
    $env:PLANTUML_JAVA = $previousJava
}
exit $result
