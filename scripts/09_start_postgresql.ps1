$ErrorActionPreference = 'Stop'
$projectPath = Split-Path -Parent $PSScriptRoot
$pgCtl = Join-Path $projectPath 'tools\postgresql-17.12\pgsql\bin\pg_ctl.exe'
$cluster = Join-Path $projectPath 'data\postgresql\cluster'
$serverLog = Join-Path $projectPath 'data\postgresql\server.log'
if (-not (Test-Path -LiteralPath $pgCtl) -or -not (Test-Path -LiteralPath (Join-Path $cluster 'PG_VERSION'))) {
    throw '需要先准备项目的便携 PostgreSQL 和数据库目录。'
}
& $pgCtl -D $cluster status
if ($LASTEXITCODE -ne 0) {
    & $pgCtl -D $cluster -l $serverLog -w start
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
