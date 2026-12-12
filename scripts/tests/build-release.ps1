# Run with Windows PowerShell. Exercises the real packager without Cargo, DXC or NSIS.
$ErrorActionPreference = 'Stop'
$temp = [IO.Path]::GetTempPath()
$fixture = Join-Path $temp ('vodka-package-' + [guid]::NewGuid().ToString('N'))
$packager = Join-Path $fixture 'scripts\build-release.ps1'
$target = Join-Path $fixture 'target'

function Set-FixtureFile([string]$Name, [string]$Content) {
    $path = Join-Path $fixture $Name
    [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($path))
    [IO.File]::WriteAllText($path, $Content)
}

# No commits needed. Leave status to Git so the test exercises its real porcelain output.
function git {
    if ($args[2] -eq 'rev-parse') { return 'a' * 40 }
    & git.exe @args
}

function Assert-PackageFailure([string]$Pattern) {
    try {
        & $packager -TargetDir $target -SkipBuild -SkipInstaller
    } catch {
        if ($_.Exception.Message -notmatch $Pattern) { throw }
        return
    }
    throw "Expected packaging to fail with '$Pattern'."
}

try {
    [void][IO.Directory]::CreateDirectory((Split-Path -Parent $packager))
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot '..\build-release.ps1') -Destination $packager
    foreach ($file in @('LICENSE', 'README.md', 'scripts/get-runtimes.ps1', 'crates/larp-ultrawide/CREDITS.txt',
        'crates/larp-gpu/d3d12ma/LICENSE.txt', 'crates/larp-gpu/d3d12ma/NOTICES.txt')) {
        Set-FixtureFile $file 'fixture'
    }
    $package = 'name = "larp-launcher"' + "`n" + 'version = "1.2.3"'
    $lock = 'launcher/src-tauri/Cargo.lock'
    Set-FixtureFile 'launcher/src-tauri/Cargo.toml' "[package]`n$package"
    Set-FixtureFile $lock "version = 4`n[[package]]`n$package"
    Set-FixtureFile 'launcher/package.json' '{"version":"1.2.3"}'
    Set-FixtureFile 'launcher/src-tauri/tauri.conf.json' '{"version":"1.2.3"}'
    Set-FixtureFile 'CHANGELOG.md' "## Unreleased`n## 1.2.3 - Example"
    $rust = 'crates/larp-gpu/src/shader_replace.rs'
    $list = 'const RETIRED: &[&str] = &['
    Set-FixtureFile $rust ($list + " // ignored`n" + '"aaaaaaaaaaaaaaaa.pixel",];')
    foreach ($shader in 'aaaaaaaaaaaaaaaa.pixel', 'bbbbbbbbbbbbbbbb.compute') {
        Set-FixtureFile "shaders/replace/$shader.hlsl" 'fixture'
        Set-FixtureFile "target/shader-replace/$shader.dxil" ('0' * 32)
    }
    $id = 'VODKA-BUILD-ID:aaaaaaaaaaaa-20260101000000;'
    Set-FixtureFile 'target/x86_64-pc-windows-msvc/release/vodka.exe' $id
    Set-FixtureFile 'target/launcher/release/larp-launcher.exe' $id
    & git.exe init --quiet $fixture
    if ($LASTEXITCODE) { throw 'Fixture git init failed.' }
    # Ignore only the baseline files and outputs. New inputs must remain visible.
    $baseline = Get-ChildItem -LiteralPath $fixture -Recurse -File |
        ForEach-Object { $_.FullName.Substring($fixture.Length).Replace('\', '/') }
    Set-FixtureFile '.git/info/exclude' (($baseline + '/dist/') -join "`n")
    foreach ($i in 1..7) { Set-FixtureFile "launcher/src-tauri/icons/icon-$i.png" 'draft' }
    Set-FixtureFile 'dist/VODKA-Setup.exe' 'old installer'
    Set-FixtureFile 'dist/vodka-win64.zip' 'old zip'
    Set-FixtureFile 'dist/vodka-win64/README.md' 'old folder'
    $setup = Join-Path $fixture 'dist\VODKA-Setup.exe'
    $zip = Join-Path $fixture 'dist\vodka-win64.zip'
    $handle = [IO.File]::Open($setup, 'Open', 'Read', 'None')
    try { Assert-PackageFailure 'VODKA-Setup\.exe' } finally { $handle.Dispose() }
    if ([IO.File]::ReadAllText($zip) -ne 'old zip') { throw 'Published zip with locked installer.' }
    if ([IO.File]::ReadAllText((Join-Path $fixture 'dist\vodka-win64\README.md')) -ne 'old folder') {
        throw 'Did not restore the previous folder with locked installer.'
    }
    & $packager -TargetDir $target -SkipBuild -SkipInstaller
    if (Test-Path -LiteralPath $setup) { throw 'Stale installer survived.' }
    $sums = [IO.File]::ReadAllText((Join-Path $fixture 'dist\SHA256SUMS.txt')).Trim()
    if ($sums -ne "$((Get-FileHash -LiteralPath $zip).Hash)  vodka-win64.zip") { throw 'Incorrect sums.' }
    $archive = [IO.Compression.ZipFile]::OpenRead($zip)
    try {
        $shaders = @($archive.Entries.FullName -like 'shader-replace/*')
        if ($shaders.Count -ne 1 -or $shaders[0] -ne 'shader-replace/bbbbbbbbbbbbbbbb.compute.dxil') {
            throw "Unexpected packaged shaders: $shaders"
        }
    } finally { $archive.Dispose() }

    Set-FixtureFile $lock ("[[package]]`n$package" -replace '1\.2\.3', '1.2.4')
    Assert-PackageFailure 'Versions disagree: .*Cargo\.lock=1\.2\.4'
    Set-FixtureFile $lock ("[[package]]`n$package" -replace 'larp-launcher', 'other')
    Assert-PackageFailure 'Expected one larp-launcher package'
    Set-FixtureFile $lock "[[package]]`n$package"
    Set-FixtureFile 'launcher/package.json' '{}'
    Assert-PackageFailure 'Versions disagree'
    Set-FixtureFile 'launcher/package.json' '{"version":"1.2.3"}'
    foreach ($bad in 'missing', "$list];", ($list + '"aaaaaaaaaaaaaaaa.pixel", UNKNOWN];')) {
        Set-FixtureFile $rust $bad
        Assert-PackageFailure 'RETIRED'
    }
    Set-FixtureFile $rust ($list + '"aaaaaaaaaaaaaaaa.pixel"];')
    Set-FixtureFile 'launcher/src-tauri/icons/icon-8.png' 'unexpected'
    Assert-PackageFailure '\?\? launcher/src-tauri/icons/icon-8\.png'
    Remove-Item -LiteralPath (Join-Path $fixture 'launcher/src-tauri/icons/icon-8.png')
    Set-FixtureFile 'shaders/replace/local.hlsli' 'untracked'
    Assert-PackageFailure '\?\? shaders/replace/local\.hlsli'
    Set-FixtureFile 'target/shader-replace/bbbbbbbbbbbbbbbb.compute.dxil' ('1' * 32)
    & $packager -TargetDir $target -SkipBuild -SkipInstaller -AllowDirty
    Write-Host 'Release packaging checks passed.'
} finally {
    if ((Test-Path -LiteralPath $fixture) -and (Resolve-Path -LiteralPath $fixture).ProviderPath -eq $fixture -and
        $fixture.StartsWith($temp, [StringComparison]::OrdinalIgnoreCase)) {
        Remove-Item -LiteralPath $fixture -Recurse -Force
    }
}
