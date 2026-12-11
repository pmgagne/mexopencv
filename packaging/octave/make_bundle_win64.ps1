<#
.SYNOPSIS
    Package the built Octave MEX files for Windows as a relocatable zip.

.DESCRIPTION
    Windows counterpart of make_bundle_macos.sh. It does not build anything: build
    OpenCV and mexopencv first (see README.md, "Build on Windows with Octave"),
    then run this script. It stages

        +cv/, +mexopencv/                        the .m files and the .mex files
                                                 (core and contrib; +cv comes
                                                 from dist\octave-windows-x86_64)
        lib/                                     the OpenCV DLLs and the OpenCV
                                                 applications (opencv_version.exe, ...)
        mexopencv_setup.m, Contents.m, LICENSE, README.md, BUILD_INFO.txt

    in a scratch directory and writes
    <OutDir>\mexopencv-<opencv>-octave-<octave>-windows-<arch>.zip.
    The files in the repository are never modified.

    Windows has no rpath: mexopencv_setup.m puts the bundle's lib folder on the
    PATH of the Octave session, which is how the MEX files find the OpenCV DLLs.

    The bundle is only usable with the same Octave version (MinGW-w64): the
    MEX files and the OpenCV DLLs also load Octave's own DLLs (libstdc++,
    libhdf5, liboctmex, ...). See BUILD_INFO.txt inside.

    After zipping, the script unpacks the zip in a temporary folder and loads
    it in a fresh Octave whose PATH has no reference to the build tree. Use
    -SkipTest to skip that check.

.PARAMETER OctaveRoot
    Octave installation directory. Default: the latest
    "C:\Program Files\GNU Octave\Octave-*".

.PARAMETER OutDir
    Output directory. Default: packaging\octave\dist.

.PARAMETER DistDir
    The mexopencv build output, with its +cv folder. Default:
    dist\octave-windows-x86_64.

.PARAMETER SkipTest
    Do not unpack and load the finished zip in a fresh Octave.

.EXAMPLE
    powershell -File packaging\octave\make_bundle_win64.ps1
#>
[CmdletBinding()]
param(
    [string]$OctaveRoot,
    [string]$OutDir,
    [string]$DistDir,
    [switch]$SkipTest
)

$ErrorActionPreference = 'Stop'

function Stop-Bundle([string]$Message) {
    throw "error: $Message"
}

$here = $PSScriptRoot
$root = (Resolve-Path (Join-Path $here '..\..')).Path
$dist = Join-Path $root 'dist\opencv-windows-x86_64'
if (-not $OutDir) { $OutDir = Join-Path $here 'dist' }
# $dist is OpenCV's install prefix; $distDir is the mexopencv build output
if (-not $DistDir) { $DistDir = Join-Path $root 'dist\octave-windows-x86_64' }

# --- Octave (MinGW-w64) ---------------------------------------------------
if (-not $OctaveRoot) {
    $OctaveRoot = Get-ChildItem 'C:\Program Files\GNU Octave' -Directory -Filter 'Octave-*' -ErrorAction SilentlyContinue |
        Sort-Object { [version]($_.Name -replace '^Octave-', '') } -Descending |
        Select-Object -First 1 -ExpandProperty FullName
}
if (-not $OctaveRoot -or -not (Test-Path $OctaveRoot)) {
    Stop-Bundle 'GNU Octave not found. Pass -OctaveRoot <dir>.'
}
$octBin = Join-Path $OctaveRoot 'mingw64\bin'
$octaveCli = Join-Path $octBin 'octave-cli.exe'
$octaveConfig = Join-Path $octBin 'octave-config.exe'
$objdump = Join-Path $octBin 'objdump.exe'
foreach ($t in $octaveCli, $octaveConfig, $objdump) {
    if (-not (Test-Path $t)) { Stop-Bundle "$t not found. Expected an Octave for Windows (MinGW-w64) installation." }
}
$octVersion = (& $octaveConfig -v).Trim()
$hostType = (& $octaveConfig -p CANONICAL_HOST_TYPE).Trim()
$arch = ($hostType -split '-')[0]

# --- OpenCV install -------------------------------------------------------
$cvBin = Join-Path $dist 'x64\mingw\bin'
$pc = Join-Path $dist 'x64\mingw\lib\pkgconfig\opencv5.pc'
if (-not (Test-Path $pc)) { Stop-Bundle "$pc not found (build OpenCV first)" }
$cvVersion = ((Select-String -Path $pc -Pattern '^Version:\s*(\S+)').Matches[0].Groups[1].Value)
$cvDlls = 'libopencv_world510.dll', 'libopencv_img_hash510.dll', 'opencv_videoio_ffmpeg510_64.dll'
foreach ($d in $cvDlls) {
    if (-not (Test-Path (Join-Path $cvBin $d))) { Stop-Bundle "$cvBin\$d not found (build OpenCV first)" }
}
# The programs of OpenCV's apps/ folder (BUILD_opencv_apps=ON). Which ones are
# built depends on the OpenCV modules, so ship all, and require opencv_version.
$cvApps = @(Get-ChildItem $cvBin -Filter 'opencv_*.exe' -File)
if (-not ($cvApps | Where-Object { $_.Name -eq 'opencv_version.exe' })) {
    Stop-Bundle "$cvBin\opencv_version.exe not found (build OpenCV with BUILD_opencv_apps=ON)"
}

# --- the build must exist -------------------------------------------------
# The core and the contrib files are in the same folder: count the MEX files
# of each, from their sources.
$distCv = Join-Path $DistDir '+cv'
if (-not (Test-Path $distCv)) { Stop-Bundle "$distCv not found. Build mexopencv first (see README.md)" }
function Measure-Built([string]$Sources) {
    @(Get-ChildItem (Join-Path $root $Sources) -Filter '*.cpp' -File |
        Where-Object { $_.Extension -eq '.cpp' -and (Test-Path (Join-Path $distCv ($_.BaseName + '.mex'))) }).Count
}
$nCore = Measure-Built 'src\opencv\+cv'
$nContrib = Measure-Built 'src\opencv-contrib\+cv'
if ($nCore -eq 0) { Stop-Bundle "no MEX files in $distCv. Build mexopencv first (see README.md)" }
if ($nContrib -eq 0) { Stop-Bundle "no opencv_contrib MEX files in $distCv. Build with 'opencv_contrib', true" }

$name = "mexopencv-$cvVersion-octave-$octVersion-windows-$arch"
$stageRoot = Join-Path ([IO.Path]::GetTempPath()) ("mexopencv-bundle-" + [guid]::NewGuid().ToString('N'))
$stage = Join-Path $stageRoot $name
$testRoot = $null

try {
    New-Item -ItemType Directory -Force (Join-Path $stage 'lib'), $OutDir | Out-Null
    Write-Host "Staging $name ($nCore core + $nContrib contrib MEX files)"

    # runtime files only: .m and .mex, without tests or sources
    function Copy-Package([string]$Source, [string]$Destination) {
        $src = (Resolve-Path $Source).Path
        Get-ChildItem $src -Recurse -File | Where-Object {
            ($_.Extension -in '.m', '.mex') -and ($_.FullName.Substring($src.Length) -notmatch '\\\+test\\')
        } | ForEach-Object {
            $rel = $_.FullName.Substring($src.Length).TrimStart('\')
            $target = Join-Path $Destination $rel
            New-Item -ItemType Directory -Force (Split-Path $target) | Out-Null
            Copy-Item $_.FullName $target
        }
    }
    Copy-Package $distCv (Join-Path $stage '+cv')
    Copy-Package (Join-Path $root '+mexopencv') (Join-Path $stage '+mexopencv')
    foreach ($f in 'Contents.m', 'LICENSE', 'README.md') { Copy-Item (Join-Path $root $f) $stage }
    Copy-Item (Join-Path $here 'mexopencv_setup.m') $stage

    # OpenCV DLLs (the FFmpeg plugin is loaded from the folder of the world DLL)
    foreach ($d in $cvDlls) { Copy-Item (Join-Path $cvBin $d) (Join-Path $stage 'lib') }
    # OpenCV applications, next to the DLLs they load (lib is on the PATH of the session)
    foreach ($a in $cvApps) { Copy-Item $a.FullName (Join-Path $stage 'lib') }

    # --- every DLL the binaries import must be found somewhere ------------
    # Windows has no rpath, so an import is resolved at run time from the PATH
    # (the bundle's lib, Octave's bin) or from the system. Fail now if a
    # binary needs something else, for example a DLL from the build tree.
    $system = Join-Path $env:SystemRoot 'System32'
    $inBundle = @{}
    Get-ChildItem (Join-Path $stage 'lib') -Filter '*.dll' | ForEach-Object { $inBundle[$_.Name.ToLower()] = $true }
    $fromOctave = @{}
    $missing = @{}
    $binaries = Get-ChildItem $stage -Recurse -File | Where-Object { $_.Extension -in '.mex', '.dll', '.exe' }
    foreach ($b in $binaries) {
        $imports = & $objdump -p $b.FullName | Select-String 'DLL Name:\s*(\S+)' | ForEach-Object { $_.Matches[0].Groups[1].Value }
        foreach ($imp in $imports) {
            $key = $imp.ToLower()
            if ($inBundle.ContainsKey($key) -or $key -like 'api-ms-win-*') { continue }
            if (Test-Path (Join-Path $octBin $imp)) { $fromOctave[$key] = $imp; continue }
            if (Test-Path (Join-Path $system $imp)) { continue }
            $missing[$imp] = $b.Name
        }
    }
    if ($missing.Count -gt 0) {
        $list = ($missing.GetEnumerator() | ForEach-Object { "  $($_.Key) (needed by $($_.Value))" }) -join "`n"
        Stop-Bundle "these DLLs are not in the bundle, in Octave or in System32:`n$list"
    }

    @(
        'mexopencv Octave bundle'
        "built:     $((Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ'))"
        "git:       $(git -C $root rev-parse --short HEAD 2>$null)"
        "OpenCV:    $cvVersion"
        "Octave:    $octVersion"
        "platform:  Windows $arch ($hostType)"
        "MEX files: $nCore core, $nContrib contrib"
        ''
        "DLLs of the Octave installation that the MEX files and OpenCV load."
        "They must exist on the target machine (same Octave $octVersion):"
    ) + ($fromOctave.Values | Sort-Object | ForEach-Object { "  $_" }) |
        Set-Content -Path (Join-Path $stage 'BUILD_INFO.txt') -Encoding ascii

    # --- zip, with '/' separators in the entry names ----------------------
    $zip = Join-Path (Resolve-Path $OutDir).Path "$name.zip"
    if (Test-Path $zip) { Remove-Item $zip }
    Add-Type -AssemblyName System.IO.Compression, System.IO.Compression.FileSystem
    $archive = [IO.Compression.ZipFile]::Open($zip, 'Create')
    try {
        foreach ($f in Get-ChildItem $stage -Recurse -File) {
            $entry = $name + '/' + $f.FullName.Substring($stage.Length).TrimStart('\').Replace('\', '/')
            [void][IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive, $f.FullName, $entry, 'Optimal')
        }
    } finally {
        $archive.Dispose()
    }
    $sizeMb = [math]::Round((Get-Item $zip).Length / 1MB, 1)
    Write-Host "Wrote $zip ($sizeMb MB)"

    # --- load the zip in a fresh Octave -----------------------------------
    if (-not $SkipTest) {
        $testRoot = Join-Path ([IO.Path]::GetTempPath()) ("mexopencv-bundle-test-" + [guid]::NewGuid().ToString('N'))
        [IO.Compression.ZipFile]::ExtractToDirectory($zip, $testRoot)
        $bundleDir = (Join-Path $testRoot $name) -replace '\\', '/'

        # a PATH without the build tree and without the OpenCV DLLs
        $savedPath = $env:PATH
        $env:PATH = (($env:PATH -split ';') | Where-Object { $_ -and ($_ -notlike "$root*") }) -join ';'
        $env:PATH = "$octBin;$env:PATH"
        try {
            $code = "addpath('$bundleDir'); mexopencv_setup; " +
                "disp(['VERSION=' cv.Utils.version()]); " +
                "disp(['ADD=' num2str(cv.add(uint8([1 2 3]), uint8([4 5 6])))]); " +
                "kp = cv.KeyPointsFilter.convertFromPoints([20 20]); " +
                "k = cv.FASTForPointSet(uint8(randi(255, 64, 64)), kp); disp('CONTRIB=ok'); " +
                "[st, app] = system('opencv_version'); disp(['APP=' num2str(st == 0 && ! isempty(strfind(app, '$cvVersion')))]);"
            $out = & $octaveCli --no-gui --no-init-file --no-history --quiet --eval $code 2>&1 | Out-String
        } finally {
            $env:PATH = $savedPath
        }
        Write-Host $out.Trim()
        if (($out -notmatch "VERSION=$([regex]::Escape($cvVersion))") -or ($out -notmatch 'ADD=\s*5\s+7\s+9') -or ($out -notmatch 'CONTRIB=ok') -or ($out -notmatch 'APP=1')) {
            Stop-Bundle 'the unpacked bundle does not load in a fresh Octave (see the output above)'
        }
        Write-Host 'OK: the unpacked bundle loads in a fresh Octave without the build tree'
    }
} finally {
    foreach ($d in $stageRoot, $testRoot) {
        if ($d -and (Test-Path $d)) { Remove-Item -Recurse -Force $d -ErrorAction SilentlyContinue }
    }
}
