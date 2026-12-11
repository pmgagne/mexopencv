<#
.SYNOPSIS
    Build the mexopencv Octave package (pkg install) for Windows.

.DESCRIPTION
    Makes a real Octave package, installable with "pkg install", from the MEX
    files built from this repository (dist\octave-windows-x86_64, made by
    mexopencv.make). It builds nothing: build OpenCV and
    mexopencv first (see README.md, "Build on Windows with Octave").

    Layout, following the Octave manual ("Creating Packages"):

        mexopencv/
          DESCRIPTION, COPYING, INDEX, NEWS, PKG_ADD, PKG_DEL
          doc/                      licenses of mexopencv and of what it ships
          inst/                     .m files: +cv/ (the classes), +mexopencv/,
                                    Contents.m
          inst/<arch>/              what "pkg install" moves to the
                                    architecture dependent directory
            +cv/                    the MEX files (core and contrib), each with
                                    its .m help stub: a MEX file has no help
                                    text of its own, Octave reads it from the
                                    .m file next to it
            +cv/private/            the MEX back ends of the classes
            bin/                    the OpenCV DLLs and the OpenCV
                                    applications (opencv_version.exe, ...);
                                    "pkg load" adds an architecture dependent
                                    bin/ to EXEC_PATH (and so to PATH, which is
                                    where Windows looks for DLLs, and where
                                    system() finds the applications)

    <arch> is the architecture of the Octave that runs this script, for
    example x86_64-w64-mingw32-api-v59. The package has no src/ directory, so
    "pkg install" does not compile anything.

    The result is <OutDir>\mexopencv-<version>-octave-<octave>-windows-<arch>.tar.gz.
    The files in the repository are never modified.

    Unless -SkipTest is given, the script then installs the tarball into a
    scratch prefix with "pkg install", loads it in a fresh Octave whose PATH
    has no reference to the build tree, runs a few functions, unloads and
    uninstalls it. Your own Octave packages and settings are not touched.

.PARAMETER OctaveRoot
    Octave installation directory. Default: the latest
    "C:\Program Files\GNU Octave\Octave-*".

.PARAMETER OutDir
    Output directory. Default: packaging\octave\dist.

.PARAMETER DistDir
    The mexopencv build output, with its +cv folder (core and contrib files
    together). Default: dist\octave-windows-x86_64.

.PARAMETER SkipTest
    Do not install and load the finished package in a fresh Octave.

.EXAMPLE
    powershell -File packaging\octave\make_package_win64.ps1
#>
[CmdletBinding()]
param(
    [string]$OctaveRoot,
    [string]$OutDir,
    [string]$DistDir,
    [switch]$SkipTest
)

$ErrorActionPreference = 'Stop'

function Stop-Package([string]$Message) {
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
    Stop-Package 'GNU Octave not found. Pass -OctaveRoot <dir>.'
}
$octBin = Join-Path $OctaveRoot 'mingw64\bin'
$octaveCli = Join-Path $octBin 'octave-cli.exe'
$octaveConfig = Join-Path $octBin 'octave-config.exe'
$objdump = Join-Path $octBin 'objdump.exe'
foreach ($t in $octaveCli, $octaveConfig, $objdump) {
    if (-not (Test-Path $t)) { Stop-Package "$t not found. Expected an Octave for Windows (MinGW-w64) installation." }
}
$tar = Join-Path $env:SystemRoot 'System32\tar.exe'
if (-not (Test-Path $tar)) { Stop-Package "$tar not found (Windows 10 or later is required)" }

$octVersion = (& $octaveConfig -v).Trim()
$hostType = (& $octaveConfig -p CANONICAL_HOST_TYPE).Trim()
$hostArch = ($hostType -split '-')[0]
# The directory that pkg uses for architecture dependent files: it is built
# from the host type and the API version of this Octave.
$archDir = (& $octaveCli --no-gui --no-init-file --no-history --quiet --eval `
    "printf('%s', [__octave_config_info__('canonical_host_type') '-' __octave_config_info__('api_version')])").Trim()
if (-not $archDir) { Stop-Package 'could not get the architecture directory name from Octave' }

# --- OpenCV install -------------------------------------------------------
$cvBin = Join-Path $dist 'x64\mingw\bin'
$pc = Join-Path $dist 'x64\mingw\lib\pkgconfig\opencv5.pc'
if (-not (Test-Path $pc)) { Stop-Package "$pc not found (build OpenCV first)" }
$cvVersion = ((Select-String -Path $pc -Pattern '^Version:\s*(\S+)').Matches[0].Groups[1].Value)
# Was OpenCV built with the patented algorithms? The build script left a stamp
# in the install; the CMake build tree (build/, deletable) says so too.
$stamp = Join-Path $dist 'OPENCV_NONFREE'
$cache = Join-Path $root 'build\opencv-windows-x86_64\CMakeCache.txt'
if (Test-Path $stamp) {
    $nonFreeValue = (Get-Content $stamp -TotalCount 1).Trim()
} else {
    $nonFreeLine = if (Test-Path $cache) { Select-String -Path $cache -Pattern '^OPENCV_ENABLE_NONFREE:BOOL=(\S+)' }
    if (-not $nonFreeLine) { Stop-Package "cannot read OPENCV_ENABLE_NONFREE from $stamp or $cache" }
    $nonFreeValue = $nonFreeLine.Matches[0].Groups[1].Value
}
$nonFree = $nonFreeValue -eq 'ON'
Write-Host "OpenCV non-free algorithms: $(if ($nonFree) { 'ON (do not redistribute this package)' } else { 'OFF' })"
$cvDlls = 'libopencv_world510.dll', 'libopencv_img_hash510.dll', 'opencv_videoio_ffmpeg510_64.dll'
foreach ($d in $cvDlls) {
    if (-not (Test-Path (Join-Path $cvBin $d))) { Stop-Package "$cvBin\$d not found (build OpenCV first)" }
}
# The programs of OpenCV's apps/ folder (BUILD_opencv_apps=ON). Which ones are
# built depends on the OpenCV modules, so ship all, and require opencv_version.
$cvApps = @(Get-ChildItem $cvBin -Filter 'opencv_*.exe' -File)
if (-not ($cvApps | Where-Object { $_.Name -eq 'opencv_version.exe' })) {
    Stop-Package "$cvBin\opencv_version.exe not found (build OpenCV with BUILD_opencv_apps=ON)"
}

# --- the build must exist -------------------------------------------------
# The core and the contrib files are in the same folder: count the MEX files
# of each, from their sources.
$distCv = Join-Path $DistDir '+cv'
if (-not (Test-Path $distCv)) { Stop-Package "$distCv not found. Build mexopencv first (see README.md)" }
$counts = @{}
foreach ($m in @{ Name = 'core'; Src = 'src\opencv\+cv' }, @{ Name = 'contrib'; Src = 'src\opencv-contrib\+cv' }) {
    $counts[$m.Name] = @(Get-ChildItem (Join-Path $root $m.Src) -Filter '*.cpp' -File |
        Where-Object { $_.Extension -eq '.cpp' -and (Test-Path (Join-Path $distCv ($_.BaseName + '.mex'))) }).Count
}
if ($counts['core'] -eq 0) { Stop-Package "no MEX files in $distCv. Build mexopencv first (see README.md)" }
if ($counts['contrib'] -eq 0) { Stop-Package "no opencv_contrib MEX files in $distCv. Build with 'opencv_contrib', true" }

# --- package version: the one of the build (Contents.m of the output folder) -
# The build writes $DistDir\Contents.m (mexopencv.make): the functions that the
# build has, and the OpenCV version. INDEX is made from it.
$contentsFile = Join-Path $DistDir 'Contents.m'
if (-not (Test-Path $contentsFile)) { Stop-Package "$contentsFile not found. Build mexopencv first (the build writes it)" }
$contents = Get-Content $contentsFile
$verLine = $contents | Select-String -Pattern '^%\s*Version\s+(\S+)' | Select-Object -First 1
if (-not $verLine) { Stop-Package 'no "Version" line in Contents.m' }
$version = $verLine.Matches[0].Groups[1].Value
if ($version -ne $cvVersion) {
    Stop-Package "Contents.m says version $version but the installed OpenCV is $cvVersion"
}

$name = "mexopencv-$version-octave-$octVersion-windows-$hostArch"
$stageRoot = Join-Path ([IO.Path]::GetTempPath()) ("mexopencv-pkg-" + [guid]::NewGuid().ToString('N'))
$stage = Join-Path $stageRoot 'mexopencv'
$testRoot = $null

try {
    $inst = Join-Path $stage 'inst'
    $archInst = Join-Path $inst $archDir
    New-Item -ItemType Directory -Force `
        (Join-Path $inst '+cv'), (Join-Path $inst '+mexopencv'), `
        (Join-Path $archInst '+cv\private'), (Join-Path $archInst 'bin'), `
        (Join-Path $stage 'doc'), $OutDir | Out-Null
    Write-Host "Staging $name ($($counts['core']) core + $($counts['contrib']) contrib MEX files)"

    function Copy-Files([string]$Source, [string[]]$Extensions, [string]$Destination) {
        $src = (Resolve-Path $Source).Path
        Get-ChildItem $src -Recurse -File | Where-Object {
            ($_.Extension -in $Extensions) -and ($_.FullName.Substring($src.Length) -notmatch '\\\+test\\')
        } | ForEach-Object {
            $rel = $_.FullName.Substring($src.Length).TrimStart('\')
            $target = Join-Path $Destination $rel
            New-Item -ItemType Directory -Force (Split-Path $target) | Out-Null
            Copy-Item $_.FullName $target
        }
    }
    # .m files: the help stub of a MEX file goes next to the MEX file, in
    # inst/<arch>/+cv (otherwise "help cv.add" finds nothing); the others (the
    # classdef files) go to inst/+cv. inst/+mexopencv: make.m builds from the
    # sources, so it is of no use in an installed package.
    foreach ($f in Get-ChildItem $distCv -Filter '*.m' -File | Where-Object { $_.Extension -eq '.m' }) {
        $hasMex = Test-Path (Join-Path $distCv ($f.BaseName + '.mex'))
        $destDir = if ($hasMex) { Join-Path $archInst '+cv' } else { Join-Path $inst '+cv' }
        Copy-Item $f.FullName (Join-Path $destDir $f.Name)
    }
    Copy-Files (Join-Path $root '+mexopencv') @('.m') (Join-Path $inst '+mexopencv')
    Remove-Item (Join-Path $inst '+mexopencv\make.m')
    Copy-Item $contentsFile $inst
    # .mex files: inst/<arch>/+cv (and +cv/private)
    Copy-Files $distCv @('.mex') (Join-Path $archInst '+cv')
    # OpenCV DLLs (the FFmpeg plugin is loaded from the folder of the world DLL)
    foreach ($d in $cvDlls) { Copy-Item (Join-Path $cvBin $d) (Join-Path $archInst 'bin') }
    # OpenCV applications: they find the world DLL next to them
    foreach ($a in $cvApps) { Copy-Item $a.FullName (Join-Path $archInst 'bin') }

    $nMex = @(Get-ChildItem (Join-Path $archInst '+cv') -Recurse -Filter '*.mex').Count
    $nM = @(Get-ChildItem $inst, $archInst -Recurse -Filter '*.m').Count

    # --- every DLL the binaries import must be found somewhere ------------
    # Windows has no rpath: an import is resolved at run time from the PATH
    # (the package's bin, Octave's bin) or from the system. Fail now if a
    # binary needs something else, for example a DLL from the build tree.
    $system = Join-Path $env:SystemRoot 'System32'
    $inPackage = @{}
    Get-ChildItem (Join-Path $archInst 'bin') -Filter '*.dll' | ForEach-Object { $inPackage[$_.Name.ToLower()] = $true }
    $fromOctave = @{}
    $missing = @{}
    $binaries = Get-ChildItem $archInst -Recurse -File | Where-Object { $_.Extension -in '.mex', '.dll', '.exe' }
    foreach ($b in $binaries) {
        $imports = & $objdump -p $b.FullName | Select-String 'DLL Name:\s*(\S+)' | ForEach-Object { $_.Matches[0].Groups[1].Value }
        foreach ($imp in $imports) {
            $key = $imp.ToLower()
            if ($inPackage.ContainsKey($key) -or $key -like 'api-ms-win-*') { continue }
            if (Test-Path (Join-Path $octBin $imp)) { $fromOctave[$key] = $imp; continue }
            if (Test-Path (Join-Path $system $imp)) { continue }
            $missing[$imp] = $b.Name
        }
    }
    if ($missing.Count -gt 0) {
        $list = ($missing.GetEnumerator() | ForEach-Object { "  $($_.Key) (needed by $($_.Value))" }) -join "`n"
        Stop-Package "these DLLs are not in the package, in Octave or in System32:`n$list"
    }

    # --- DESCRIPTION ------------------------------------------------------
    # Format: "Name: value" lines. Octave joins a continuation line (it starts
    # with a blank) with an extra space, so each value stays on one line.
    $date = (Get-Date).ToString('yyyy-MM-dd')
    $octaveDlls = ($fromOctave.Values | Sort-Object) -join ', '
    $problems = 'cv.FreeType2 is not available (the OpenCV freetype module is not built).'
    if ($nonFree) {
        $problems += ' This build includes patented algorithms (SURF, BM3D, TonemapDurand): do not redistribute it.'
    } else {
        $problems += ' cv.SURF, cv.bm3dDenoising and cv.TonemapDurand raise an error: OpenCV was built without its non-free algorithms.'
    }
    $description = @(
        "Name: mexopencv"
        "Version: $version"
        "Date: $date"
        "Author: Kota Yamaguchi and contributors"
        "Maintainer: Philippe Gagne"
        "Title: OpenCV $cvVersion bindings"
        "Description: MEX functions for OpenCV $cvVersion, in the cv package, with the opencv_contrib modules. This is a binary package for Octave $octVersion on Windows ($hostType); it ships the OpenCV DLLs it was built with and the OpenCV applications (opencv_version, ...)."
        "Categories: Image processing"
        "Depends: octave (>= $octVersion)"
        "License: BSD-3-Clause"
        "SystemRequirements: GNU Octave $octVersion for Windows (MinGW-w64), the same version that built the package. The MEX files also load DLLs of the Octave installation: $octaveDlls."
        "Url: https://github.com/pmgagne/mexopencv"
        "Problems: $problems"
    )
    Set-Content -Path (Join-Path $stage 'DESCRIPTION') -Value $description -Encoding ascii

    # --- COPYING and the other licenses -----------------------------------
    Copy-Item (Join-Path $root 'LICENSE') (Join-Path $stage 'COPYING')
    $licenses = Join-Path $stage 'doc\licenses'
    New-Item -ItemType Directory -Force $licenses | Out-Null
    Copy-Item (Join-Path $dist 'LICENSE') (Join-Path $licenses 'OpenCV-LICENSE.txt')
    Copy-Item (Join-Path $dist 'etc\licenses\*') $licenses
    Copy-Item (Join-Path $root 'README.md') (Join-Path $stage 'doc\README.md')
    @(
        'Licenses of the software that this package ships.'
        ''
        'mexopencv:  COPYING at the top of the package (BSD 3-clause).'
        'OpenCV:     OpenCV-LICENSE.txt in this folder. The OpenCV DLLs also contain the'
        '            third-party code whose licenses are in the other files of this folder.'
        'FFmpeg:     opencv_videoio_ffmpeg510_64.dll is the prebuilt FFmpeg plugin that'
        '            OpenCV downloads (see ffmpeg-license.txt).'
        ''
        $(if ($nonFree) {
            'OpenCV was built with OPENCV_ENABLE_NONFREE=ON: the package includes the'
            'non-free algorithms (SURF, BM3D, TonemapDurand), which may be covered by patents.'
        } else {
            'OpenCV was built with OPENCV_ENABLE_NONFREE=OFF: the non-free algorithms'
            '(SURF, BM3D, TonemapDurand) are disabled and raise an error when used.'
        })
    ) | Set-Content -Path (Join-Path $stage 'doc\LICENSES.txt') -Encoding ascii

    # --- INDEX, from the Contents.m of the build -------------------------------------------
    # "% module:" starts a category, "%   cv.name  - text" is a function.
    $index = New-Object System.Collections.Generic.List[string]
    $index.Add("mexopencv >> OpenCV $cvVersion bindings")
    $functions = New-Object System.Collections.Generic.List[string]
    $flush = {
        if ($functions.Count -gt 0) {
            for ($i = 0; $i -lt $functions.Count; $i += 8) {
                $index.Add('  ' + (($functions | Select-Object -Skip $i -First 8) -join ' '))
            }
            $functions.Clear()
        }
    }
    foreach ($line in $contents) {
        if ($line -match '^%\s+cv\.(\S+)\s+-') {
            $functions.Add("cv.$($Matches[1])")
        } elseif ($line -match '^%\s*([A-Za-z][A-Za-z0-9_ ]*):\s*$') {
            & $flush
            $index.Add($Matches[1])
        }
    }
    & $flush
    # a category with no function would be an empty INDEX entry: drop it
    $clean = New-Object System.Collections.Generic.List[string]
    for ($i = 0; $i -lt $index.Count; $i++) {
        $isCategory = ($i -gt 0) -and ($index[$i] -match '^\S')
        if ($isCategory -and (($i + 1 -ge $index.Count) -or ($index[$i + 1] -match '^\S'))) { continue }
        $clean.Add($index[$i])
    }
    Set-Content -Path (Join-Path $stage 'INDEX') -Value $clean -Encoding ascii

    # --- PKG_ADD / PKG_DEL ------------------------------------------------
    # Octave does not search the private folders of a package namespace
    # (https://savannah.gnu.org/bugs/?45444), and the MEX back ends of the
    # classes are in +cv/private: PKG_ADD adds that folder to the path.
    # PKG_ADD also runs while "pkg install" builds the documentation cache,
    # before the OpenCV DLLs are on the PATH, so it must not load a MEX file
    # (which ("cv.add") would): it looks at the path entries instead.
    # PKG_DEL removes only the folders of an installed package, whose
    # architecture dependent directory is named <host type>-api-v<N>.
    @(
        '## The MEX back ends of the cv classes are in +cv/private, which Octave does'
        '## not search (https://savannah.gnu.org/bugs/?45444): add it to the path.'
        'dirs = strsplit (path (), pathsep ());'
        'for i = 1:numel (dirs)'
        '  priv = fullfile (dirs{i}, "+cv", "private");'
        '  if (isfolder (priv))'
        '    addpath (priv);'
        '  endif'
        'endfor'
    ) | Set-Content -Path (Join-Path $stage 'PKG_ADD') -Encoding ascii
    @(
        '## Remove the +cv/private folders that PKG_ADD added: those in the'
        '## architecture dependent directory (<host type>-api-v<N>) of a package.'
        'dirs = strsplit (path (), pathsep ());'
        'for i = 1:numel (dirs)'
        '  [parent, name] = fileparts (dirs{i});'
        '  [archdir, plus] = fileparts (parent);'
        '  [~, arch] = fileparts (archdir);'
        '  if (strcmp (name, "private") && strcmp (plus, "+cv") ...'
        '      && ! isempty (regexp (arch, ''-api-v\d+$'', "once")))'
        '    rmpath (dirs{i});'
        '  endif'
        'endfor'
    ) | Set-Content -Path (Join-Path $stage 'PKG_DEL') -Encoding ascii

    @(
        "mexopencv $version, OpenCV $cvVersion"
        ''
        'Binary package for Octave on Windows. See README.md in doc/ and the'
        'repository for the list of changes.'
    ) | Set-Content -Path (Join-Path $stage 'NEWS') -Encoding ascii

    # --- tarball: one top-level directory ---------------------------------
    $outFull = (Resolve-Path $OutDir).Path
    $tarball = Join-Path $outFull "$name.tar.gz"
    if (Test-Path $tarball) { Remove-Item $tarball }
    & $tar -czf $tarball -C $stageRoot 'mexopencv'
    if ($LASTEXITCODE -ne 0) { Stop-Package "tar failed with exit code $LASTEXITCODE" }
    $sizeMb = [math]::Round((Get-Item $tarball).Length / 1MB, 1)
    Write-Host "Wrote $tarball ($sizeMb MB: $nM .m, $nMex .mex)"

    # --- install it in a scratch prefix and use it ------------------------
    if (-not $SkipTest) {
        $testRoot = Join-Path ([IO.Path]::GetTempPath()) ("mexopencv-pkg-test-" + [guid]::NewGuid().ToString('N'))
        New-Item -ItemType Directory -Force $testRoot | Out-Null
        $prefix = ($testRoot -replace '\\', '/') + '/prefix'
        $listFile = ($testRoot -replace '\\', '/') + '/octave_packages'
        $tarballFwd = $tarball -replace '\\', '/'

        # a PATH without the build tree and without the OpenCV DLLs
        $savedPath = $env:PATH
        $env:PATH = (($env:PATH -split ';') | Where-Object { $_ -and ($_ -notlike "$root*") }) -join ';'
        # Octave's own launcher also puts usr\bin on the PATH: "pkg install" unpacks
        # the tarball with the MSYS tar that is there (not the one of System32,
        # which does not understand the paths that Octave gives it).
        $env:PATH = "$octBin;$(Join-Path $OctaveRoot 'usr\bin');$env:PATH"
        # Three Octave sessions, as a user would: install, use, uninstall. The
        # last one has to be separate: Windows cannot delete DLLs that the
        # session that used them still has loaded.
        function Invoke-Octave([string]$Code) {
            $old = $ErrorActionPreference
            $ErrorActionPreference = 'Continue'   # Octave writes warnings to stderr
            # run from a folder that is not the repository: Octave would find
            # the repository's +cv before the installed package
            Push-Location $testRoot
            try {
                $text = & $octaveCli --no-gui --no-init-file --no-history --quiet --eval $Code 2>&1 | Out-String
            } finally {
                Pop-Location
                $ErrorActionPreference = $old
            }
            Write-Host $text.Trim()
            if ($LASTEXITCODE -ne 0) { Stop-Package "Octave exited with code $LASTEXITCODE (see the output above)" }
            return $text
        }
        $setup = "pkg prefix '$prefix' '$prefix'; pkg local_list '$listFile'; "
        try {
            Write-Host '--- session 1: pkg install'
            $null = Invoke-Octave ($setup + "pkg install -local -verbose '$tarballFwd'; disp('INSTALLED=ok');")

            Write-Host '--- session 2: pkg load and use'
            $out = Invoke-Octave ($setup + @"
pkg load mexopencv;
disp(['PKG_VERSION=' pkg('list', 'mexopencv'){1}.version]);
disp(['VERSION=' cv.Utils.version()]);
disp(['ADD=' num2str(cv.add(uint8([1 2 3]), uint8([4 5 6])))]);
kp = cv.KeyPointsFilter.convertFromPoints([20 20]);
k = cv.FASTForPointSet(uint8(randi(255, 64, 64)), kp); disp('CONTRIB=ok');
s = cv.SVM(); s.train(single([randn(20,2)+2; randn(20,2)-2]), int32([ones(20,1); -ones(20,1)])); disp('CLASS=ok');
disp(['ROOT_OK=' num2str(isfolder(mexopencv.root()))]);
[st, app] = system('opencv_version'); disp(['APP=' num2str(st == 0 && ! isempty(strfind(app, '$cvVersion')))]);
h = help('cv.add'); disp(['HELP=' num2str(! isempty(strfind(h, 'cv.add')))]);
h = help('cv.SVM'); disp(['HELP_CLASS=' num2str(! isempty(strfind(h, 'SVM')))]);
disp(['WHICH=' which('cv.add')]);
disp(['FROM_PACKAGE=' num2str(! isempty(strfind(which('cv.add'), 'prefix')))]);
clear s;
pkgdir = pkg('list', 'mexopencv'){1}.dir;
pkg unload mexopencv;
left = cellfun(@(x) strncmpi(x, pkgdir, numel(pkgdir)), strsplit(path(), pathsep()));
disp(['UNLOADED=' num2str(! any(left))]);
"@)
            $expected = @(
                "PKG_VERSION=$([regex]::Escape($version))", "VERSION=$([regex]::Escape($cvVersion))",
                'ADD=\s*5\s+7\s+9', 'CONTRIB=ok', 'CLASS=ok', 'ROOT_OK=1', 'APP=1', 'HELP=1', 'HELP_CLASS=1', 'FROM_PACKAGE=1', 'UNLOADED=1'
            )
            foreach ($e in $expected) {
                if ($out -notmatch $e) { Stop-Package "the installed package failed the check '$e' (see the output above)" }
            }

            Write-Host '--- session 3: pkg uninstall'
            $out = Invoke-Octave ($setup + "pkg uninstall mexopencv; disp(['REMAINING=' num2str(numel(pkg('list', 'mexopencv')))]);")
            # (the global list of the Octave installation holds other packages)
            if ($out -notmatch 'REMAINING=0') { Stop-Package 'the package is still listed after pkg uninstall' }
        } finally {
            $env:PATH = $savedPath
        }
        Write-Host 'OK: the package installs, loads, works without the build tree, unloads and uninstalls'
    }
} finally {
    foreach ($d in $stageRoot, $testRoot) {
        if ($d -and (Test-Path $d)) { Remove-Item -Recurse -Force $d -ErrorAction SilentlyContinue }
    }
}
