<#
.SYNOPSIS
    Build OpenCV 5.1.0 + opencv_contrib for mexopencv with GNU Octave on Windows.

.DESCRIPTION
    Windows counterpart of scripts/macos/build_opencv.sh. Octave for Windows is a
    MinGW-w64 build, so OpenCV MUST be compiled with the g++ bundled with
    Octave (same C++ ABI and runtime as the MEX files that mkoctfile builds).
    Do not use MSVC or an external MSYS2/MinGW toolchain for this.

    Tools: g++, cmake and pkg-config come from Octave. Ninja and the Python
    interpreter used by CMake come from a local uv environment (build\.venv).

    Layout (relative to the repository root):
      third_party\opencv           OpenCV source tree        (git submodule)
      third_party\opencv_contrib   opencv_contrib source     (git submodule)
      build\opencv-windows-x86_64  CMake build tree          (intermediate files)
      build\.venv                  uv environment with ninja (intermediate files)
      dist\opencv-windows-x86_64   OpenCV install prefix     (the MEX files load its DLLs)

    Everything in build\ can be deleted when the build is finished.

    The build is incremental. -Clean deletes opencv-build, dist and the cached
    CMake configuration first.

.PARAMETER OctaveRoot
    Octave installation directory. Default: the latest
    "C:\Program Files\GNU Octave\Octave-*".

.PARAMETER Jobs
    Number of parallel compile jobs. Default: number of logical processors.

.PARAMETER Clean
    Delete the build tree and the install folder before configuring.

.PARAMETER NonFree
    Build the patented algorithms of OpenCV (OPENCV_ENABLE_NONFREE=ON): SURF,
    BM3D denoising and TonemapDurand. Off by default, so that the result can
    be redistributed. With it off, cv.SURF, cv.bm3dDenoising and
    cv.TonemapDurand build but raise an error when used. This script always
    passes the option, so switching it reconfigures the tree and rebuilds the
    affected modules. Use it for a local build only.

.PARAMETER CMakeArgs
    Extra arguments forwarded to the CMake configure step.

.EXAMPLE
    powershell -File scripts\windows\build_opencv_octave.ps1
    powershell -File scripts\windows\build_opencv_octave.ps1 -NonFree
    powershell -File scripts\windows\build_opencv_octave.ps1 -CMakeArgs '-DBUILD_opencv_world=OFF'
#>
[CmdletBinding()]
param(
    [string]$OctaveRoot,
    [int]$Jobs = [Environment]::ProcessorCount,
    [switch]$Clean,
    [switch]$NonFree,
    [string[]]$CMakeArgs = @()
)

$ErrorActionPreference = 'Stop'

function Invoke-Native {
    # Run a native command and stop on a non-zero exit code.
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Exe failed with exit code $LASTEXITCODE"
    }
}

# the repository root: two levels above the folder of this script
$root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$opencvSrc = Join-Path $root 'third_party\opencv'
$contribSrc = Join-Path $root 'third_party\opencv_contrib'
$buildDir = Join-Path $root 'build\opencv-windows-x86_64'
$distDir = Join-Path $root 'dist\opencv-windows-x86_64'
$venvDir = Join-Path $root 'build\.venv'

# --- sources --------------------------------------------------------------
foreach ($d in $opencvSrc, $contribSrc) {
    if (-not (Test-Path (Join-Path $d 'modules'))) {
        throw "Source not found in $d. Run: git submodule update --init --depth 1 third_party/opencv third_party/opencv_contrib"
    }
}

# --- Octave (MinGW-w64) ---------------------------------------------------
if (-not $OctaveRoot) {
    $OctaveRoot = Get-ChildItem 'C:\Program Files\GNU Octave' -Directory -Filter 'Octave-*' -ErrorAction SilentlyContinue |
        Sort-Object { [version]($_.Name -replace '^Octave-', '') } -Descending |
        Select-Object -First 1 -ExpandProperty FullName
}
if (-not $OctaveRoot -or -not (Test-Path $OctaveRoot)) {
    throw 'GNU Octave not found. Pass -OctaveRoot <dir>.'
}
$mingwBin = Join-Path $OctaveRoot 'mingw64\bin'
foreach ($t in 'g++.exe', 'cmake.exe', 'mkoctfile.exe') {
    if (-not (Test-Path (Join-Path $mingwBin $t))) {
        throw "$t not found in $mingwBin. Expected an Octave for Windows (MinGW-w64) installation."
    }
}

# --- Ninja and Python from a local uv environment --------------------------
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw 'uv not found. Install it from https://docs.astral.sh/uv/ (it provides ninja and python).'
}
$venvScripts = Join-Path $venvDir 'Scripts'
$ninja = Join-Path $venvScripts 'ninja.exe'
$python = Join-Path $venvScripts 'python.exe'
if (-not (Test-Path $ninja)) {
    Invoke-Native uv @('venv', $venvDir)
    Invoke-Native uv @('pip', 'install', '--python', $venvDir, 'ninja')
}

# Octave's MinGW tools first, then the venv, then the rest of PATH.
$env:PATH = "$mingwBin;$venvScripts;$env:PATH"

# --- local patches for the pinned opencv_contrib --------------------------
$gitBash = $null
$dir = Split-Path (Get-Command git).Source
while ($dir -and -not $gitBash) {
    $candidate = Join-Path $dir 'bin\bash.exe'
    if (Test-Path $candidate) { $gitBash = $candidate }
    $dir = Split-Path $dir
}
if (-not $gitBash) {
    throw 'Git for Windows bash (bin\bash.exe) not found next to git.exe'
}
Invoke-Native $gitBash @((Join-Path $root 'scripts\apply_patches.sh'), ($contribSrc -replace '\\', '/'))

# --- configure ------------------------------------------------------------
if ($Clean) {
    foreach ($d in $buildDir, $distDir) {
        if (Test-Path $d) { Remove-Item -Recurse -Force $d }
    }
}
New-Item -ItemType Directory -Force $buildDir, $distDir | Out-Null

$fwd = { param($p) $p -replace '\\', '/' }
$configure = @(
    '-G', 'Ninja',
    '-S', (& $fwd $opencvSrc),
    '-B', (& $fwd $buildDir),
    '-D', "CMAKE_MAKE_PROGRAM=$(& $fwd $ninja)",
    '-D', "PYTHON_DEFAULT_EXECUTABLE=$(& $fwd $python)",
    '-D', 'CMAKE_BUILD_TYPE=Release',
    '-D', "CMAKE_INSTALL_PREFIX=$(& $fwd $distDir)",
    '-D', 'CMAKE_CXX_STANDARD=17',
    '-D', "OPENCV_EXTRA_MODULES_PATH=$(& $fwd (Join-Path $contribSrc 'modules'))",
    '-D', 'BUILD_TESTS=OFF',
    '-D', 'BUILD_PERF_TESTS=OFF',
    '-D', 'BUILD_EXAMPLES=OFF',
    '-D', 'BUILD_DOCS=OFF',
    # The programs of OpenCV's apps/ folder (opencv_version, opencv_interactive-calibration...)
    # are built and installed in x64\mingw\bin. They link with opencv_world.
    '-D', 'BUILD_opencv_apps=ON',
    '-D', 'BUILD_opencv_world=ON',
    '-D', 'OPENCV_GENERATE_PKGCONFIG=ON',
    '-D', "OPENCV_ENABLE_NONFREE=$(if ($NonFree) { 'ON' } else { 'OFF' })",
    '-D', 'BUILD_JAVA=OFF',
    '-D', 'BUILD_opencv_python2=OFF',
    '-D', 'BUILD_opencv_python3=OFF',
    '-D', 'WITH_CUDA=OFF',
    '-D', 'WITH_FFMPEG=ON',
    '-D', 'WITH_OPENCL=OFF',
    '-D', 'WITH_IPP=OFF',
    # windres (CMake's RC rule under Ninja) does not quote include paths, and
    # Octave lives under "C:\Program Files" (HDF5, Eigen). Skip the DLL version
    # resource (file-properties metadata only) instead of using 8.3 paths.
    '-D', 'OPENCV_VS_VERSIONINFO_SKIP_GENERATION=ON'
) + $CMakeArgs

Write-Host "Non-free algorithms (SURF, BM3D, TonemapDurand): $(if ($NonFree) { 'ON' } else { 'OFF' })"
Invoke-Native (Join-Path $mingwBin 'cmake.exe') $configure
Invoke-Native (Join-Path $mingwBin 'cmake.exe') @('--build', $buildDir, '--parallel', $Jobs)
Invoke-Native (Join-Path $mingwBin 'cmake.exe') @('--install', $buildDir)
# The packaging scripts read this: build/ can be deleted once the build is done
Set-Content -Path (Join-Path $distDir 'OPENCV_NONFREE') -Value $(if ($NonFree) { 'ON' } else { 'OFF' }) -Encoding ascii

Write-Host ''
Write-Host "OpenCV installed to: $distDir"
Write-Host 'Libraries and DLLs:'
Get-ChildItem (Join-Path $distDir 'x64\mingw\lib'), (Join-Path $distDir 'x64\mingw\bin') -Filter 'libopencv_*' -ErrorAction SilentlyContinue |
    ForEach-Object { Write-Host "  $($_.FullName)" }
Write-Host ''
Write-Host 'Next, in Octave:'
Write-Host "  mexopencv.make('opencv_path', '$($distDir -replace '\\', '/')', 'opencv_contrib', true, 'progress', false)"
