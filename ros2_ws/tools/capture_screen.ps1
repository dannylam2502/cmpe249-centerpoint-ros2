param(
  [Parameter(Mandatory=$true)]
  [string]$OutPath
)
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
Add-Type @"
using System;
using System.Runtime.InteropServices;
public struct RECT { public int Left; public int Top; public int Right; public int Bottom; }
public class Win32 {
  [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr hWnd, out RECT lpRect);
  [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr hWnd);
  [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr hWnd, int nCmdShow);
  [DllImport("user32.dll")] public static extern bool IsIconic(IntPtr hWnd);
  [DllImport("user32.dll")] public static extern bool BringWindowToTop(IntPtr hWnd);
}
"@

Write-Output "screens:"
$i = 0
foreach ($s in [System.Windows.Forms.Screen]::AllScreens) {
  $b = $s.Bounds
  Write-Output ("  screen{0} primary={1} {2},{3} {4}x{5}" -f $i, $s.Primary, $b.X, $b.Y, $b.Width, $b.Height)
  $i++
}

$target = $null
Get-Process | Where-Object { $_.MainWindowTitle } | ForEach-Object {
  Write-Output ("window: {0} | {1} handle={2}" -f $_.ProcessName, $_.MainWindowTitle, $_.MainWindowHandle)
  if ($_.MainWindowTitle -match '(?i)rviz') { $target = $_ }
}

if ($null -eq $target) {
  Write-Output "ERROR: no window title matched rviz"
  exit 2
}

$h = $target.MainWindowHandle
Write-Output ("target process={0} title={1} handle={2}" -f $target.ProcessName, $target.MainWindowTitle, $h)
if ([Win32]::IsIconic($h)) {
  Write-Output "window is minimized, restoring"
}
[Win32]::ShowWindow($h, 9) | Out-Null
[Win32]::BringWindowToTop($h) | Out-Null
[Win32]::SetForegroundWindow($h) | Out-Null
Start-Sleep -Milliseconds 1000

$rect = New-Object RECT
[Win32]::GetWindowRect($h, [ref]$rect) | Out-Null
$w = $rect.Right - $rect.Left
$hgt = $rect.Bottom - $rect.Top
Write-Output ("rect L={0} T={1} R={2} B={3} size={4}x{5}" -f $rect.Left, $rect.Top, $rect.Right, $rect.Bottom, $w, $hgt)

if ($w -lt 50 -or $hgt -lt 50) {
  Write-Output "ERROR: RViz window rect is too small or off-screen; not faking a capture"
  exit 3
}

# Capture the window rectangle (may be on a non-primary screen).
$bmp = New-Object System.Drawing.Bitmap $w, $hgt
$g = [System.Drawing.Graphics]::FromImage($bmp)
$g.CopyFromScreen($rect.Left, $rect.Top, 0, 0, (New-Object System.Drawing.Size $w, $hgt))
$dir = Split-Path -Parent $OutPath
if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Path $dir | Out-Null }
$bmp.Save($OutPath, [System.Drawing.Imaging.ImageFormat]::Png)
$g.Dispose()
$bmp.Dispose()
Write-Output ("saved {0} {1}x{2}" -f $OutPath, $w, $hgt)
