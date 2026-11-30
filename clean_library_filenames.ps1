# Preview by default. Pass -Apply to rename files with unoccupied targets.
[CmdletBinding()]
param(
    [string]$Library = 'C:\Training\Library',
    [string]$Report,
    [switch]$Apply
)

$ErrorActionPreference = 'Stop'

$root = Get-Item -LiteralPath $Library -Force
if (-not $root.PSIsContainer -or ($root.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
    throw "Expected an ordinary library directory: $Library"
}

$rules = @(
    @{ Pattern = '(?i)(?:^|[\s_-]+)(?:libgen|lipgen)(?:\.(?:li|is|rs))?(?:\s*(?:\(\d+\)|\[B\d+(?:-[^\]]+)?\]))?\s*$'; Reason = 'download-source tag' }
    @{ Pattern = '\s*\{\d{7,13}\}\s*$'; Reason = 'braced catalog ID' }
    @{ Pattern = '(?i)(?:[\s._-]+ISBN[\s._-]*\d{9,13}|[\s._-]+\d{9,13}|\s*\(\d{9,13}\))\s*$'; Reason = 'ISBN-like numeric suffix' }
)

$files = Get-ChildItem -LiteralPath $root.FullName -Recurse -File -Force |
    Where-Object { -not ($_.Attributes -band [IO.FileAttributes]::ReparsePoint) } |
    Sort-Object FullName
$changes = @(foreach ($file in $files) {
    $stem = $file.BaseName
    $reasons = foreach ($rule in $rules) {
        if ($stem -match $rule.Pattern) {
            $stem = ($stem -replace $rule.Pattern, '').TrimEnd(' ', '-', '_')
            $rule.Reason
        }
    }
    if (-not $reasons) { continue }
    $targetName = $stem + $file.Extension
    if ([string]::IsNullOrWhiteSpace($stem) -or $targetName.EndsWith('.') -or
        $targetName.EndsWith(' ') -or $targetName.IndexOfAny([IO.Path]::GetInvalidFileNameChars()) -ge 0) {
        throw "Cleanup would produce an invalid filename: $($file.FullName)"
    }
    [pscustomobject]@{
        Source = $file.FullName
        Target = Join-Path $file.DirectoryName $targetName
        Reasons = $reasons -join '; '
        Status = 'Ready'
    }
})

$targetCounts = [System.Collections.Generic.Dictionary[string, int]]::new([StringComparer]::OrdinalIgnoreCase)
foreach ($change in $changes) {
    if (-not $targetCounts.ContainsKey($change.Target)) { $targetCounts[$change.Target] = 0 }
    $targetCounts[$change.Target]++
}
foreach ($change in $changes) {
    if ($targetCounts[$change.Target] -gt 1) {
        $change.Status = 'Conflict: multiple files produce this name'
    } elseif (Test-Path -LiteralPath $change.Target) {
        $change.Status = 'Conflict: target already exists'
    }
}

if ($Report) {
    $changes | Export-Csv -LiteralPath $Report -NoTypeInformation -Encoding UTF8
}

$ready = 0
$skipped = 0
foreach ($change in $changes) {
    if ($change.Status -ne 'Ready') {
        Write-Warning "Skipping $($change.Source) -> $($change.Target) ($($change.Status))"
        $skipped++
        continue
    }
    if ($Apply) {
        # File.Move fails if the destination already exists.
        [IO.File]::Move($change.Source, $change.Target)
        Write-Output "Renamed: $($change.Source) -> $($change.Target)"
    } else {
        Write-Output "Would rename: $($change.Source) -> $($change.Target)"
    }
    $ready++
}
if ($Apply) {
    Write-Output "Renamed $ready file(s). Skipped $skipped conflicting file(s)."
} else {
    Write-Output "Preview: $ready ready, $skipped conflicting file(s). No files changed."
}
