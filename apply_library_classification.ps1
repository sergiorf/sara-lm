# Preview by default. Pass -Apply to move the books.
[CmdletBinding()]
param(
    [string]$Plan,
    [string]$Library = 'C:\Training\Library',
    [switch]$Apply
)

$ErrorActionPreference = 'Stop'
if (-not $Plan) {
    $Plan = Join-Path $PSScriptRoot 'runs\unclassified-book-plan.txt'
}
$reviewPath = 'General & Unclassified\Needs review'

function Get-SafeFolder {
    param([string]$Root, [string]$RelativePath)

    $folder = $Root
    foreach ($part in ($RelativePath -split '\\')) {
        if (-not $part -or $part.EndsWith('.') -or $part.EndsWith(' ') -or
            $part.IndexOfAny([IO.Path]::GetInvalidFileNameChars()) -ge 0) {
            throw "Invalid folder in plan: $RelativePath"
        }
        $folder = Join-Path $folder $part
        $item = Get-Item -LiteralPath $folder -Force
        if (-not $item.PSIsContainer -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw "Expected an ordinary directory: $folder"
        }
    }
    return $folder
}

$root = Get-Item -LiteralPath $Library -Force
if (-not $root.PSIsContainer -or ($root.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
    throw "Expected an ordinary library directory: $Library"
}
$sourceFolder = Get-SafeFolder $root.FullName $reviewPath
$lines = @(Get-Content -LiteralPath $Plan -Encoding UTF8)
if ($lines.Count -lt 4 -or $lines[0] -notlike 'Classification plan for *\General & Unclassified\Needs review') {
    throw "Unrecognized classification plan: $Plan"
}

$seen = [System.Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
$moves = [System.Collections.Generic.List[object]]::new()
$folder = $null
$inSection = $false
$reviewCount = 0
$alreadyMoved = 0
foreach ($line in ($lines | Select-Object -Skip 3)) {
    if ([string]::IsNullOrWhiteSpace($line)) { continue }
    if (-not $line.StartsWith('  ')) {
        $inSection = $true
        if ($line -in @(
            'Check the title page or metadata',
            'Check category fit: law, psychology, or personal development',
            'Check whether this belongs in the book library'
        )) {
            $folder = $null
        } else {
            $folder = Get-SafeFolder $root.FullName $line
            if ($folder -eq $sourceFolder) { throw 'The source folder cannot be a destination.' }
        }
        continue
    }
    $name = $line.Substring(2)
    if (-not $inSection -or -not $name -or $name.EndsWith('.') -or $name.EndsWith(' ') -or
        $name.IndexOfAny([IO.Path]::GetInvalidFileNameChars()) -ge 0 -or -not $seen.Add($name)) {
        throw "Invalid or repeated file entry: $line"
    }
    if ($null -eq $folder) {
        $reviewCount++
        continue
    }
    if ($name.EndsWith(' [same filename already exists at destination]')) {
        throw "Resolve the filename conflict noted in the plan: $name"
    }
    $source = Join-Path $sourceFolder $name
    $target = Join-Path $folder $name
    if (-not (Test-Path -LiteralPath $source)) {
        if (Test-Path -LiteralPath $target -PathType Leaf) {
            Write-Warning "Source absent; file already present at destination: $target"
            $alreadyMoved++
            continue
        }
        throw "Source file missing: $source"
    }
    $item = Get-Item -LiteralPath $source -Force
    if ($item.PSIsContainer -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw "Expected an ordinary source file: $source"
    }
    if (Test-Path -LiteralPath $target) { throw "Destination already exists: $target" }
    $moves.Add([pscustomobject]@{ Source = $source; Target = $target })
}

if ($seen.Count -eq 0) { throw 'The plan contains no file entries.' }
$moved = 0
foreach ($move in $moves) {
    if ($Apply) {
        # File.Move refuses to overwrite an existing target.
        [IO.File]::Move($move.Source, $move.Target)
        $moved++
        Write-Output "Moved: $($move.Target)"
    } else {
        Write-Output "Would move: $($move.Target)"
    }
}
if ($Apply) {
    Write-Output "Moved $moved file(s). Manual review: $reviewCount. Source absent and destination present: $alreadyMoved."
} else {
    Write-Output "Preview: $($moves.Count) move(s). Manual review: $reviewCount. Source absent and destination present: $alreadyMoved."
}
