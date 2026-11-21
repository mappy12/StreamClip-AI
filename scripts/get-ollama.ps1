$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$project = Split-Path -Parent $PSScriptRoot
$directory = Join-Path $project '.tools'
$archive = Join-Path $directory 'ollama-windows-amd64.zip'
$expected = '50fcf5ad54277f2fa5d173ebfc93bcb017adbc0c9ef2314daabc96ca9e6aa64e'
$url = 'https://github.com/ollama/ollama/releases/download/v0.40.16/ollama-windows-amd64.zip'
New-Item -ItemType Directory -Path $directory -Force | Out-Null
if (Test-Path -LiteralPath (Join-Path $directory 'ollama-0.40.16\ollama.exe')) {
    Write-Output 'Portable Ollama is already present.'
    exit 0
}
$size = if (Test-Path -LiteralPath $archive) { (Get-Item -LiteralPath $archive).Length } else { 0 }
if ($size -ne 1618244995) {
    & curl.exe --fail --location --retry 2 --continue-at - --output $archive $url
    if ($LASTEXITCODE -ne 0) {
        throw 'Ollama download failed. Re-run setup to resume the download.'
    }
}
if ((Get-FileHash -Algorithm SHA256 -LiteralPath $archive).Hash -ne $expected) {
    throw 'Ollama SHA-256 mismatch. Move the invalid archive out of .tools and re-run setup.'
}
$staging = Join-Path $directory ('ollama-stage-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $staging | Out-Null
& tar.exe -xf $archive -C $staging
if ($LASTEXITCODE -ne 0) {
    throw 'Could not unpack Ollama.'
}
$executable = Join-Path $staging 'ollama.exe'
if (-not (Test-Path -LiteralPath $executable)) {
    throw 'The Ollama archive did not contain ollama.exe.'
}
Rename-Item -LiteralPath $staging -NewName 'ollama-0.40.16'
Remove-Item -LiteralPath $archive
Write-Output 'Portable Ollama 0.40.16 is ready.'
