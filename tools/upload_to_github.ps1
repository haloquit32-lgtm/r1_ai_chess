# upload_to_github.ps1 - uploads the ChessVLM 4.0 C++ tree to GitHub, replaces the old
# Python files (a full tree replacement), tags v<version> and waits for the release build.
#
# Needs only PowerShell and a GitHub token with the "repo" scope (and "workflow" if the
# workflow file changed):
#   $env:GH_TOKEN="ghp_..."
#   powershell -ExecutionPolicy Bypass -File .\tools\upload_to_github.ps1
# Optional: -Dir "C:\path\to\repo"  -Repo owner/name  -Branch main  -NoWait
param(
    [string]$Token = $env:GH_TOKEN,
    [string]$Repo = 'haloquit32-lgtm/r1_ai_chess',
    [string]$Branch = 'main',
    [string]$Dir = '',
    [switch]$NoWait
)

$ErrorActionPreference = 'Stop'
try { [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12 } catch {}

function Say([string]$m, [string]$c = 'White') { Write-Host $m -ForegroundColor $c }
function Fail([string]$m) { Say $m 'Red'; exit 1 }

if (-not $Token) {
    Fail @'
No token. Create one at https://github.com/settings/tokens/new (scope: repo, workflow),
copy the ghp_... line, then run:
    $env:GH_TOKEN="ghp_..."
    powershell -ExecutionPolicy Bypass -File .\tools\upload_to_github.ps1
'@
}
$Token = $Token.Trim().Trim('"').Trim("'")

if (-not $Dir) { $Dir = Split-Path -Parent $PSScriptRoot }
$Dir = (Resolve-Path $Dir).Path.TrimEnd('\')
if (-not (Test-Path (Join-Path $Dir 'version.txt'))) { Fail "No version.txt in $Dir - point -Dir at the repo root" }
$ver = (Get-Content (Join-Path $Dir 'version.txt') -Raw).Trim()
Say "Project folder: $Dir   version: $ver" 'Cyan'

$api = "https://api.github.com/repos/$Repo"
$hdr = @{
    Authorization          = "Bearer $Token"
    Accept                 = 'application/vnd.github+json'
    'X-GitHub-Api-Version' = '2022-11-28'
    'User-Agent'           = 'chessvlm-upload'
}

function Invoke-GH {
    param([string]$Method, [string]$Url, $BodyObj = $null)
    $p = @{ Method = $Method; Uri = $Url; Headers = $hdr; TimeoutSec = 180 }
    if ($null -ne $BodyObj) {
        $json = $BodyObj | ConvertTo-Json -Depth 10 -Compress
        $p.Body = [System.Text.Encoding]::UTF8.GetBytes($json)
        $p.ContentType = 'application/json; charset=utf-8'
    }
    Invoke-RestMethod @p
}

try {
    # 1) current head
    $ref = Invoke-GH 'GET' "$api/git/ref/heads/$Branch"
    $baseSha = $ref.object.sha
    $base = Invoke-GH 'GET' "$api/git/commits/$baseSha"
    $baseTree = $base.tree.sha
    Say ("Current commit: " + $baseSha.Substring(0, 7))

    # 2) upload every file as a blob (old Python files disappear: the new tree has no base_tree)
    $skip = '\\(\.git|build|dist|__pycache__|\.vs|out)\\'
    $files = @(Get-ChildItem -Path $Dir -Recurse -File | Where-Object {
        $_.FullName -notmatch $skip -and $_.Extension -notin '.zip', '.pyc', '.pyo', '.obj', '.o', '.pdb'
    })
    Say "Files to upload: $($files.Count)"
    $tree = New-Object System.Collections.Generic.List[object]
    $n = 0
    foreach ($f in $files) {
        $rel = $f.FullName.Substring($Dir.Length + 1).Replace('\', '/')
        $b64 = [Convert]::ToBase64String([System.IO.File]::ReadAllBytes($f.FullName))
        $blob = Invoke-GH 'POST' "$api/git/blobs" @{ content = $b64; encoding = 'base64' }
        $mode = if ($rel -like '*.ps1' -or $rel -like '*.sh') { '100755' } else { '100644' }
        $tree.Add(@{ path = $rel; mode = $mode; type = 'blob'; sha = $blob.sha })
        $n++
        if ($n % 10 -eq 0) { Say "  uploaded $n of $($files.Count)" }
    }
    Say "Blobs uploaded: $n"

    # 3) commit + force-move main (the C++ rewrite replaces the old tree completely)
    $tr = Invoke-GH 'POST' "$api/git/trees" @{ tree = $tree.ToArray() }     # no base_tree
    $nc = Invoke-GH 'POST' "$api/git/commits" @{
        message = "v$ver - game check from the interface (start/mate/stalemate/draw hidden), castling rights in FEN (arrows run square-centre to square-centre, e1->g1), launcher: no Hotkeys page / engine binds, updates via raw version.txt (no GitHub API 403), CNN retrained on chess.com piece sets + 26 board palettes"
        tree    = $tr.sha
        parents = @($baseSha)
    }
    Invoke-GH 'PATCH' "$api/git/refs/heads/$Branch" @{ sha = $nc.sha; force = $true } | Out-Null
    Say ("Commit: " + $nc.sha.Substring(0, 7)) 'Green'

    # 4) tag v<ver> (a tag push starts the release workflow)
    $tag = "v$ver"
    $tagBody = @{
        tag      = $tag
        message  = "r1chess AI $ver"
        object   = $nc.sha
        type     = 'commit'
        tagger   = @{ name = 'chessvlm-upload'; email = 'chessvlm-upload@users.noreply.github.com'; date = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ') }
    }
    $tagObj = Invoke-GH 'POST' "$api/git/tags" $tagBody
    try {
        Invoke-GH 'POST' "$api/git/refs" @{ ref = "refs/tags/$tag"; sha = $tagObj.sha } | Out-Null
    } catch {
        Invoke-GH 'PATCH' "$api/git/refs/tags/$tag" @{ sha = $tagObj.sha; force = $true } | Out-Null
    }
    Say "Tag $tag pushed - the release workflow has started" 'Cyan'

    # 5) also dispatch the workflow by hand (works even if the tag event was missed)
    try { Invoke-GH 'POST' "$api/actions/workflows/release.yml/dispatches" @{ ref = $Branch } | Out-Null } catch { Say "dispatch: $($_.Exception.Message)" 'DarkYellow' }

    if ($NoWait) { exit 0 }
    Say 'Waiting for the build (usually 3-8 minutes)...' 'Cyan'
    Start-Sleep 10
    $run = $null
    for ($k = 0; $k -lt 300; $k++) {
        $runs = Invoke-GH 'GET' "$api/actions/workflows/release.yml/runs?per_page=10"
        $cand = @($runs.workflow_runs) | Where-Object { $_.head_sha -eq $nc.sha -or $_.head_branch -eq $tag } | Select-Object -First 1
        if ($cand) { $run = $cand }
        if ($run -and $run.status -eq 'completed') { break }
        if ($k % 6 -eq 0) { Say ("  status: " + $(if ($run) { "$($run.status) / $($run.conclusion)" } else { 'queued' })) }
        Start-Sleep 10
    }
    if (-not $run) { Fail 'Workflow run not found - open the Actions tab' }
    if ($run.conclusion -ne 'success') { Fail "Build finished with: $($run.conclusion) - $($run.html_url)" }

    $rel = $null
    for ($k = 0; $k -lt 60; $k++) {
        try { $rel = Invoke-GH 'GET' "$api/releases/tags/$tag" } catch { $rel = $null }
        if ($rel) { break }
        Start-Sleep 5
    }
    Say ''
    Say 'DONE' 'Green'
    if ($rel) { Say "Release: $($rel.html_url)" 'Green' } else { Say "Release tag: $tag" 'Green' }
    Say 'Download ChessVLM-setup-<ver>.exe or ChessVLM-win64.zip from the release page.' 'Green'
} catch {
    Fail "Upload failed: $($_.Exception.Message)"
}
