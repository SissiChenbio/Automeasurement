<#
.SYNOPSIS
    Commit every local change and push the current branch to GitHub.

.DESCRIPTION
    One-shot "save my work to GitHub" helper for this repository:

      1. sanity-checks that git is available and we are inside a work tree
      2. fetches the remote and rebases onto it when the remote moved ahead
      3. stages everything (``git add -A``) and commits it, if there is anything to commit
      4. pushes the branch

    It is safe to run repeatedly: with a clean tree it only fetches and pushes.
    Nothing is ever force-pushed and no git config is written.

.PARAMETER Message
    Commit message used when local changes are committed.

.PARAMETER Remote
    Remote name, default ``origin``.

.PARAMETER Branch
    Branch to sync. Defaults to the branch currently checked out.

.PARAMETER DryRun
    Run the checks and print what would happen, but do not commit or push.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts/sync_github.ps1

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts/sync_github.ps1 `
        -Message "Group segmentation models by modality"
#>

[CmdletBinding()]
param(
    [string]$Message = "Sync local changes",
    [string]$Remote = "origin",
    [string]$Branch = "",
    [switch]$DryRun
)

$ErrorActionPreference = "Continue"
$repoRoot = Split-Path -Parent $PSScriptRoot

function Invoke-Git {
    param([Parameter(Mandatory)][string[]]$GitArgs)
    # git writes progress/warnings to stderr; flatten everything to plain text so
    # PowerShell does not wrap it in ErrorRecord blocks.
    $lines = & git @GitArgs 2>&1 | ForEach-Object { "$_" }
    if ($lines) { $lines | Write-Host }
    return $LASTEXITCODE
}

function Invoke-GitChecked {
    param([Parameter(Mandatory)][string[]]$GitArgs)
    $code = Invoke-Git -GitArgs $GitArgs
    if ($code -ne 0) {
        throw "git $($GitArgs -join ' ') failed with exit code $code"
    }
}

function Get-GitIdentityArgs {
    # The repo may have no user.name/user.email configured; fall back to the
    # author of the last commit, then to the environment, so the script works
    # without touching git config.
    $name = (& git config user.name) 2>$null
    $email = (& git config user.email) 2>$null

    if (-not $name -or -not $email) {
        $last = @(& git log -1 --format="%an%n%ae" 2>$null)
        if ($last.Count -ge 2) {
            if (-not $name) { $name = $last[0] }
            if (-not $email) { $email = $last[1] }
        }
    }
    if (-not $name) { $name = $env:GIT_AUTHOR_NAME }
    if (-not $email) { $email = $env:GIT_AUTHOR_EMAIL }

    if (-not $name -or -not $email) {
        throw ("git identity unknown. Set it once for this repository, then re-run:" + [Environment]::NewLine +
               "  git config user.name  `"Your Name`"" + [Environment]::NewLine +
               "  git config user.email `"you@example.com`"")
    }
    return @("-c", "user.name=$name", "-c", "user.email=$email")
}

function Test-RemoteBranch {
    param([string]$Ref)
    & git rev-parse --verify --quiet $Ref *> $null
    return $LASTEXITCODE -eq 0
}

Push-Location $repoRoot
try {
    if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
        throw "git is not installed or not on PATH"
    }
    $inside = (& git rev-parse --is-inside-work-tree 2>$null)
    if ($LASTEXITCODE -ne 0 -or "$inside".Trim() -ne "true") {
        throw "$repoRoot is not a git work tree"
    }
    if (-not $Branch) {
        $Branch = (& git rev-parse --abbrev-ref HEAD).Trim()
    }
    if (-not $Branch -or $Branch -eq "HEAD") {
        throw "no branch checked out; pass -Branch explicitly"
    }

    Write-Host "repository : $repoRoot"
    Write-Host "remote     : $Remote"
    Write-Host "branch     : $Branch"
    Write-Host ""

    Write-Host "==> fetching $Remote"
    Invoke-GitChecked @("fetch", $Remote, "--prune")

    $remoteRef = "$Remote/$Branch"
    if (Test-RemoteBranch $remoteRef) {
        $counts = ((& git rev-list --left-right --count "HEAD...$remoteRef") -split '\s+')
        $ahead = [int]$counts[0]
        $behind = [int]$counts[1]
        Write-Host "==> local is ahead by $ahead, behind by $behind"

        if ($behind -gt 0) {
            Write-Host "==> rebasing onto $remoteRef"
            $env:GIT_EDITOR = "true"
            $env:GIT_SEQUENCE_EDITOR = "true"
            $code = Invoke-Git -GitArgs @("rebase", $remoteRef)
            if ($code -ne 0) {
                Invoke-Git -GitArgs @("rebase", "--abort") | Out-Null
                throw "rebase onto $remoteRef failed; conflicts were left unresolved and the rebase was aborted. Resolve them manually, then re-run."
            }
        }
    }
    else {
        Write-Host "==> $remoteRef does not exist yet; the push will create it"
    }

    $dirty = @(& git status --porcelain)
    if ($DryRun) {
        if ($dirty.Count -gt 0) {
            Write-Host "==> [dry run] would commit $($dirty.Count) changed path(s) with message: $Message"
            $dirty | ForEach-Object { Write-Host "    $_" }
        }
        else {
            Write-Host "==> nothing to commit"
        }
        Write-Host "==> [dry run] would push $Branch to $Remote"
        Write-Host ""
        Write-Host "dry run finished, nothing was committed or pushed"
        exit 0
    }

    Write-Host "==> staging changes"
    Invoke-GitChecked @("add", "-A")

    $staged = Invoke-Git -GitArgs @("diff", "--cached", "--quiet")
    if ($staged -ne 0) {
        Write-Host "==> committing: $Message"
        $identity = Get-GitIdentityArgs
        Invoke-GitChecked (@() + $identity + @("commit", "-m", $Message))
    }
    else {
        Write-Host "==> nothing to commit"
    }

    Write-Host "==> pushing $Branch to $Remote"
    Invoke-GitChecked @("push", $Remote, $Branch)

    Write-Host ""
    Invoke-Git -GitArgs @("status", "-sb")
    Write-Host ""
    Write-Host "synced $Branch with $remoteRef"
}
finally {
    Pop-Location
}
