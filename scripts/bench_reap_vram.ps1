param(
    [string]$Model = "",
    [ValidateSet("server", "bench", "both", "kernel", "colibri")]
    [string]$Mode = "server",
    [string]$Contexts = "4096,32768,131072,1048576",
    [string]$KvType = "q4_0",
    [string]$SpecTypes = "none",
    [string]$SpecDraftNMax = "3",
    [int]$MaxTokens = 128,
    [int]$PromptWords = 180,
    [string]$Tag = "latest"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$LlamaDir = Join-Path $Root "tools\llama"
$env:PATH = "$LlamaDir;$env:PATH"

$pyArgs = @(
    (Join-Path $Root "benchmarks\bench_reap_vram.py"),
    "--mode", $Mode,
    "--contexts", $Contexts,
    "--kv-type", $KvType,
    "--spec-types", $SpecTypes,
    "--spec-draft-n-max", $SpecDraftNMax,
    "--max-tokens", "$MaxTokens",
    "--prompt-words", "$PromptWords",
    "--tag", $Tag
)

if ($Model -ne "") {
    $pyArgs += @("--model", $Model)
} else {
    $pyArgs += @("--auto")
}

& python @pyArgs
exit $LASTEXITCODE
