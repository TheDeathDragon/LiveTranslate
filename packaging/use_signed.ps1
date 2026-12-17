# Replace a build output with its signed copy and fail the release if the signature is missing.

param(
    [Parameter(Mandatory = $true)][string]$Signed,
    [Parameter(Mandatory = $true)][string]$Target,
    [Parameter(Mandatory = $true)][string]$Policy
)

$ErrorActionPreference = "Stop"
$sig = Get-AuthenticodeSignature -LiteralPath $Signed
Write-Host "$Signed : $($sig.Status), $($sig.SignerCertificate.Subject)"
if (-not $sig.SignerCertificate) { throw "Not signed: $Signed" }
if ($sig.Status -eq "HashMismatch") { throw "Signature does not match the file: $Signed" }
# The test certificate is self-signed, so only release signatures validate
if ($Policy -ne "test-signing" -and $sig.Status -ne "Valid") { throw "Signature is $($sig.Status): $Signed" }
Copy-Item -LiteralPath $Signed -Destination $Target -Force
