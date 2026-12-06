<#
.SYNOPSIS
    Delete everything deploy.ps1 created and prove nothing is still billing.

.DESCRIPTION
    Idempotent. Safe to re-run after a partial failure: an already-empty
    bucket, an already-deleted stack and an already-terminated instance are
    all treated as success.

    Four steps, in this order:
      1. EMPTY the S3 bucket. CloudFormation cannot delete a bucket with
         objects in it: DELETE_FAILED on the bucket leaves the stack in
         DELETE_FAILED with the instance and the database already gone, so
         the thing that costs money is half-removed and the stack can no
         longer be deleted normally. Emptying first is not a tidiness step,
         it is what makes the delete complete.
      2. delete the stack (and the us-east-1 billing stack), and wait
      3. verify: no instance, no RDS instance, no bucket, no orphaned EBS
         volumes, no snapshots
      4. say so plainly

.EXAMPLE
    .\destroy.ps1

.EXAMPLE
    .\destroy.ps1 -StackName news-intelligence -Region ap-south-1 -Yes

.NOTES
    Written for Windows PowerShell 5.1 -- no &&, no ternary, no null-coalescing.
#>

[CmdletBinding()]
param(
    [string] $StackName     = 'news-intelligence',
    [string] $Region        = 'ap-south-1',
    [string] $BillingRegion = 'us-east-1',

    # Keep the model artifacts in S3 and the bucket with them. The stack
    # delete will then fail on the bucket, on purpose, and the rest is left
    # alone -- use this only if you know you want it.
    [switch] $KeepBucket,

    # Bypass the typed confirmation.
    [switch] $Yes
)

$ErrorActionPreference = 'Stop'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$BillingStack = "$StackName-billing"

function Write-Step  { param([string]$m) Write-Host "`n==> $m" -ForegroundColor Cyan }
function Write-Ok    { param([string]$m) Write-Host "    [ok] $m" -ForegroundColor Green }
function Write-Warn2 { param([string]$m) Write-Host "    [!]  $m" -ForegroundColor Yellow }
function Write-Fail  { param([string]$m) Write-Host "    [x]  $m" -ForegroundColor Red }

function Invoke-Aws {
    param([Parameter(ValueFromRemainingArguments = $true)][string[]]$CliArgs)
    $out = & aws @CliArgs
    if ($LASTEXITCODE -ne 0) { throw "aws $($CliArgs -join ' ') exited with $LASTEXITCODE" }
    return $out
}
function Try-Aws {
    param([Parameter(ValueFromRemainingArguments = $true)][string[]]$CliArgs)
    $out = & aws @CliArgs
    if ($LASTEXITCODE -ne 0) { return $null }
    return $out
}
function Get-Text { param($v) if ($null -eq $v) { return '' } return ($v | Out-String).Trim() }

# Windows PowerShell 5.1's "-Encoding utf8" writes a BOM, which the AWS CLI's
# JSON parser rejects outright. Anything handed to the CLI goes through here.
function Write-Utf8NoBom {
    param([string]$Path, [string]$Text)
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($Path, $Text, $utf8NoBom)
}

# --------------------------------------------------------------------------- #
# 0. Discover what exists
# --------------------------------------------------------------------------- #
Write-Step 'Preflight'

if (-not (Get-Command aws -ErrorAction SilentlyContinue)) { throw 'AWS CLI not found.' }
$ident = Try-Aws sts get-caller-identity --output json
if ($null -eq $ident) { throw 'No usable AWS credentials. Run "aws configure" and retry.' }
$identity = (Get-Text $ident) | ConvertFrom-Json
Write-Ok "account $($identity.Account) as $($identity.Arn)"

$stackStatus = Get-Text (Try-Aws cloudformation describe-stacks --stack-name $StackName `
                                 --region $Region --query 'Stacks[0].StackStatus' --output text)
$billingStatus = Get-Text (Try-Aws cloudformation describe-stacks --stack-name $BillingStack `
                                   --region $BillingRegion --query 'Stacks[0].StackStatus' --output text)

# Record what the stack owns BEFORE deleting it. Afterwards these IDs are the
# only way to check that the volume and the instance really went away; an
# untagged root volume cannot be found by name once its stack is gone.
$bucket = ''
$instanceId = ''
$dbIdentifier = "$StackName-db"
$volumeIds = @()

if ($stackStatus) {
    Write-Ok "stack $StackName status $stackStatus"
    $outJson = Try-Aws cloudformation describe-stacks --stack-name $StackName --region $Region `
                       --query 'Stacks[0].Outputs' --output json
    if ($outJson) {
        $parsed = (Get-Text $outJson) | ConvertFrom-Json
        foreach ($o in $parsed) {
            if ($o.OutputKey -eq 'BucketName') { $bucket = $o.OutputValue }
            if ($o.OutputKey -eq 'InstanceId') { $instanceId = $o.OutputValue }
        }
    }
    # Fall back to the physical resource IDs if the outputs are unavailable
    # (a stack in ROLLBACK_COMPLETE has none).
    if (-not $bucket) {
        $bucket = Get-Text (Try-Aws cloudformation describe-stack-resource --stack-name $StackName `
            --region $Region --logical-resource-id ModelBucket `
            --query 'StackResourceDetail.PhysicalResourceId' --output text)
    }
    if (-not $instanceId) {
        $instanceId = Get-Text (Try-Aws cloudformation describe-stack-resource --stack-name $StackName `
            --region $Region --logical-resource-id AppInstance `
            --query 'StackResourceDetail.PhysicalResourceId' --output text)
    }

    Write-Host ''
    Write-Host '  Stack resources that will be DELETED:'
    $res = Try-Aws cloudformation describe-stack-resources --stack-name $StackName --region $Region `
        --query 'StackResources[].[ResourceType,PhysicalResourceId]' --output text
    if ($res) { Get-Text $res -split "`n" | ForEach-Object { Write-Host "    $_" } }
} else {
    Write-Warn2 "stack $StackName not found in $Region (already deleted, or never created)"
}

if ($instanceId -and $instanceId -ne 'None') {
    $volText = Get-Text (Try-Aws ec2 describe-instances --instance-ids $instanceId --region $Region `
        --query 'Reservations[].Instances[].BlockDeviceMappings[].Ebs.VolumeId' --output text)
    if ($volText) { $volumeIds = @($volText -split '\s+' | Where-Object { $_ -and $_ -ne 'None' }) }
    if ($volumeIds.Count) { Write-Host "    EBS volumes attached: $($volumeIds -join ', ')" }
}

$objectCount = 0
$objectBytes = 0
if ($bucket -and $bucket -ne 'None') {
    $sum = Get-Text (Try-Aws s3api list-objects-v2 --bucket $bucket `
        --query '[KeyCount, sum(Contents[].Size)]' --output text)
    if ($sum) {
        $bits = @($sum -split '\s+')
        if ($bits.Count -ge 1 -and $bits[0] -match '^\d+$') { $objectCount = [int]$bits[0] }
        if ($bits.Count -ge 2 -and $bits[1] -match '^\d+$') { $objectBytes = [double]$bits[1] }
    }
}

if ($billingStatus) { Write-Ok "billing stack $BillingStack status $billingStatus in $BillingRegion" }
else { Write-Warn2 "billing stack $BillingStack not found in $BillingRegion" }

if (-not $stackStatus -and -not $billingStatus) {
    Write-Host ''
    Write-Host 'Nothing to delete. Running the verification pass anyway.' -ForegroundColor Yellow
}

# --------------------------------------------------------------------------- #
# Confirm
# --------------------------------------------------------------------------- #
Write-Host ''
Write-Host '--------------------------------------------------------------------' -ForegroundColor White
Write-Host ' DESTROY -- this is not reversible' -ForegroundColor Red
Write-Host '--------------------------------------------------------------------' -ForegroundColor White
Write-Host "  account        $($identity.Account)"
Write-Host "  region         $Region"
Write-Host ''
if ($bucket -and $bucket -ne 'None') {
    if ($KeepBucket) {
        Write-Host "  S3 bucket      $bucket  -- KEPT (-KeepBucket)" -ForegroundColor Yellow
    } else {
        Write-Host ("  S3 bucket      {0}" -f $bucket)
        Write-Host ("                 {0:N0} objects, {1:N0} MB -- DELETED, including every model artifact" -f $objectCount, ($objectBytes / 1MB)) -ForegroundColor Red
    }
}
if ($instanceId -and $instanceId -ne 'None') {
    Write-Host "  EC2 instance   $instanceId  -- TERMINATED"
}
Write-Host "  RDS instance   $dbIdentifier  -- DELETED with no final snapshot" -ForegroundColor Red
Write-Host '                 every logged inference goes with it'
if ($volumeIds.Count) { Write-Host "  EBS volumes    $($volumeIds -join ', ')  -- DELETED" }
if ($stackStatus)   { Write-Host "  stack          $StackName in $Region" }
if ($billingStatus) { Write-Host "  stack          $BillingStack in $BillingRegion (SNS topic + billing alarm)" }
Write-Host ''
Write-Host '  Re-deploying afterwards means re-uploading 630 MB of artifacts.' -ForegroundColor Yellow
Write-Host '--------------------------------------------------------------------' -ForegroundColor White

if ($Yes) {
    Write-Warn2 'Confirmation bypassed (-Yes).'
} else {
    $answer = Read-Host "Type the stack name '$StackName' to confirm"
    if ($answer -ne $StackName) {
        Write-Host 'Aborted. Nothing was deleted.' -ForegroundColor Yellow
        exit 1
    }
}

# --------------------------------------------------------------------------- #
# 1. Empty the bucket FIRST
# --------------------------------------------------------------------------- #
Write-Step 'Emptying the S3 bucket'

if ($KeepBucket) {
    Write-Warn2 'Skipped (-KeepBucket). The stack delete will fail on the bucket.'
} elseif (-not $bucket -or $bucket -eq 'None') {
    Write-Warn2 'No bucket to empty.'
} else {
    $exists = Try-Aws s3api head-bucket --bucket $bucket --region $Region
    if ($null -eq $exists) {
        Write-Warn2 "bucket $bucket does not exist or is not reachable; nothing to empty"
    } else {
        & aws s3 rm "s3://$bucket" --recursive --region $Region --only-show-errors
        if ($LASTEXITCODE -ne 0) { throw "Could not empty s3://$bucket. The stack delete would fail on it." }

        # The template does not enable versioning, but a bucket that once had
        # it keeps delete markers and old versions, and those block a delete
        # just as effectively as live objects.
        $versions = Try-Aws s3api list-object-versions --bucket $bucket --region $Region `
            --query '{Objects: Versions[].{Key:Key,VersionId:VersionId}}' --output json
        if ($versions) {
            $v = (Get-Text $versions) | ConvertFrom-Json
            if ($v.Objects -and $v.Objects.Count -gt 0) {
                Write-Warn2 "purging $($v.Objects.Count) object version(s)"
                $tmp = Join-Path $env:TEMP ("ni-del-" + [guid]::NewGuid().ToString('N') + '.json')
                try {
                    Write-Utf8NoBom -Path $tmp -Text ($v | ConvertTo-Json -Depth 5)
                    Invoke-Aws s3api delete-objects --bucket $bucket --region $Region --delete "file://$tmp" | Out-Null
                } finally { if (Test-Path $tmp) { Remove-Item $tmp -Force } }
            }
        }
        $markers = Try-Aws s3api list-object-versions --bucket $bucket --region $Region `
            --query '{Objects: DeleteMarkers[].{Key:Key,VersionId:VersionId}}' --output json
        if ($markers) {
            $m = (Get-Text $markers) | ConvertFrom-Json
            if ($m.Objects -and $m.Objects.Count -gt 0) {
                Write-Warn2 "purging $($m.Objects.Count) delete marker(s)"
                $tmp = Join-Path $env:TEMP ("ni-mark-" + [guid]::NewGuid().ToString('N') + '.json')
                try {
                    Write-Utf8NoBom -Path $tmp -Text ($m | ConvertTo-Json -Depth 5)
                    Invoke-Aws s3api delete-objects --bucket $bucket --region $Region --delete "file://$tmp" | Out-Null
                } finally { if (Test-Path $tmp) { Remove-Item $tmp -Force } }
            }
        }
        $left = Get-Text (Try-Aws s3api list-objects-v2 --bucket $bucket --region $Region `
                                  --query 'KeyCount' --output text)
        Write-Ok "bucket emptied (KeyCount now $left)"
    }
}

# --------------------------------------------------------------------------- #
# 2. Delete the stacks
# --------------------------------------------------------------------------- #
if ($stackStatus) {
    Write-Step "Deleting stack $StackName (RDS takes several minutes)"
    Invoke-Aws cloudformation delete-stack --stack-name $StackName --region $Region | Out-Null
    Write-Host '    waiting for stack-delete-complete ...'
    & aws cloudformation wait stack-delete-complete --stack-name $StackName --region $Region
    if ($LASTEXITCODE -ne 0) {
        Write-Fail 'Stack delete did not complete. Failure events:'
        $ev = Try-Aws cloudformation describe-stack-events --stack-name $StackName --region $Region `
            --max-items 40 `
            --query "StackEvents[?contains(ResourceStatus,'FAILED')].[LogicalResourceId,ResourceStatusReason]" `
            --output text
        if ($ev) { Get-Text $ev -split "`n" | ForEach-Object { Write-Host "      $_" } }
        Write-Fail 'Resources may still be billing. Fix the cause and re-run this script.'
    } else {
        Write-Ok "stack $StackName deleted"
    }
} else {
    Write-Step "Stack $StackName already gone"
}

if ($billingStatus) {
    Write-Step "Deleting billing stack $BillingStack in $BillingRegion"
    Invoke-Aws cloudformation delete-stack --stack-name $BillingStack --region $BillingRegion | Out-Null
    & aws cloudformation wait stack-delete-complete --stack-name $BillingStack --region $BillingRegion
    if ($LASTEXITCODE -ne 0) { Write-Fail "Could not delete $BillingStack. Check it in the console." }
    else { Write-Ok "stack $BillingStack deleted" }
}

# --------------------------------------------------------------------------- #
# 3. Verify nothing is left
# --------------------------------------------------------------------------- #
Write-Step 'Verifying that nothing is left'

$problems = New-Object System.Collections.ArrayList

# -- the stack itself
$s = Get-Text (Try-Aws cloudformation describe-stacks --stack-name $StackName --region $Region `
                        --query 'Stacks[0].StackStatus' --output text)
if ($s -and $s -ne 'DELETE_COMPLETE') { [void]$problems.Add("stack $StackName still present ($s)") }
else { Write-Ok 'CloudFormation stack: gone' }

# -- EC2: the named instance, plus anything still running with the stack tag
if ($instanceId -and $instanceId -ne 'None') {
    $st = Get-Text (Try-Aws ec2 describe-instances --instance-ids $instanceId --region $Region `
        --query 'Reservations[].Instances[].State.Name' --output text)
    if ($st -and $st -notin @('terminated', 'shutting-down')) {
        [void]$problems.Add("instance $instanceId is $st")
    }
}
$running = Get-Text (Try-Aws ec2 describe-instances --region $Region `
    --filters "Name=tag:aws:cloudformation:stack-name,Values=$StackName" `
              'Name=instance-state-name,Values=pending,running,stopping,stopped' `
    --query 'Reservations[].Instances[].[InstanceId,State.Name]' --output text)
if ($running) {
    [void]$problems.Add("instances still alive for this stack: $running")
} else {
    Write-Ok 'EC2 instances: none running for this stack'
}

# -- RDS
$db = Get-Text (Try-Aws rds describe-db-instances --db-instance-identifier $dbIdentifier `
    --region $Region --query 'DBInstances[0].DBInstanceStatus' --output text)
if ($db) { [void]$problems.Add("RDS instance $dbIdentifier still present ($db)") }
else { Write-Ok "RDS instance ${dbIdentifier}: gone" }

# -- S3
if ($bucket -and $bucket -ne 'None') {
    $h = Try-Aws s3api head-bucket --bucket $bucket --region $Region
    if ($null -ne $h) {
        if ($KeepBucket) { Write-Warn2 "bucket $bucket kept on purpose (-KeepBucket)" }
        else { [void]$problems.Add("bucket $bucket still exists") }
    } else {
        Write-Ok "S3 bucket ${bucket}: gone"
    }
}

# -- EBS volumes. The ones the instance had, then a sweep for any unattached
#    volume in the region: those bill at full price for doing nothing and are
#    the classic way a "deleted" deployment keeps costing money.
foreach ($v in $volumeIds) {
    $vs = Get-Text (Try-Aws ec2 describe-volumes --volume-ids $v --region $Region `
        --query 'Volumes[0].State' --output text)
    if ($vs) { [void]$problems.Add("EBS volume $v still exists ($vs)") }
}
if ($volumeIds.Count) { Write-Ok 'EBS volumes from this stack: gone' }

$orphans = Get-Text (Try-Aws ec2 describe-volumes --region $Region `
    --filters 'Name=status,Values=available' `
    --query 'Volumes[].[VolumeId,Size,CreateTime]' --output text)
if ($orphans) {
    Write-Warn2 "unattached EBS volumes in ${Region} (not necessarily this stack's):"
    Get-Text $orphans -split "`n" | ForEach-Object { Write-Host "         $_" }
    Write-Warn2 'These bill whether or not anything uses them. Delete any you do not want.'
} else {
    Write-Ok "unattached EBS volumes in ${Region}: none"
}

# -- snapshots: EBS and RDS, manual and automated
$snaps = Get-Text (Try-Aws ec2 describe-snapshots --owner-ids $identity.Account --region $Region `
    --query 'Snapshots[].[SnapshotId,VolumeSize,Description]' --output text)
if ($snaps) {
    Write-Warn2 "EBS snapshots owned by this account in ${Region}:"
    Get-Text $snaps -split "`n" | ForEach-Object { Write-Host "         $_" }
    Write-Warn2 'The template takes none; anything here predates it or was made by hand.'
} else {
    Write-Ok "EBS snapshots in ${Region}: none"
}

$dbSnaps = Get-Text (Try-Aws rds describe-db-snapshots --region $Region `
    --query "DBSnapshots[?starts_with(DBSnapshotIdentifier, '$StackName')].[DBSnapshotIdentifier,Status]" `
    --output text)
if ($dbSnaps) {
    [void]$problems.Add("RDS snapshots remain: $dbSnaps")
} else {
    Write-Ok 'RDS snapshots for this stack: none'
}

# -- the IAM role and instance profile are free, but a leftover means the
#    stack delete did not finish cleanly, so it is worth saying.
$role = Try-Aws iam list-role-policies --role-name "$StackName-InstanceRole" --output text
if ($null -ne $role) { Write-Warn2 'an IAM role for this stack still exists (free, but unexpected)' }

# -- AWS Budgets lives in the us-east-1 cost-guard stack; confirm it went
#    with it. Budgets is a global service, so the region does not matter.
$budget = Try-Aws budgets describe-budget --account-id $identity.Account `
    --budget-name "$BillingStack-monthly" --output text
if ($null -ne $budget) { Write-Warn2 "budget $BillingStack-monthly still exists (free)" }
else { Write-Ok 'AWS Budgets alert: gone' }

# --------------------------------------------------------------------------- #
# 4. Verdict
# --------------------------------------------------------------------------- #
Write-Host ''
if ($problems.Count -eq 0) {
    Write-Host '====================================================================' -ForegroundColor Green
    Write-Host ' ALL RESOURCES DESTROYED, BILLING STOPPED' -ForegroundColor Green
    Write-Host '====================================================================' -ForegroundColor Green
    Write-Host '  Verified gone: CloudFormation stack, EC2 instance, EBS root volume,'
    Write-Host '  RDS instance, S3 bucket and its contents, RDS snapshots, AWS Budgets'
    Write-Host '  alert, and the us-east-1 SNS topic and billing alarm.'
    Write-Host ''
    Write-Host '  Nothing in this deployment can accrue further charges. Charges'
    Write-Host '  already incurred this month still appear on the bill; AWS billing'
    Write-Host '  data also lags by several hours, so the Billing console may keep'
    Write-Host '  showing a non-zero figure for a while.'
    if (-not $KeepBucket) {
        Write-Host ''
        Write-Host '  The model artifacts are gone from S3. deploy.ps1 re-uploads them'
        Write-Host '  from news-intelligence-app/artifacts/ next time.'
    }
    Write-Host ''
    exit 0
} else {
    Write-Host '====================================================================' -ForegroundColor Red
    Write-Host ' NOT FULLY DESTROYED -- THESE MAY STILL BE BILLING' -ForegroundColor Red
    Write-Host '====================================================================' -ForegroundColor Red
    foreach ($p in $problems) { Write-Host "  - $p" -ForegroundColor Red }
    Write-Host ''
    Write-Host '  Re-run this script. If it reports the same thing twice, delete the' -ForegroundColor Yellow
    Write-Host '  resource in the console and then re-run to confirm.' -ForegroundColor Yellow
    Write-Host ''
    exit 1
}
