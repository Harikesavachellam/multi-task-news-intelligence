<#
.SYNOPSIS
    Deploy the Multi-Task News Intelligence System to AWS free tier.

.DESCRIPTION
    Idempotent. Safe to re-run: the stack is updated rather than recreated,
    artifacts already in S3 with the same size are skipped, and the logging
    table is created with IF NOT EXISTS semantics.

    Four steps, in this order:
      1. create or update the CloudFormation stack, and wait
      2. upload model artifacts to S3 with upload_models_to_s3.py
      3. create the inference_log table with rds/init_db.py
      4. poll the public URL until it answers, then print it

    Step 3 runs ON THE INSTANCE, through AWS Systems Manager, not from this
    machine. The RDS instance is deliberately not publicly accessible and its
    security group admits only the EC2 security group, so nothing on a laptop
    can reach port 5432 -- which is the point. Running init_db.py over SSM is
    what lets the script verify the real DB_URL the app will use, from the
    place the app will use it.

.EXAMPLE
    .\deploy.ps1 -AlarmEmail you@example.com

.EXAMPLE
    .\deploy.ps1 -AlarmEmail you@example.com -MyIp 203.0.113.4/32 -Yes

.NOTES
    Requires: AWS CLI v2 with working credentials, Python with boto3.
    Written for Windows PowerShell 5.1 -- no &&, no ternary, no null-coalescing.
#>

[CmdletBinding()]
param(
    [string]   $StackName        = 'news-intelligence',
    [string]   $Region           = 'ap-south-1',

    # Billing metrics live only in us-east-1. See billing-alarm.yaml.
    [string]   $BillingRegion    = 'us-east-1',

    [Parameter(Mandatory = $true)]
    [string]   $AlarmEmail,

    # Your public IP as a CIDR. Auto-detected from checkip.amazonaws.com
    # when omitted; that is an AWS endpoint, so nothing is sent to a third
    # party and nothing but the request itself is disclosed.
    [string]   $MyIp             = '',

    # Omit on first run and one is generated and saved outside the repo.
    # Omit on a re-run and CloudFormation keeps the existing one.
    [string]   $DbPassword       = '',

    [string]   $KeyName          = '',
    [string]   $S3Prefix         = 'models',
    # t3.micro, not t2.micro: t2.micro is not free-tier eligible on accounts
    # using AWS's newer Free Tier plan. Same 1 GB of RAM, twice the vCPU.
    [ValidateSet('t2.micro', 't3.micro')]
    [string]   $InstanceType     = 't3.micro',
    [ValidateSet('db.t3.micro', 'db.t4g.micro')]
    [string]   $DbInstanceClass  = 'db.t3.micro',
    [string]   $RepoUrl          = 'https://github.com/Harikesavachellam/multi-task-news-intelligence.git',
    [string]   $RepoBranch       = 'main',
    [int]      $BudgetUsd        = 5,

    [switch]   $SkipUpload,
    [switch]   $SkipBillingStack,

    # Leave the instance role strictly S3-read-only, with no
    # AmazonSSMManagedInstanceCore. Step 3 then cannot run from here, and the
    # instance bootstrap creates the table instead.
    [switch]   $NoSsm,

    [int]      $UrlTimeoutMinutes = 45,

    # Bypass the interactive confirmation (for CI or an unattended re-run).
    [switch]   $Yes
)

$ErrorActionPreference = 'Stop'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$ScriptDir   = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot    = (Resolve-Path (Join-Path $ScriptDir '..\..')).Path
$Template    = Join-Path $ScriptDir 'infra.yaml'
$BillingTpl  = Join-Path $ScriptDir 'billing-alarm.yaml'
$UploadPy    = Join-Path $ScriptDir 'upload_models_to_s3.py'
$ArtifactDir = Join-Path $RepoRoot 'news-intelligence-app\artifacts'
$BillingStack = "$StackName-billing"
$SecretDir   = Join-Path $env:USERPROFILE '.news-intelligence'

# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
function Write-Step    { param([string]$m) Write-Host "`n==> $m" -ForegroundColor Cyan }
function Write-Ok      { param([string]$m) Write-Host "    [ok] $m" -ForegroundColor Green }
function Write-Warn2   { param([string]$m) Write-Host "    [!]  $m" -ForegroundColor Yellow }
function Write-Fail    { param([string]$m) Write-Host "    [x]  $m" -ForegroundColor Red }

# Run the AWS CLI and throw on a non-zero exit. The CLI writes diagnostics to
# stderr itself, so there is no redirection here -- on Windows PowerShell 5.1
# redirecting a native command's stderr turns every line into an ErrorRecord.
function Invoke-Aws {
    param([Parameter(ValueFromRemainingArguments = $true)][string[]]$CliArgs)
    $out = & aws @CliArgs
    if ($LASTEXITCODE -ne 0) {
        throw "aws $($CliArgs -join ' ') exited with $LASTEXITCODE"
    }
    return $out
}

# Same, but a failure is an expected answer rather than an error.
function Try-Aws {
    param([Parameter(ValueFromRemainingArguments = $true)][string[]]$CliArgs)
    $out = & aws @CliArgs
    if ($LASTEXITCODE -ne 0) { return $null }
    return $out
}

# The AWS CLI returns text output as an array of lines; collapse it to one
# trimmed string, and treat "no answer" as empty rather than $null.
function Get-Text {
    param($Value)
    if ($null -eq $Value) { return '' }
    return ($Value | Out-String).Trim()
}

# Windows PowerShell 5.1's "-Encoding utf8" writes a BOM, and the AWS CLI's
# JSON parser rejects a file that starts with one:
#   Error parsing parameter '--parameters': Expected: '=', received: '<U+FEFF>'
# Every file handed to another program, and every file read back as a plain
# string, has to go through here.
function Write-Utf8NoBom {
    param([string]$Path, [string]$Text)
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($Path, $Text, $utf8NoBom)
}

function New-DbPassword {
    # 24 characters from [A-Za-z0-9_.-] -- the set infra.yaml allows, which
    # excludes everything that would break a SQLAlchemy URL or a sourced
    # shell file. ~140 bits.
    $alphabet = [char[]]'abcdefghijkmnopqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789-_.'
    $bytes = New-Object 'byte[]' 24
    $rng = New-Object System.Security.Cryptography.RNGCryptoServiceProvider
    try { $rng.GetBytes($bytes) } finally { $rng.Dispose() }
    $chars = foreach ($b in $bytes) { $alphabet[$b % $alphabet.Length] }
    return (-join $chars)
}

function Get-StackStatus {
    param([string]$Name, [string]$InRegion)
    $s = Try-Aws cloudformation describe-stacks --stack-name $Name --region $InRegion `
                 --query 'Stacks[0].StackStatus' --output text
    if ($null -eq $s) { return $null }
    return ($s | Out-String).Trim()
}

function Get-StackOutputs {
    param([string]$Name, [string]$InRegion)
    $json = Invoke-Aws cloudformation describe-stacks --stack-name $Name --region $InRegion `
                       --query 'Stacks[0].Outputs' --output json
    $map = @{}
    $parsed = ($json | Out-String) | ConvertFrom-Json
    foreach ($o in $parsed) { $map[$o.OutputKey] = $o.OutputValue }
    return $map
}

function Show-StackFailures {
    param([string]$Name, [string]$InRegion)
    Write-Fail "Recent failure events for $Name :"
    $ev = Try-Aws cloudformation describe-stack-events --stack-name $Name --region $InRegion `
                  --max-items 60 `
                  --query "StackEvents[?contains(ResourceStatus,'FAILED')].[LogicalResourceId,ResourceStatus,ResourceStatusReason]" `
                  --output text
    if ($ev) { $ev | ForEach-Object { Write-Host "      $_" } }
    else     { Write-Host '      (none reported)' }
}

# Run a shell command on the instance through SSM and return its stdout.
function Invoke-OnInstance {
    param(
        [string]$InstanceId,
        [string]$ShellCommand,
        [int]   $TimeoutSec = 600,
        [switch]$AllowFailure
    )
    # The payload goes through a file, not an argument. Windows PowerShell 5.1
    # does not quote native-command arguments the way the receiving program
    # expects, so inline JSON arrives at aws.exe with its double quotes
    # stripped:
    #   JSON received: {commands:[...]}
    #   Invalid JSON: Expecting property name enclosed in double quotes
    # file:// sidesteps the whole quoting layer. Same reason create-stack
    # takes its parameters from a file.
    $payload = @{ commands = @($ShellCommand) } | ConvertTo-Json -Compress
    $cmdFile = Join-Path $env:TEMP ("ni-ssm-" + [guid]::NewGuid().ToString('N') + '.json')
    try {
        Write-Utf8NoBom -Path $cmdFile -Text $payload
        $cmdId = Invoke-Aws ssm send-command `
            --instance-ids $InstanceId `
            --document-name 'AWS-RunShellScript' `
            --comment 'news-intelligence deploy' `
            --timeout-seconds $TimeoutSec `
            --parameters "file://$cmdFile" `
            --region $Region `
            --query 'Command.CommandId' --output text
    } finally {
        if (Test-Path $cmdFile) { Remove-Item $cmdFile -Force }
    }
    $cmdId = ($cmdId | Out-String).Trim()

    $deadline = (Get-Date).AddSeconds($TimeoutSec + 60)
    while ((Get-Date) -lt $deadline) {
        Start-Sleep -Seconds 6
        $inv = Try-Aws ssm get-command-invocation --command-id $cmdId `
                       --instance-id $InstanceId --region $Region --output json
        if ($null -eq $inv) { continue }
        $o = ($inv | Out-String) | ConvertFrom-Json
        if ($o.Status -in @('Pending', 'InProgress', 'Delayed')) { continue }
        $text = "$($o.StandardOutputContent)"
        if ($o.StandardErrorContent) { $text = $text + "`n[stderr]`n" + $o.StandardErrorContent }
        if ($o.Status -ne 'Success' -and -not $AllowFailure) {
            throw "Remote command $($o.Status):`n$text"
        }
        return [pscustomobject]@{ Status = $o.Status; Output = $text }
    }
    throw "Remote command did not finish within $TimeoutSec s"
}

function Confirm-Or-Exit {
    param([string]$Prompt)
    if ($Yes) {
        Write-Warn2 'Confirmation bypassed (-Yes).'
        return
    }
    $answer = Read-Host "$Prompt  Type 'yes' to continue"
    if ($answer -ne 'yes') {
        Write-Host 'Aborted. Nothing was created.' -ForegroundColor Yellow
        exit 1
    }
}

# --------------------------------------------------------------------------- #
# 0. Preflight
# --------------------------------------------------------------------------- #
Write-Step 'Preflight'

if (-not (Get-Command aws -ErrorAction SilentlyContinue)) {
    throw 'AWS CLI not found. Install AWS CLI v2 and run "aws configure".'
}
$awsVersion = (& aws --version | Out-String).Trim()
Write-Ok $awsVersion

$ident = Try-Aws sts get-caller-identity --output json
if ($null -eq $ident) {
    throw 'No usable AWS credentials. Run "aws configure" (or "aws sso login") and retry.'
}
$identity = ($ident | Out-String) | ConvertFrom-Json
Write-Ok "account $($identity.Account) as $($identity.Arn)"

foreach ($f in @($Template, $BillingTpl, $UploadPy)) {
    if (-not (Test-Path $f)) { throw "Missing file: $f" }
}
Write-Ok 'templates and upload script present'

$python = $null
foreach ($candidate in @('python', 'py', 'python3')) {
    if (Get-Command $candidate -ErrorAction SilentlyContinue) { $python = $candidate; break }
}
if (-not $python) { throw 'Python not found on PATH; it is needed for upload_models_to_s3.py.' }
& $python -c "import boto3" | Out-Null
if ($LASTEXITCODE -ne 0) { throw "boto3 is not installed for '$python'. Run: $python -m pip install boto3" }
Write-Ok "$python with boto3"

if (-not $SkipUpload) {
    if (-not (Test-Path $ArtifactDir)) {
        throw "Artifacts not found at $ArtifactDir. They are not in git; put them there or pass -SkipUpload."
    }
    $artifactBytes = (Get-ChildItem $ArtifactDir -Recurse -File | Measure-Object -Property Length -Sum).Sum
    Write-Ok ("artifacts: {0:N0} MB at {1}" -f ($artifactBytes / 1MB), $ArtifactDir)
}

# Is the instance type offered in this region at all?
$offered = Invoke-Aws ec2 describe-instance-type-offerings --region $Region `
    --filters "Name=instance-type,Values=$InstanceType" `
    --query 'InstanceTypeOfferings[0].InstanceType' --output text
if (($offered | Out-String).Trim() -ne $InstanceType) {
    throw "$InstanceType is not offered in $Region. Pick another free-tier type or another region."
}
Write-Ok "$InstanceType is offered in $Region"

# Being offered is not the same as being allowed. Accounts on AWS's newer
# Free Tier plan can only launch free-tier-eligible types, and RunInstances
# refuses anything else outright:
#   "The specified instance type is not eligible for Free Tier."
# That refusal arrives as a CREATE_FAILED fifteen minutes into the stack,
# after RDS has already been built, so it is worth one API call up front.
$eligibleText = Get-Text (Try-Aws ec2 describe-instance-types --region $Region `
    --filters 'Name=free-tier-eligible,Values=true' `
    --query 'InstanceTypes[].InstanceType' --output text)
$eligible = @()
if ($eligibleText) { $eligible = @($eligibleText -split '\s+' | Where-Object { $_ }) }

if ($eligible -contains $InstanceType) {
    Write-Ok "$InstanceType is free-tier eligible on this account"
} elseif ($eligible.Count -gt 0) {
    Write-Fail "$InstanceType is NOT free-tier eligible on this account."
    Write-Host "    Eligible types in ${Region}: $($eligible -join ', ')"
    $suggest = @($eligible | Where-Object { $_ -match '^t\d+i?\.micro$' })
    if ($suggest.Count -gt 0) {
        Write-Host "    Re-run with:  -InstanceType $($suggest[0])"
    }
    throw "Refusing to build a stack that RunInstances will reject."
} else {
    Write-Warn2 "Could not read the free-tier-eligible list; continuing with $InstanceType."
    Write-Warn2 'On a paid account that is correct. On a restricted free-tier'
    Write-Warn2 'account the instance will fail to launch.'
}

# Default VPC and its subnets. Nothing is created here.
$vpcId = (Invoke-Aws ec2 describe-vpcs --region $Region `
    --filters 'Name=is-default,Values=true' `
    --query 'Vpcs[0].VpcId' --output text | Out-String).Trim()
if ([string]::IsNullOrWhiteSpace($vpcId) -or $vpcId -eq 'None') {
    throw "No default VPC in $Region. Create one with: aws ec2 create-default-vpc --region $Region"
}
$subnetText = (Invoke-Aws ec2 describe-subnets --region $Region `
    --filters "Name=vpc-id,Values=$vpcId" 'Name=default-for-az,Values=true' `
    --query 'Subnets[].SubnetId' --output text | Out-String).Trim()
$subnets = @($subnetText -split '\s+' | Where-Object { $_ })
if ($subnets.Count -lt 2) {
    throw "RDS needs subnets in at least two availability zones; found $($subnets.Count) default subnet(s) in $vpcId."
}
Write-Ok "default VPC $vpcId with $($subnets.Count) subnets"

# Public IP for the SSH rule.
if ([string]::IsNullOrWhiteSpace($MyIp)) {
    try {
        $ip = (Invoke-WebRequest -Uri 'https://checkip.amazonaws.com' -UseBasicParsing -TimeoutSec 15).Content.Trim()
        $MyIp = "$ip/32"
        Write-Ok "detected your IP as $MyIp (port 22 will be open to this only)"
    } catch {
        throw 'Could not detect your public IP. Pass -MyIp 203.0.113.4/32 explicitly.'
    }
}
if ($MyIp -notmatch '^(\d{1,3}\.){3}\d{1,3}/\d{1,2}$') {
    throw "-MyIp must be a CIDR such as 203.0.113.4/32 (got '$MyIp')."
}

$existingStatus = Get-StackStatus -Name $StackName -InRegion $Region
$isUpdate = $false
if ($existingStatus) {
    Write-Ok "stack $StackName exists, status $existingStatus"
    if ($existingStatus -in @('ROLLBACK_COMPLETE', 'REVIEW_IN_PROGRESS', 'CREATE_FAILED')) {
        throw "Stack $StackName is in $existingStatus and cannot be updated. Run destroy.ps1 first."
    }
    if ($existingStatus -like '*IN_PROGRESS*') {
        throw "Stack $StackName is busy ($existingStatus). Wait for it to settle."
    }
    $isUpdate = $true
} else {
    Write-Ok "stack $StackName does not exist yet -- this will be a create"
}

# Password: supplied, generated on create, or kept on update.
$generated = $false
if ([string]::IsNullOrWhiteSpace($DbPassword)) {
    if ($isUpdate) {
        Write-Ok 'no -DbPassword given; CloudFormation will keep the existing one'
    } else {
        $DbPassword = New-DbPassword
        $generated = $true
        Write-Ok 'generated a 24-character database password'
    }
} else {
    if ($DbPassword -notmatch '^[A-Za-z0-9_.-]{12,41}$') {
        throw '-DbPassword must be 12-41 characters from [A-Za-z0-9_.-]. See infra.yaml for why.'
    }
}

# --------------------------------------------------------------------------- #
# 1. Plan, confirm, deploy
# --------------------------------------------------------------------------- #
$verb = 'CREATE'
if ($isUpdate) { $verb = 'UPDATE' }

Write-Host ''
Write-Host '--------------------------------------------------------------------' -ForegroundColor White
Write-Host " $verb  stack '$StackName'  in  $Region" -ForegroundColor White
Write-Host '--------------------------------------------------------------------' -ForegroundColor White
Write-Host "  account           $($identity.Account)"
Write-Host "  default VPC       $vpcId  (no new VPC, no NAT gateway)"
Write-Host ''
Write-Host '  Resources:'
Write-Host "    S3 bucket         $StackName-models-$($identity.Account)   (private, no versioning)"
Write-Host "    IAM role          read-only s3:GetObject + s3:ListBucket on $S3Prefix/ only"
if ($NoSsm) {
Write-Host '    IAM role          no SSM access (-NoSsm); step 3 runs in the instance bootstrap'
} else {
Write-Host '    IAM role          + AmazonSSMManagedInstanceCore (free; needed for step 3)'
}
Write-Host '    Security group    app: 80 from 0.0.0.0/0, 22 from ' -NoNewline; Write-Host $MyIp -ForegroundColor Yellow
Write-Host '    Security group    db:  5432 from the app security group only'
Write-Host "    RDS PostgreSQL    $DbInstanceClass, 20 GB gp2, single-AZ, not public, no backups"
Write-Host "    EC2 instance      $InstanceType, 20 GB gp3, Ubuntu 22.04 via SSM AMI parameter"
if ($SkipBillingStack) {
Write-Host '    cost guard        NONE (-SkipBillingStack): no billing alarm, no budget' -ForegroundColor Red
} else {
Write-Host "    second stack      $BillingStack in ${BillingRegion}:"
Write-Host "                      SNS topic + CloudWatch billing alarm at `$$BudgetUsd"
Write-Host "                      AWS Budgets alert at 80% actual / 100% forecast of `$$BudgetUsd"
}
Write-Host ''
Write-Host '  Then:'
if ($SkipUpload) {
Write-Host '    artifact upload   SKIPPED (-SkipUpload)'
} else {
Write-Host ("    upload            {0:N0} MB of model artifacts to S3" -f ($artifactBytes / 1MB))
}
Write-Host '    init_db.py        create inference_log on the new RDS instance (over SSM)'
Write-Host "    poll              http://<public ip>/ for up to $UrlTimeoutMinutes minutes"
Write-Host ''
Write-Host '  Cost, ap-south-1 list prices as of 2026-12:' -ForegroundColor Yellow
Write-Host '    Inside the 12-month free tier, this is about $0.01/month -- the' -ForegroundColor Yellow
Write-Host '    0.63 GB of artifacts in S3. Everything else is covered: 750 h of' -ForegroundColor Yellow
Write-Host '    t2.micro, 750 h of single-AZ db.t3.micro + 20 GB, 30 GB of EBS.' -ForegroundColor Yellow
Write-Host '    With the free tier gone or expired, about $32/month:' -ForegroundColor Yellow
Write-Host '      RDS instance $18.98  EC2 $9.05  RDS storage $2.62  EBS $1.82' -ForegroundColor Yellow
Write-Host '    The free tier is 12 months from account signup. If this account' -ForegroundColor Yellow
Write-Host '    is older than that, the $32 figure is the one that applies.' -ForegroundColor Yellow
Write-Host '    destroy.ps1 stops all of it; stopping EC2 alone does not.' -ForegroundColor Yellow
Write-Host '--------------------------------------------------------------------' -ForegroundColor White

Confirm-Or-Exit -Prompt "Proceed with the $verb above?"

# Parameters go in a temp file, not on the command line: an argument list is
# visible to every process on the box and lands in shell history.
$paramFile = Join-Path $env:TEMP ("ni-params-" + [guid]::NewGuid().ToString('N') + '.json')
try {
    $params = New-Object System.Collections.ArrayList
    function Add-Param {
        param([string]$Key, [string]$Value)
        [void]$params.Add([ordered]@{ ParameterKey = $Key; ParameterValue = $Value })
    }
    $ssmFlag = 'yes'
    if ($NoSsm) { $ssmFlag = 'no' }

    Add-Param 'SSHLocation'      $MyIp
    Add-Param 'KeyName'          $KeyName
    Add-Param 'EnableSSMAccess'  $ssmFlag
    Add-Param 'DBUsername'       'appuser'
    Add-Param 'DBName'           'newsintel'
    Add-Param 'DBInstanceClass'  $DbInstanceClass
    Add-Param 'InstanceType'     $InstanceType
    Add-Param 'RepoUrl'          $RepoUrl
    Add-Param 'RepoBranch'       $RepoBranch
    Add-Param 'S3Prefix'         $S3Prefix
    Add-Param 'VpcId'            $vpcId
    Add-Param 'SubnetIds'        ($subnets -join ',')

    if ([string]::IsNullOrWhiteSpace($DbPassword)) {
        [void]$params.Add([ordered]@{ ParameterKey = 'DBPassword'; UsePreviousValue = $true })
    } else {
        Add-Param 'DBPassword' $DbPassword
    }

    $json = $params | ConvertTo-Json -Depth 4
    # ConvertTo-Json emits a bare object, not an array, for a single element.
    if ($params.Count -eq 1) { $json = "[$json]" }
    Write-Utf8NoBom -Path $paramFile -Text $json

    # Prove the file is well-formed before the CLI sees it. When the CLI
    # cannot parse --parameters it echoes the whole file back in its error
    # message, password and all, into the console and any transcript. A
    # local check keeps that from ever happening.
    try {
        $check = [System.IO.File]::ReadAllText($paramFile) | ConvertFrom-Json
    } catch {
        throw "Built an unparseable parameter file at $paramFile -- refusing to pass it to the AWS CLI."
    }
    if ($check.Count -ne $params.Count) {
        throw "Parameter file round-tripped $($check.Count) entries, expected $($params.Count)."
    }

    # Readable only by the current user: this file holds the password.
    $acl = Get-Acl $paramFile
    $acl.SetAccessRuleProtection($true, $false)
    $acl.SetAccessRule((New-Object System.Security.AccessControl.FileSystemAccessRule(
        $env:USERNAME, 'FullControl', 'Allow')))
    Set-Acl -Path $paramFile -AclObject $acl

    Write-Step "$verb stack (RDS alone takes 10-15 minutes)"
    if ($isUpdate) {
        # Updates go through a change set rather than update-stack.
        #
        # update-stack reports the benign "nothing to change" case by exiting
        # non-zero with "No updates are to be performed." on STDERR, and
        # Windows PowerShell 5.1 gives no safe way to read a native command's
        # stderr -- 2>&1 turns every line into an ErrorRecord and flips $?.
        # Testing the captured stdout means testing an empty string, so a
        # re-run of an unchanged stack failed every time with an empty
        # message. A change set answers the same question in a field instead
        # of in prose, and it also lets the script print what it is about to
        # change before it changes it.
        $csName = "$StackName-" + (Get-Date -Format 'yyyyMMdd-HHmmss')
        Invoke-Aws cloudformation create-change-set `
            --stack-name $StackName --region $Region `
            --change-set-name $csName `
            --change-set-type UPDATE `
            --template-body "file://$Template" `
            --parameters "file://$paramFile" `
            --capabilities CAPABILITY_IAM | Out-Null

        # Polled, not waited on: the waiter treats an empty change set as a
        # terminal failure, which is the case this code exists to handle.
        $cs = $null
        $csDeadline = (Get-Date).AddMinutes(10)
        while ((Get-Date) -lt $csDeadline) {
            $csJson = Invoke-Aws cloudformation describe-change-set `
                --stack-name $StackName --change-set-name $csName `
                --region $Region --output json
            $cs = (Get-Text $csJson) | ConvertFrom-Json
            if ($cs.Status -notin @('CREATE_PENDING', 'CREATE_IN_PROGRESS')) { break }
            Start-Sleep -Seconds 5
        }

        if ($null -eq $cs) { throw "Change set $csName never reached a terminal state." }

        if ($cs.Status -eq 'FAILED') {
            $reason = "$($cs.StatusReason)"
            if ($reason -match "didn't contain changes|No updates are to be performed|not contain changes") {
                Write-Ok 'no stack changes needed (template and parameters already match)'
                Try-Aws cloudformation delete-change-set --stack-name $StackName `
                    --change-set-name $csName --region $Region | Out-Null
            } else {
                throw "Change set failed: $reason"
            }
        } else {
            Write-Host '    changes to apply:'
            foreach ($ch in $cs.Changes) {
                $rc = $ch.ResourceChange
                $repl = 'no'
                if ($rc.Replacement) { $repl = $rc.Replacement }
                Write-Host ("      {0,-8} {1,-22} {2,-28} replace={3}" -f `
                    $rc.Action, $rc.LogicalResourceId, $rc.ResourceType, $repl)
            }
            Invoke-Aws cloudformation execute-change-set --stack-name $StackName `
                --change-set-name $csName --region $Region | Out-Null
            Write-Host '    waiting for stack-update-complete ...'
            & aws cloudformation wait stack-update-complete --stack-name $StackName --region $Region
            if ($LASTEXITCODE -ne 0) { Show-StackFailures -Name $StackName -InRegion $Region; throw 'Stack update failed.' }
            Write-Ok 'stack updated'
        }
    } else {
        # --on-failure DELETE so a failed create cannot leave an RDS instance
        # billing in a CREATE_FAILED stack. The stack ID is captured because
        # describe-stack-events needs it once the stack name is gone.
        $stackId = Invoke-Aws cloudformation create-stack `
            --stack-name $StackName --region $Region `
            --template-body "file://$Template" `
            --parameters "file://$paramFile" `
            --capabilities CAPABILITY_IAM `
            --on-failure DELETE `
            --tags 'Key=Project,Value=news-intelligence' `
            --query 'StackId' --output text
        $stackId = ($stackId | Out-String).Trim()
        Write-Host '    waiting for stack-create-complete ...'
        & aws cloudformation wait stack-create-complete --stack-name $StackName --region $Region
        if ($LASTEXITCODE -ne 0) {
            Show-StackFailures -Name $stackId -InRegion $Region
            throw 'Stack creation failed. --on-failure DELETE means the resources were rolled back, so nothing should be billing; destroy.ps1 will confirm.'
        }
        Write-Ok 'stack created'
    }
} finally {
    if (Test-Path $paramFile) { Remove-Item $paramFile -Force }
}

if ($generated) {
    if (-not (Test-Path $SecretDir)) { New-Item -ItemType Directory -Path $SecretDir | Out-Null }
    $pwFile = Join-Path $SecretDir "$StackName-db-password.txt"
    # No BOM: this is read back as the password itself, and a leading U+FEFF
    # would silently become part of it.
    Write-Utf8NoBom -Path $pwFile -Text $DbPassword
    Write-Warn2 "Generated database password saved to $pwFile"
    Write-Warn2 'That path is outside the repository. Nothing in git holds this value.'
}

$out = Get-StackOutputs -Name $StackName -InRegion $Region
$bucket     = $out['BucketName']
$instanceId = $out['InstanceId']
$rdsEndpoint = $out['RDSEndpoint']
$publicUrl  = $out['PublicURL']

Write-Host ''
Write-Ok "bucket       $bucket"
Write-Ok "instance     $instanceId"
Write-Ok "rds          $rdsEndpoint"
Write-Ok "url          $publicUrl"

# --------------------------------------------------------------------------- #
# 1b. Billing alarm stack in us-east-1
# --------------------------------------------------------------------------- #
if ($SkipBillingStack) {
    Write-Warn2 'No cost guard was created (-SkipBillingStack). Nothing will warn you.'
} else {
    Write-Step "Cost guards in $BillingRegion (AWS/Billing metrics exist only there)"
    $bStatus = Get-StackStatus -Name $BillingStack -InRegion $BillingRegion
    $bArgs = @(
        'cloudformation', 'deploy',
        '--stack-name', $BillingStack,
        '--region', $BillingRegion,
        '--template-file', $BillingTpl,
        '--no-fail-on-empty-changeset',
        '--parameter-overrides', "AlarmEmail=$AlarmEmail", "ThresholdUsd=$BudgetUsd"
    )
    & aws @bArgs
    if ($LASTEXITCODE -ne 0) {
        Write-Fail 'The cost-guard stack failed, so NOTHING is watching the bill.'
        Show-StackFailures -Name $BillingStack -InRegion $BillingRegion
    } else {
        Write-Ok "billing alarm and budget deployed at `$$BudgetUsd"
        if (-not $bStatus) {
            Write-Warn2 "Confirm the SNS subscription: check $AlarmEmail for"
            Write-Warn2 '"AWS Notification - Subscription Confirmation" and click the link.'
            Write-Warn2 'Also enable Billing console -> Billing preferences ->'
            Write-Warn2 '"Receive CloudWatch billing alerts", which no template can set and'
            Write-Warn2 'without which EstimatedCharges is never published at all.'
            Write-Warn2 'The AWS Budgets alert needs neither and is already active.'
        }
    }
}

# --------------------------------------------------------------------------- #
# 2. Upload model artifacts
# --------------------------------------------------------------------------- #
if ($SkipUpload) {
    Write-Step 'Artifact upload skipped (-SkipUpload)'
} else {
    Write-Step "Uploading model artifacts to s3://$bucket/$S3Prefix/"
    Write-Host '    Re-runs skip objects already present with the same size.'
    # --include-checkpoints is not optional: DistilBERT's only weights file
    # lives in checkpoints/checkpoint-938, because final_model/ never
    # finished uploading. Without it the app pulls a config and a tokenizer
    # with no model.safetensors and reports the model as unavailable.
    $env:AWS_DEFAULT_REGION = $Region
    & $python $UploadPy --bucket $bucket --prefix $S3Prefix --include-checkpoints
    if ($LASTEXITCODE -ne 0) { throw 'upload_models_to_s3.py failed.' }
    Write-Ok 'artifacts in S3'
}

# --------------------------------------------------------------------------- #
# 3. Create the inference_log table on RDS
# --------------------------------------------------------------------------- #
Write-Step 'Creating the inference_log table on RDS (init_db.py, run on the instance)'

$ssmReady = $false
$bootDone = $false

if ($NoSsm) {
    Write-Warn2 'Skipped: -NoSsm means there is no way in from here. The instance'
    Write-Warn2 'bootstrap runs init_db.py --check itself; its result is in'
    Write-Warn2 '/var/log/news-intelligence-bootstrap.log on the instance.'
}

Write-Host '    Waiting for the instance to finish bootstrapping. This is the slow'
Write-Host '    part: apt, a CPU torch wheel and the app requirements on one vCPU.'

$bootDeadline = (Get-Date).AddMinutes($UrlTimeoutMinutes)
while (-not $NoSsm -and (Get-Date) -lt $bootDeadline) {
    $ping = Try-Aws ssm describe-instance-information --region $Region `
        --filters "Key=InstanceIds,Values=$instanceId" `
        --query 'InstanceInformationList[0].PingStatus' --output text
    if ($ping -and ($ping | Out-String).Trim() -eq 'Online') {
        $ssmReady = $true
        $probe = Invoke-OnInstance -InstanceId $instanceId -TimeoutSec 60 -AllowFailure `
            -ShellCommand 'if [ -f /var/lib/news-intelligence-bootstrap.done ]; then echo DONE; else echo PENDING; tail -n 3 /var/log/news-intelligence-bootstrap.log 2>/dev/null; fi'
        if ($probe.Output -match 'DONE') { $bootDone = $true; break }
        $tail = ($probe.Output -split "`n" | Where-Object { $_ -and $_ -notmatch '^PENDING' }) -join ' | '
        Write-Host ("    [{0:HH:mm:ss}] still bootstrapping: {1}" -f (Get-Date), $tail)
    } else {
        Write-Host ("    [{0:HH:mm:ss}] waiting for the SSM agent to come online ..." -f (Get-Date))
    }
    Start-Sleep -Seconds 45
}

if ($NoSsm) {
    # nothing to report; the bootstrap did it
} elseif (-not $ssmReady) {
    Write-Warn2 'The instance never registered with SSM, so init_db.py could not be run from here.'
    Write-Warn2 'The instance bootstrap runs it too, so the table is probably already there.'
} elseif (-not $bootDone) {
    Write-Warn2 "Bootstrap had not finished after $UrlTimeoutMinutes minutes. Continuing anyway."
} else {
    Write-Ok 'bootstrap finished'
    # init_db.py reads DB_URL from the environment and refuses to run if the
    # app's db.py resolved to SQLite instead, so a success here proves the
    # real DB_URL the app uses reaches the real RDS instance.
    $cmd = 'set -a; . /etc/news-intelligence.env; set +a; ' +
           'cd /home/ubuntu/news-intelligence && ' +
           '.venv/bin/python deployment/rds/init_db.py --check'
    $r = Invoke-OnInstance -InstanceId $instanceId -ShellCommand $cmd -TimeoutSec 300 -AllowFailure
    Write-Host ($r.Output -split "`n" | ForEach-Object { "      $_" }) -Separator "`n"
    if ($r.Status -eq 'Success') {
        Write-Ok 'inference_log exists and a test row was written and read back'
    } else {
        Write-Fail 'init_db.py failed. The app will fall back to local SQLite and log nothing to RDS.'
        Write-Fail 'Check DB_URL in /etc/news-intelligence.env and the RDS security group.'
    }
}

# --------------------------------------------------------------------------- #
# 4. Poll the public URL
# --------------------------------------------------------------------------- #
Write-Step "Polling $publicUrl"

$urlDeadline = (Get-Date).AddMinutes([Math]::Max(5, $UrlTimeoutMinutes))
$live = $false
$healthUrl = "$publicUrl/_stcore/health"
while ((Get-Date) -lt $urlDeadline) {
    try {
        $r = Invoke-WebRequest -Uri $healthUrl -UseBasicParsing -TimeoutSec 15
        if ($r.StatusCode -eq 200) { $live = $true; break }
    } catch { }
    Write-Host ("    [{0:HH:mm:ss}] not answering yet ..." -f (Get-Date))
    Start-Sleep -Seconds 20
}

if (-not $live) {
    Write-Fail "No answer from $healthUrl after $UrlTimeoutMinutes minutes."
    if ($ssmReady) {
        Write-Host '    Last 40 lines of the bootstrap log:'
        $d = Invoke-OnInstance -InstanceId $instanceId -AllowFailure -TimeoutSec 120 `
            -ShellCommand 'tail -n 40 /var/log/news-intelligence-bootstrap.log; echo "--- service ---"; systemctl --no-pager status news-intelligence 2>&1 | tail -n 20; echo "--- memory ---"; free -h'
        Write-Host ($d.Output -split "`n" | ForEach-Object { "      $_" }) -Separator "`n"
    }
    Write-Host ''
    Write-Host 'The stack exists and is billing. Run destroy.ps1 if you do not want it.' -ForegroundColor Yellow
    exit 1
}

# --------------------------------------------------------------------------- #
# Done
# --------------------------------------------------------------------------- #
Write-Host ''
Write-Host '====================================================================' -ForegroundColor Green
Write-Host ' Deployment complete' -ForegroundColor Green
Write-Host '====================================================================' -ForegroundColor Green
Write-Host "  URL            $publicUrl"
Write-Host "  Instance       $instanceId"
Write-Host "  RDS endpoint   $rdsEndpoint"
Write-Host "  S3 bucket      $bucket  (prefix $S3Prefix/)"
Write-Host ''
Write-Host '  Verify the inference log end to end:'
Write-Host "    1. open $publicUrl and run one classification"
Write-Host '    2. then, to read the row straight from RDS:'
Write-Host "       aws ssm start-session --target $instanceId --region $Region"
Write-Host '       (or re-run this script -- step 3 prints a read-back)'
Write-Host ''
Write-Host '  Tear everything down with:'
Write-Host "    .\destroy.ps1 -StackName $StackName -Region $Region"
Write-Host ''
if (-not $SkipBillingStack) {
Write-Host "  The `$$BudgetUsd alarm emails $AlarmEmail. Confirm the SNS subscription." -ForegroundColor Yellow
}
Write-Host ''
exit 0
