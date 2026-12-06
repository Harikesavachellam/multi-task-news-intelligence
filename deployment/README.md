# Deployment (spec section 7)

Everything needed to put the Streamlit app on AWS: EC2 for hosting
(mandatory per §7.3), S3 for model artifacts (§7.2), RDS for inference
logging (§7.1).

```
deployment/
├── aws/
│   ├── infra.yaml                CloudFormation: S3 + IAM + SGs + RDS + EC2
│   ├── billing-alarm.yaml        CloudFormation: SNS + $5 alarm (us-east-1 only)
│   ├── deploy.ps1                one command: stack, upload, init DB, poll URL
│   ├── destroy.ps1               empty bucket, delete stack, verify nothing left
│   ├── setup_ec2.sh              provisions a fresh Ubuntu instance
│   ├── news-intelligence.service systemd unit (survives reboot/crash)
│   ├── nginx.conf                reverse proxy, WebSocket-aware
│   ├── upload_models_to_s3.py    mirrors artifacts/ into S3
│   ├── iam_policy.json           least-privilege instance role (reference)
│   ├── iam_policy.md             why that policy is shaped that way
│   └── trust_policy.json         lets EC2 assume the role
└── rds/
    ├── schema.sql                inference_log table + indexes + queries
    └── init_db.py                creates and verifies the table
```

## The short way

From Windows, with the AWS CLI logged in and the model artifacts present
under `news-intelligence-app/artifacts/`:

```powershell
.\deployment\aws\deploy.ps1 -AlarmEmail you@example.com
.\deployment\aws\destroy.ps1
```

`deploy.ps1` creates the stack, uploads the artifacts, creates the
`inference_log` table and waits for the URL to answer. `destroy.ps1` empties
the bucket first — CloudFormation cannot delete a bucket with objects in it,
and a stack that fails there has already removed the instance and the
database, which is the worst of both outcomes — then deletes the stack and
checks that no instance, database, bucket, volume or snapshot survived.

Both ask before they act and print what they are about to do. Pass `-Yes` to
skip the prompt.

Everything below is the same work done by hand, and what each file is for.

## Order of operations

**1. Upload the models** — from the training machine, not the instance.

```bash
python deployment/aws/upload_models_to_s3.py --bucket nlp-multitask --dry-run
python deployment/aws/upload_models_to_s3.py --bucket nlp-multitask --include-checkpoints
```

Check the dry run first. It warns when a model's only weight file sits in
`checkpoints/` and would be skipped — which is the case for DistilBERT,
whose `final_model/` has a config and tokenizer but no weights.

**2. Create the RDS instance** — PostgreSQL, smallest class is fine. Put it
in the same VPC as the instance and **not** publicly accessible.

**3. Provision EC2** — Ubuntu 22.04. `infra.yaml` uses a free-tier t2.micro
and creates a 4 GB swapfile before anything else runs; without the swap, pip
is killed by the OOM reaper while it resolves the torch wheel, never mind
loading a model. On a machine with real memory, t3.medium or larger needs no
swap.

```bash
git clone <repo> ~/news-intelligence && cd ~/news-intelligence
sudo bash deployment/aws/setup_ec2.sh
sudo nano /etc/news-intelligence.env     # real endpoint, user, password, bucket
set -a; . /etc/news-intelligence.env; set +a
sudo -u ubuntu .venv/bin/python deployment/rds/init_db.py --check
sudo systemctl start news-intelligence
```

**4. Security groups** — created by `infra.yaml`; by hand, the part most
often got wrong:

| Group | Inbound | From |
|---|---|---|
| EC2 | 80, 443 | `0.0.0.0/0` |
| EC2 | 22 | your IP only |
| RDS | 5432 | the EC2 **security group ID**, never `0.0.0.0/0` |

Port 8501 is never opened. Streamlit binds to `127.0.0.1` and nginx is the
only thing that reaches it.

## Configuration

| Variable | Read by | Purpose |
|---|---|---|
| `DB_URL` | `src/db.py` | RDS connection; falls back to local SQLite when unset |
| `S3_BUCKET` | `src/paths.py` | enables S3 artifact loading |
| `S3_PREFIX` | `src/paths.py` | key prefix; `infra.yaml` sets `models` |
| `AWS_REGION` | `src/paths.py` | region for the boto3 S3 client |
| `AWS_DEFAULT_REGION` | boto3, AWS CLI | same value, for anything that does not read `AWS_REGION` |

These exact names matter — `paths.py` and `db.py` read them directly, at
import time.

**`DB_URL`, not `DATABASE_URL`.** This is the one that bites. `src/db.py`
reads `DB_URL`; with `DATABASE_URL` set instead, the app starts cleanly,
serves every prediction correctly, shows a green tick next to its inference
log, and writes every row to a local SQLite file that disappears with the
instance. Nothing logs an error, because falling back to SQLite is the
intended behaviour when no database is configured — it just cannot tell the
difference between "no database" and "database under a name I do not read".
`init_db.py` refuses to report success unless `db.is_remote()` is true, which
is the cheapest available guard against exactly that.

No AWS access keys anywhere. The instance role supplies credentials through
instance metadata, so they rotate on their own and there is nothing in the
repository or the environment file to leak.

## Why these pieces

**systemd, not `streamlit run` in tmux.** The app has to come back after a
reboot and after a crash, and its logs have to land somewhere findable
(`journalctl -u news-intelligence`).

**nginx in front.** It keeps the Streamlit port off the internet, gives one
place to terminate TLS, and sets the 300-second proxy timeout a cold CPU
transformer inference needs. The `Upgrade`/`Connection` headers are not
optional — Streamlit is a WebSocket app, and without them the page loads
and then hangs on "Connecting" forever.

**Lazy S3 loading.** `paths.py` downloads an artifact the first time it is
needed, not at startup. Pulling 660 MB before serving the first page would
make every deploy slow and most of it wasted, since a given session
typically touches two or three models.

**Logging that cannot break a prediction.** `log_inference` swallows its own
exceptions on purpose: an RDS outage degrades observability, never the
product. That is also why `init_db.py --check` reads a test row back rather
than trusting the insert to have raised.

## Cost note

What `infra.yaml` builds sits inside the 12-month free tier apart from a
few cents of S3: 750 h/month of t2.micro, 750 h/month of a single-AZ
db.t3.micro with 20 GB gp2, 30 GB of EBS, and 100 GB/month of egress. The
0.4 GB of model artifacts in S3 is about \$0.01/month, and the free tier's
5 GB of S3 covers it for the first year anyway.

Once the free tier expires the same stack is roughly \$25–30/month in
ap-south-1, most of it the RDS instance. `destroy.ps1` is the answer to
that; stopping the EC2 instance alone still leaves RDS and the EBS volume
billing.

A t3.medium instead of the t2.micro, which is what the larger models really
want, is about \$30/month on its own.
