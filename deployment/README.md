# Deployment (spec section 7)

Everything needed to put the Streamlit app on AWS: EC2 for hosting
(mandatory per §7.3), S3 for model artifacts (§7.2), RDS for inference
logging (§7.1).

```
deployment/
├── aws/
│   ├── setup_ec2.sh              provisions a fresh Ubuntu instance
│   ├── news-intelligence.service systemd unit (survives reboot/crash)
│   ├── nginx.conf                reverse proxy, WebSocket-aware
│   ├── upload_models_to_s3.py    mirrors artifacts/ into S3
│   ├── iam_policy.json           least-privilege instance role
│   ├── iam_policy.md             why that policy is shaped that way
│   └── trust_policy.json         lets EC2 assume the role
└── rds/
    ├── schema.sql                inference_log table + indexes + queries
    └── init_db.py                creates and verifies the table
```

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

**3. Provision EC2** — Ubuntu 22.04, t3.medium or larger.

```bash
git clone <repo> ~/news-intelligence && cd ~/news-intelligence
sudo bash deployment/aws/setup_ec2.sh
sudo nano /etc/news-intelligence.env     # real endpoint, user, password, bucket
sudo -u ubuntu .venv/bin/python deployment/rds/init_db.py --check
sudo systemctl start news-intelligence
```

**4. Security groups** — console only, and the part most often got wrong:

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
| `DATABASE_URL` | `src/db.py` | RDS connection; falls back to local SQLite when unset |
| `S3_BUCKET` | `src/paths.py` | enables S3 artifact loading |
| `S3_PREFIX` | `src/paths.py` | key prefix, default `nlp-multitask/models` |
| `AWS_DEFAULT_REGION` | boto3 | bucket region |

These exact names matter — `paths.py` and `db.py` read them directly.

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

A t3.medium plus a db.t3.micro runs roughly \$40–50/month on-demand. Stop
the instance when it is not being demonstrated; the EBS volume and the RDS
snapshot persist, so a restart takes about a minute.
