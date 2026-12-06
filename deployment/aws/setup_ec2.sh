#!/usr/bin/env bash
#
# Provision an Ubuntu EC2 instance to serve the Streamlit app (spec 7.3).
#
# Usage, as ubuntu on a fresh 22.04 instance:
#   git clone <repo> ~/news-intelligence && cd ~/news-intelligence
#   sudo bash deployment/aws/setup_ec2.sh
#
# Idempotent: safe to re-run after a failure or a code update.
#
# Instance sizing. t3.medium (2 vCPU / 4 GB) is the comfortable size. On a
# free-tier t2.micro (1 vCPU / 1 GB) this script still completes, but only
# with a swapfile already in place -- deployment/aws/infra.yaml creates a
# 4 GB one as the first thing its UserData does, before this script runs.
# Without it pip is OOM-killed while resolving the torch wheel, long before
# any model is loaded. The BiLSTM classifier holds a 223,470 x 128 embedding
# table and DistilBERT adds roughly 250 MB resident, so on 1 GB expect the
# large models to run out of swap and be slow -- or refuse to load, which
# registry.availability() reports to the UI rather than crashing on.

set -euo pipefail

APP_USER="${APP_USER:-ubuntu}"
APP_HOME="/home/${APP_USER}/news-intelligence"
VENV="${APP_HOME}/.venv"
# Deliberately empty: the interpreter is chosen below by testing the
# candidates in order, newest first, because a version number alone says
# nothing about whether the build is usable. Set this to force one,
# e.g. PYTHON_VERSION=python3.12, and it is tried before the rest.
PYTHON_VERSION="${PYTHON_VERSION:-}"

log() { printf '\n==> %s\n' "$1"; }

if [[ $EUID -ne 0 ]]; then
  echo "Run with sudo." >&2
  exit 1
fi

log "System packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update -y

apt-get install -y --no-install-recommends \
  build-essential git curl nginx \
  libpq-dev          # psycopg2 needs the PostgreSQL client headers

# Pick the interpreter by testing it, not by trusting its name.
#
# Ubuntu 22.04 carries python3.11 as 3.11.0~rc1 -- an actual release
# candidate from 2022, releaselevel="candidate". It lacks
# sys.get_int_max_str_digits, which arrived in the 3.11.0 security release,
# and torch._dynamo imports that unconditionally.
#
# The failure surfaces a long way from its cause: torch itself imports
# fine and both BiLSTM models work, but transformers.masking_utils pulls
# in _dynamo, so every Hugging Face model dies with "Could not import
# module 'DistilBertForSequenceClassification'" and nothing in the message
# mentions Python at all.
#
# Checking that the package exists is not enough, because it does exist.
py_usable() {
  command -v "$1" >/dev/null 2>&1 || return 1
  "$1" -c 'import sys; sys.exit(0 if (sys.version_info >= (3, 10) and sys.version_info.releaselevel == "final" and hasattr(sys, "get_int_max_str_digits")) else 1)' >/dev/null 2>&1
}

PY_BIN=""
for candidate in "${PYTHON_VERSION}" python3.12 python3.11 python3; do
  [[ -n "${candidate}" ]] || continue
  if command -v "${candidate}" >/dev/null 2>&1; then
    apt-get install -y --no-install-recommends \
      "${candidate}-venv" "${candidate}-dev" >/dev/null 2>&1 || true
  else
    apt-cache show "${candidate}" >/dev/null 2>&1 || continue
    apt-get install -y --no-install-recommends \
      "${candidate}" "${candidate}-venv" "${candidate}-dev" || continue
  fi
  if py_usable "${candidate}"; then
    PY_BIN="${candidate}"
    break
  fi
  echo "Skipping ${candidate}: not a usable final release"
done

if [[ -z "${PY_BIN}" ]]; then
  echo "No usable Python found. Need a final release of 3.10 or newer." >&2
  exit 1
fi
PYTHON_VERSION="${PY_BIN}"
echo "Using ${PYTHON_VERSION}"
"${PYTHON_VERSION}" -c 'import sys; print("  ->", sys.version.split()[0], sys.version_info.releaselevel)'

log "Virtual environment at ${VENV}"
# Rebuild rather than reuse when the existing venv was built on an
# interpreter that does not pass py_usable. Without this, re-running the
# script after fixing the interpreter choice changes nothing and the
# broken venv survives.
if [[ -d "${VENV}" ]] && ! py_usable "${VENV}/bin/python"; then
  echo "Existing venv uses an unusable interpreter; rebuilding it."
  rm -rf "${VENV}"
fi
if [[ ! -d "${VENV}" ]]; then
  sudo -u "${APP_USER}" "${PYTHON_VERSION}" -m venv "${VENV}"
fi
sudo -u "${APP_USER}" "${VENV}/bin/pip" install --upgrade pip wheel

log "PyTorch (CPU build)"
# The default torch wheel pulls roughly 2 GB of CUDA libraries that are
# useless without a GPU and will fill an 8 GB root volume. Install the CPU
# wheel first so the requirements file resolves against it.
sudo -u "${APP_USER}" "${VENV}/bin/pip" install --no-cache-dir \
  torch --index-url https://download.pytorch.org/whl/cpu

log "Application dependencies"
sudo -u "${APP_USER}" "${VENV}/bin/pip" install --no-cache-dir \
  -r "${APP_HOME}/news-intelligence-app/requirements.txt"

log "Environment file"
ENV_FILE="/etc/news-intelligence.env"
if [[ ! -f "${ENV_FILE}" ]]; then
  cat > "${ENV_FILE}" <<'ENVEOF'
# Filled in by the operator. Never commit this file.
#
# RDS. The password lives here, not in the repository and not in the
# systemd unit, because this file is chmod 600 and the unit is world
# readable.
#
# The name must be DB_URL: that is what news-intelligence-app/src/db.py
# reads. Anything else and the app silently falls back to its local
# SQLite file and logs nothing to RDS.
DB_URL=postgresql+psycopg2://USER:PASSWORD@RDS-ENDPOINT:5432/newsintel

# S3 model artifacts. These names are read by
# news-intelligence-app/src/paths.py -- do not rename them.
# No access keys: the instance role supplies credentials, so there is
# nothing here to leak or rotate.
S3_BUCKET=nlp-multitask
S3_PREFIX=nlp-multitask/models

# Both names, deliberately. paths.py reads AWS_REGION; the AWS CLI and
# any bare boto3 client read AWS_DEFAULT_REGION. Keep them in step.
AWS_REGION=ap-south-1
AWS_DEFAULT_REGION=ap-south-1
ENVEOF
  chmod 600 "${ENV_FILE}"
  chown root:root "${ENV_FILE}"
  echo "Created ${ENV_FILE} -- edit it before starting the service."
else
  echo "${ENV_FILE} already exists, left untouched."
fi

log "systemd service"
install -m 644 "${APP_HOME}/deployment/aws/news-intelligence.service" \
  /etc/systemd/system/news-intelligence.service
systemctl daemon-reload
systemctl enable news-intelligence

log "nginx reverse proxy"
install -m 644 "${APP_HOME}/deployment/aws/nginx.conf" \
  /etc/nginx/sites-available/news-intelligence
ln -sf /etc/nginx/sites-available/news-intelligence \
  /etc/nginx/sites-enabled/news-intelligence
# The default site also binds :80 and would win on a plain server_name.
rm -f /etc/nginx/sites-enabled/default
nginx -t
systemctl reload nginx

cat <<'DONE'

==> Provisioning finished.

Remaining manual steps:

  1. Edit /etc/news-intelligence.env with the real RDS endpoint, database
     user and password, and the S3 bucket name.

  2. Create the logging table:
       cd ~/news-intelligence
       sudo -u ubuntu .venv/bin/python deployment/rds/init_db.py --check

  3. Start the app:
       sudo systemctl start news-intelligence
       sudo systemctl status news-intelligence
       journalctl -u news-intelligence -f

  4. Security groups -- these are set in the console, not here:
       - EC2 SG: inbound 80 (and 443 with TLS) from 0.0.0.0/0, 22 from
         your own IP only. Port 8501 must NOT be open; nginx reaches
         Streamlit over localhost.
       - RDS SG: inbound 5432 from the EC2 security group ID only, never
         from 0.0.0.0/0. The spec requires this explicitly.

  5. HTTPS, once a DNS name points at the instance:
       sudo apt-get install -y certbot python3-certbot-nginx
       sudo certbot --nginx -d your.domain

DONE
