# EC2 instance role policy

`iam_policy.json` is kept free of comments because an IAM policy document
accepts only `Version`, `Id` and `Statement` — AWS rejects any other
top-level key, so the explanation lives here instead.

## What it grants

| Statement | Grants | Scope |
|---|---|---|
| `ListOnlyTheModelPrefix` | `s3:ListBucket` | only keys under `models/` |
| `ReadModelArtifacts` | `s3:GetObject` | `nlp-multitask/models/*` |

## Why it is shaped this way

**An instance role, not access keys.** Attach the role to the EC2 instance
and boto3 picks credentials up from instance metadata. Nothing is written
into the repository or `/etc/news-intelligence.env`, the credentials rotate
automatically, and there is no key to leak or revoke if the box is
compromised. The specification allows either; this is the option worth
defending.

**Read-only.** The serving instance downloads artifacts and never writes
them. Uploads happen from the training machine under a separate, wider
policy, so a bug — or an attacker — on the web-facing box cannot overwrite
a model that every user is being served.

**`ListBucket` is scoped by prefix.** Without the condition, the role could
enumerate the whole bucket. With it, the instance can see only what it is
allowed to read.

## Applying it

```bash
aws iam create-policy \
  --policy-name NewsIntelligenceModelRead \
  --policy-document file://deployment/aws/iam_policy.json

aws iam create-role \
  --role-name NewsIntelligenceEC2 \
  --assume-role-policy-document file://deployment/aws/trust_policy.json

aws iam attach-role-policy \
  --role-name NewsIntelligenceEC2 \
  --policy-arn arn:aws:iam::<ACCOUNT_ID>:policy/NewsIntelligenceModelRead
```

Then attach the role to the instance (console: *Actions → Security → Modify
IAM role*). Replace `nlp-multitask` with the real bucket name in both the
policy and `/etc/news-intelligence.env`.
