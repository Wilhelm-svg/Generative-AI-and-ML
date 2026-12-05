# Security policy

## Reporting a vulnerability

Please report vulnerabilities privately. Do not open a public issue or pull
request for a security problem.

Use GitHub's private vulnerability reporting:
<https://github.com/Wilhelm-svg/Generative-AI-and-ML/security/advisories/new>
(repository **Security** tab, then **Report a vulnerability**).

Include the affected service and file, the steps to reproduce, the impact you
expect, and the commit you tested. Do not include real credentials or personal
data.

You can expect an acknowledgement within 7 days and a status update within 30
days. This is a personal portfolio project maintained on a best-effort basis, so
those are targets and not guarantees. Accepted reports are fixed on `main` and
published as a GitHub Security Advisory with credit to the reporter, unless you
ask to stay anonymous.

## Supported versions

The project has no tagged releases. Only the latest commit on `main` is
supported. Container images published to `ghcr.io` are tagged with the commit
SHA they were built from; run the image for the most recent `main` commit.

| Version                  | Supported |
| ------------------------ | --------- |
| `main` (latest commit)   | Yes       |
| Any older commit or tag  | No        |

## Scope

In scope:

- The five services: `enterprise-ai-copilot`, `ai-planning-agent`,
  `ai-automation-system`, `ai-decision-system` and `multimodal-intelligence-app`.
- The shared library (`pythonProject/shared`): authentication, authorization,
  prompt-injection and content-moderation controls, and rate limiting.
- The database schema and `docker-compose.yml`, the Dockerfiles, and the GitHub
  Actions workflows (for example, a way to publish an untested image or leak a
  secret).

Out of scope:

- The demo stack's deliberate conveniences when run as documented: the
  `/token` endpoint that issues tokens for any identity
  (`ENABLE_DEMO_TOKEN_ENDPOINT=true`), and the default database password. The
  compose file binds its ports to `127.0.0.1` for this reason. Exposing that
  stack to a network is a deployment mistake, not a vulnerability.
- Vulnerabilities in third-party dependencies or base images with no
  demonstrated impact on this project. Dependabot and the CI image scan cover
  these.
- Output quality of the language model, including hallucinations that do not
  cross a security boundary.
- Denial of service through volume alone, and findings that need physical access
  or a compromised host.
