# Deploying NeuroRoute on an Azure VM

One Ubuntu VM runs the whole stack with Docker Compose. Caddy serves the dashboard and proxies
the API on ports 80 and 443 with an automatic HTTPS certificate; nothing else is reachable from
outside.

## 1. Create the VM (Azure Portal)

Virtual machines → Create → Azure virtual machine:

| Setting | Value |
| --- | --- |
| Image | Ubuntu Server 24.04 LTS, x64 |
| Size | Standard_B2s (2 vCPUs, 4 GiB) or larger |
| Authentication | SSH public key, username `azureuser`, "Use existing public key": paste your `~/.ssh/id_ed25519.pub` |
| Inbound ports | SSH (22), HTTP (80), HTTPS (443) |
| Disk | 30 GiB Standard SSD (default) |

After it is created: VM → Overview → DNS name → Configure → set a DNS name label, for example
`neuroroute-demo`. The VM is then reachable as
`neuroroute-demo.<region>.cloudapp.azure.com`. Caddy needs this name for its certificate.

Optional: in Networking, limit SSH (22) to your own IP address.

## 2. Install Docker and get the code

```bash
ssh azureuser@<dns-name>
git clone https://github.com/VedMungra/Neuroroute.git neuroroute && cd neuroroute
bash deploy/setup.sh
exit    # log in again so the docker group applies
```

## 3. Copy the keys

From your own machine, in the repository folder (this sends `.env` over SSH only):

```bash
scp .env azureuser@<dns-name>:neuroroute/.env
```

On the VM, set the public name and the daily spending cap in `~/neuroroute/.env`:

```
DOMAIN=<dns-name>
DAILY_BUDGET_USD=0.50
```

## 4. Start it

```bash
ssh azureuser@<dns-name>
cd neuroroute && bash deploy/up.sh
```

`up.sh` checks the frozen model hashes, builds and starts the stack, and loads the 550 passages
into Qdrant on the first run. Open `https://<dns-name>`; `https://<dns-name>/health` should
report `"status": "ok"` with the kNN router and the calibrator loaded.

To update after a push: `bash deploy/up.sh` again (it pulls first).

## Cost and safety

- A Standard_B2s VM costs about $30 a month while running. Stop (deallocate) it from the
  portal after judging to stop compute charges; the disk costs a little while stopped.
- Every paid request counts towards `DAILY_BUDGET_USD`. Once it is reached, new questions get
  HTTP 429 until 00:00 UTC; cached answers still work. The OpenRouter key's own credit limit
  is the last line of defence.
- `.env` never leaves the VM and your machine; it is listed in `.gitignore` and
  `.dockerignore`.
