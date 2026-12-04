# Deploying NeuroRoute on Azure

One Ubuntu virtual machine runs the whole stack with Docker Compose. Caddy serves the dashboard
and the API on ports 80 and 443 with a free, automatic HTTPS certificate; the API, Redis,
Postgres and Qdrant are not reachable from the internet. A daily spending cap protects your
model credit.

**Cost:** a Standard_B2s VM is about $0.045 an hour in Central India (about $1.10 a day), plus
about $0.20 a day for the static IP and disk: roughly **$1.30 a day, $40 a month**. Running it
from now until results are announced on 14 December costs about $15 of credit.

Steps 0 to 2 happen in your browser; steps 3 to 6 on the VM over SSH. Commands for Windows are
for PowerShell.

## 0. Get an Azure subscription

Pick one:

| Offer | You get | You need |
| --- | --- | --- |
| **Azure for Students** (best if you are a university student) | $100 credit for 12 months | A Microsoft account and your college email or student ID; no card |
| **Azure free account** | $200 credit for 30 days | A Microsoft or GitHub account, a phone number and a credit or debit card (not prepaid), used only to verify you; a small hold may appear and is released |

1. Open <https://azure.microsoft.com/free/students> (students) or
   <https://azure.microsoft.com/free> (free account) and choose **Start free**.
2. Sign in with your Microsoft account and complete the verification the page asks for.
3. When it finishes, open <https://portal.azure.com>. Under **Subscriptions** you should see
   *Azure for Students* or *Azure subscription 1*.

Both offers have a spending limit: when the credit runs out, resources stop instead of charging
your card, unless you upgrade to pay-as-you-go yourself. Microsoft sponsors SNH'26, so also
ask the organisers whether participants get Azure credit.

**Set a budget alert (2 minutes, recommended):** portal search bar → **Cost Management** →
**Budgets** → **Add** → amount `20` (USD) → alert at 50% and 100% → your email → **Create**.

## 1. Copy your SSH public key

The VM accepts only your SSH key, no password. On your PC:

```powershell
Get-Content $HOME\.ssh\id_ed25519.pub
```

Copy the single line it prints (it starts with `ssh-ed25519`). That is the **public** key and is
safe to paste. Never share `id_ed25519` itself (the file without `.pub`).

## 2. Create the VM

### Option A: Cloud Shell (recommended, about 5 minutes, nothing to install)

1. In <https://portal.azure.com>, click the **Cloud Shell** icon (`>_`) in the top bar and
   choose **Bash**. The first time, accept the defaults ("No storage account required" is fine).
2. Paste these two commands, putting your key from step 1 inside the quotes:

   ```bash
   curl -fsSL https://raw.githubusercontent.com/VedMungra/Neuroroute/main/deploy/create-vm.sh -o create-vm.sh
   bash create-vm.sh "ssh-ed25519 AAAA...your key... ved@forge"
   ```

3. After 2 to 3 minutes it prints your **DNS name**, for example
   `neuroroute-a1b2c3.centralindia.cloudapp.azure.com`. Keep it: the next steps call it
   `<dns-name>`.

If it fails:

| Error | Meaning | Fix |
| --- | --- | --- |
| `RequestDisallowedByAzure` | Your subscription only allows some regions (common on student subscriptions) | Delete the half-made group (`az group delete -n neuroroute-rg --yes`) and rerun with another region: `LOCATION=southindia bash create-vm.sh "<key>"` (also try `westindia`, `eastasia`, `eastus`) |
| `SkuNotAvailable` or a quota error | That VM size is not available in that region for you | Rerun with `SIZE=Standard_B2als_v2` (also 2 vCPUs, 4 GiB) |
| `DnsRecordInUse` | Someone else has that DNS label | Rerun; a new random label is picked |

### Option B: portal clicks

**Virtual machines** → **Create** → **Azure virtual machine**:

| Setting | Value |
| --- | --- |
| Resource group | Create new: `neuroroute-rg` |
| Region | (Asia Pacific) Central India, or any region your subscription allows |
| Image | Ubuntu Server 24.04 LTS, x64 Gen2 |
| Size | Standard_B2s (2 vCPUs, 4 GiB) |
| Authentication | SSH public key; username `azureuser`; key source "Use existing public key"; paste the line from step 1 |
| Inbound ports | SSH (22), HTTP (80), HTTPS (443) |
| Disks | 30 GiB Standard SSD |

**Review + create** → **Create**. When it is done: **Go to resource** → **Overview** → next to
**DNS name**, click **Not configured** → set a DNS name label such as `neuroroute-ved` and
change the IP assignment to **Static** → **Save**. The full name shown there is `<dns-name>`.

## 3. Install Docker and get the code

```powershell
ssh azureuser@<dns-name>
```

Answer `yes` to the fingerprint question the first time. Then, on the VM:

```bash
git clone https://github.com/VedMungra/Neuroroute.git neuroroute
cd neuroroute && bash deploy/setup.sh
exit
```

`setup.sh` installs Docker from Docker's own repository and adds 2 GB of swap. Logging out and
back in lets your user run Docker.

## 4. Copy your keys and set the public name

From your PC, in the repository folder. This sends `.env` over SSH only:

```powershell
cd D:\neuroroute
scp .env azureuser@<dns-name>:neuroroute/.env
```

Then on the VM, point the site at its DNS name and set the daily cap:

```bash
ssh azureuser@<dns-name>
cd neuroroute
sed -i '/^DOMAIN=/d; /^DAILY_BUDGET_USD=/d' .env
echo "DOMAIN=<dns-name>" >> .env
echo "DAILY_BUDGET_USD=0.50" >> .env
```

Each visitor also gets their own share of that, $0.05 a day by default
(`DAILY_BUDGET_PER_CLIENT_USD`). Visitors see only their own questions on the Traces page. To
see everyone's, set an admin token and send it as an `X-Admin-Token` header:

```bash
echo "ADMIN_TOKEN=$(openssl rand -hex 24)" >> .env
```

## 5. Start it

```bash
bash deploy/up.sh
```

The first run builds the images, which takes about 10 minutes on a B2s. `up.sh` checks the
frozen model hashes, starts the stack and loads the 550 passages into Qdrant. When it prints
`open https://<dns-name>`, open that address on your laptop and phone. Caddy fetches the HTTPS
certificate on the first visit, which can take up to a minute.

## 6. Check it

From your PC, the smoke tests check health, the frozen router, the security headers, the upload
limit, and that the internal ports are closed. They make no model calls:

```powershell
$env:SMOKE_URL = "https://<dns-name>"
uv run pytest -m smoke tests/smoke -q
```

To update the server after a push, run `bash deploy/up.sh` on the VM again; it pulls first.

**Get told when it goes down (5 minutes, free):** add an HTTP monitor for
`https://<dns-name>/health` in an uptime service such as UptimeRobot or Better Stack, with
email alerts. `/health` answers 200 when the database is up (`"status": "degraded"` if Redis
is out) and 503 when it is not.

## After judging

- **Pause:** portal → your VM → **Stop**. Compute charges stop; the IP and disk cost about
  $0.20 a day. **Start** brings it back with the same address.
- **Remove everything:** `az group delete --name neuroroute-rg` in Cloud Shell, or delete the
  resource group in the portal. This cannot be undone.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| The browser shows a certificate error | `docker compose logs web` on the VM. Ports 80 and 443 must be open, and `DOMAIN` must be the exact DNS name |
| `502` on `/v1/...` | `docker compose ps` and `docker compose logs api`; the API waits for Postgres on start-up |
| Answers stop with "daily budget ... is used up" | The cap worked. It resets at 00:00 UTC, or raise `DAILY_BUDGET_USD` in `.env` and rerun `up.sh` |
| `ssh: connection timed out` | The VM is stopped, or port 22 is closed in **Networking** |
