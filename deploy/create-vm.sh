#!/usr/bin/env bash
# Create the NeuroRoute VM on Azure. Run it in Azure Cloud Shell (Bash), or anywhere the Azure
# CLI is signed in (`az login`):
#
#   bash create-vm.sh "<the one line in your ~/.ssh/id_ed25519.pub>"
#
# Optional settings, for example when a region or size is not allowed on your subscription:
#   LOCATION=southindia SIZE=Standard_B2als_v2 bash create-vm.sh "<key>"
set -euo pipefail

PUBKEY="${1:?pass your SSH public key (the one line in ~/.ssh/id_ed25519.pub) in quotes}"
case "$PUBKEY" in
  ssh-*) ;;
  *) echo "That does not look like a public key: it should start with ssh-ed25519 or ssh-rsa."
     echo "Never paste the private key (the file without .pub)."; exit 1 ;;
esac

RG="${RG:-neuroroute-rg}"
LOCATION="${LOCATION:-centralindia}"
SIZE="${SIZE:-Standard_B2s}"   # 2 vCPUs, 4 GiB
VM="${VM:-neuroroute}"
LABEL="${LABEL:-neuroroute-$(head -c3 /dev/urandom | od -An -tx1 | tr -d ' \n')}"

echo "Creating $SIZE in $LOCATION (resource group $RG)..."
az group create --name "$RG" --location "$LOCATION" --output none

# A static public IP with a DNS name: Caddy needs the name for its HTTPS certificate.
az network public-ip create --resource-group "$RG" --name "$VM-ip" --sku Standard \
  --allocation-method Static --dns-name "$LABEL" --output none

az vm create --resource-group "$RG" --name "$VM" --image Ubuntu2404 --size "$SIZE" \
  --admin-username azureuser --ssh-key-values "$PUBKEY" --public-ip-address "$VM-ip" \
  --os-disk-size-gb 30 --nsg-rule SSH --output none

# Only SSH, HTTP and HTTPS are open; the API, Redis, Postgres and Qdrant stay private.
az vm open-port --resource-group "$RG" --name "$VM" --port 80 --priority 1010 --output none
az vm open-port --resource-group "$RG" --name "$VM" --port 443 --priority 1020 --output none

FQDN=$(az network public-ip show --resource-group "$RG" --name "$VM-ip" \
  --query dnsSettings.fqdn --output tsv)
echo
echo "VM ready."
echo "  Connect:     ssh azureuser@$FQDN"
echo "  DNS name:    $FQDN   (put this in DOMAIN= on the server)"
echo "  Public URL:  https://$FQDN   (after deploy/up.sh)"
