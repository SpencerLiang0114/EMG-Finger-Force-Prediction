#!/usr/bin/env bash
set -euo pipefail

case "${1-}" in
    '')      cohort=subset; manifest=SHA256SUMS.selected ;;
    --paper) cohort=paper;  manifest=SHA256SUMS.paper ;;
    *) echo "Usage: bash scripts/download_hyser.sh [--paper]" >&2; exit 2 ;;
esac

cd "$(dirname "$0")/.."
mkdir -p data/hyser/2.0.0
cd data/hyser/2.0.0

base_url='https://physionet-open.s3.amazonaws.com/hd-semg/2.0.0'
scratch=$(mktemp -d .download.XXXXXX)
trap 'rm -rf "$scratch"' EXIT

fetch() {
    curl --fail --silent --show-error --location --retry 3 --connect-timeout 15 \
        --output "$2" "$base_url/$1"
}

matches_sha256() {
    printf '%s  %s\n' "$1" "$2" | shasum -a 256 --check --status
}

fetch SHA256SUMS.txt "$scratch/SHA256SUMS.txt"
awk -v cohort="$cohort" '
    $2 ~ /^(LICENSE\.txt|readme\.txt|equipment_info\.pdf)$/ ||
    (cohort == "subset" && $2 ~ /^random_dataset\/subject(0[1-9]|10)_session1\/random_(preprocess|force)_sample[1-5]\.(dat|hea)$/) ||
    (cohort == "paper" && $2 ~ /^random_dataset\/subject(0[1-9]|1[0-9]|20)_session[12]\/random_(preprocess|force)_sample[1-5]\.(dat|hea)$/) ||
    (cohort == "paper" && $2 ~ /^mvc_dataset\/subject(0[1-9]|1[0-9]|20)_session[12]\/mvc_force_finger[1-5]_(flexion|extension)\.(dat|hea)$/) {
        print $1 "  " $2
        count++
    }
    END {
        if (count != (cohort == "paper" ? 1603 : 203)) {
            print "Unexpected number of files in release manifest: " count > "/dev/stderr"
            exit 1
        }
    }
' "$scratch/SHA256SUMS.txt" > "$scratch/$manifest"

download_one() {
    local digest=$1 path=$2 payload="$scratch/$2"
    if [[ -f "$path" ]] && matches_sha256 "$digest" "$path"; then
        return 0
    fi
    mkdir -p "$(dirname "$path")" "$(dirname "$payload")"
    fetch "$path" "$payload"
    if ! matches_sha256 "$digest" "$payload"; then
        echo "Checksum mismatch for $path" >&2
        exit 1
    fi
    mv "$payload" "$path"
}

export base_url scratch
export -f fetch matches_sha256 download_one
xargs -n 2 -P 8 bash -eu -o pipefail -c 'download_one "$1" "$2"' _ < "$scratch/$manifest"

mv "$scratch/SHA256SUMS.txt" SHA256SUMS.txt
mv "$scratch/$manifest" "$manifest"
echo "Verified files listed in $(pwd)/$manifest"
