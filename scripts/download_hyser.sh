#!/usr/bin/env bash
set -euo pipefail

case "${1-}" in
    '')         cohort=subset;   manifest=SHA256SUMS.selected; expected=203 ;;
    --paper)    cohort=paper;    manifest=SHA256SUMS.paper;    expected=1603 ;;
    --wearable) cohort=wearable; manifest=SHA256SUMS.wearable; expected=1603 ;;
    --guided)   cohort=guided;   manifest=SHA256SUMS.guided;   expected=643 ;;
    --fingers)  cohort=fingers;  manifest=SHA256SUMS.fingers;  expected=1603 ;;
    --example)  cohort=example;  manifest=SHA256SUMS.example;  expected=33 ;;
    *) echo "Usage: bash scripts/download_hyser.sh [--paper|--wearable|--guided|--fingers|--example]" >&2; exit 2 ;;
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
awk -v cohort="$cohort" -v expected="$expected" '
    $2 ~ /^(LICENSE\.txt|readme\.txt|equipment_info\.pdf)$/ ||
    (cohort == "subset" && $2 ~ /^random_dataset\/subject(0[1-9]|10)_session1\/random_(preprocess|force)_sample[1-5]\.(dat|hea)$/) ||
    (cohort == "paper" && $2 ~ /^random_dataset\/subject(0[1-9]|1[0-9]|20)_session[12]\/random_(preprocess|force)_sample[1-5]\.(dat|hea)$/) ||
    (cohort == "wearable" && $2 ~ /^random_dataset\/subject(0[1-9]|1[0-9]|20)_session[12]\/random_(raw|force)_sample[1-5]\.(dat|hea)$/) ||
    (cohort == "guided" && $2 ~ /^ndof_dataset\/subject(0[1-9]|1[0-9]|20)_session[12]\/ndof_(raw|force)_combination1[015]_sample1\.(dat|hea)$/) ||
    (cohort == "guided" && $2 ~ /^1dof_dataset\/subject(0[1-9]|1[0-9]|20)_session[12]\/1dof_(raw|force)_finger1_sample1\.(dat|hea)$/) ||
    (cohort == "fingers" && $2 ~ /^1dof_dataset\/subject(0[1-9]|1[0-9]|20)_session[12]\/1dof_(raw|force)_finger[1-5]_sample[12]\.(dat|hea)$/) ||
    ((cohort == "paper" || cohort == "wearable") && $2 ~ /^mvc_dataset\/subject(0[1-9]|1[0-9]|20)_session[12]\/mvc_force_finger[1-5]_(flexion|extension)\.(dat|hea)$/) ||
    (cohort == "example" && $2 ~ /^random_dataset\/subject18_session1\/random_(raw|force)_sample[12]\.(dat|hea)$/) ||
    (cohort == "example" && $2 ~ /^random_dataset\/subject20_session1\/random_raw_sample5\.(dat|hea)$/) ||
    (cohort == "example" && $2 ~ /^mvc_dataset\/subject18_session1\/mvc_force_finger[1-5]_(flexion|extension)\.(dat|hea)$/) {
        print $1 "  " $2
        count++
    }
    END {
        if (count != expected) {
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
