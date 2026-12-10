#!/usr/bin/env bash
# Copyright 2026 The ODML Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Checks the Coffee Lake INT2 and INT4 kernel patches against the XNNPACK pin
# in WORKSPACE.
#
# 1. Downloads the pinned XNNPACK archive and verifies its SHA-256.
# 2. Applies the XNNPACK patches that WORKSPACE lists, in order.
# 3. Regenerates every kernel built from the patched template and requires
#    the checked-in generated files to match it.
# 4. Builds tools/benchmark_cpu_qc2w.cc and tools/benchmark_cpu_qc4w.cc for the
#    four patched kernels and requires bitwise-identical output to the
#    original kernels.
#
# Usage: tools/check_qc2w_kernels.sh [--bench] [WORK_DIR]
#   --bench  also print the timing table after the correctness check.
#
# Needs bash, curl, unzip, patch, python3 and clang/clang++ (or CC/CXX) with
# AVX2 support on the host CPU.

set -euo pipefail

bench=0
if [[ "${1:-}" == "--bench" ]]; then
  bench=1
  shift
fi
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
work="${1:-$(mktemp -d)}"
mkdir -p -- "${work}"
work="$(cd -- "${work}" && pwd -P)"
cc="${CC:-clang}"
cxx="${CXX:-clang++}"

if ! grep -qw avx2 /proc/cpuinfo 2>/dev/null; then
  echo "This host does not report AVX2; the probe cannot run here." >&2
  exit 1
fi

# Read the XNNPACK http_archive block from WORKSPACE.
eval "$(python3 -I - "${repo}/WORKSPACE" <<'EOF'
import re, shlex, sys
text = open(sys.argv[1], encoding="utf-8").read()
block = re.search(r'http_archive\(\s*name = "XNNPACK",(.*?)\n\)', text, re.S)
if not block:
  sys.exit("No XNNPACK http_archive in WORKSPACE")
body = block.group(1)
sha = re.search(r'sha256 = "([0-9a-f]{64})"', body).group(1)
prefix = re.search(r'strip_prefix = "([^"]+)"', body).group(1)
urls = re.findall(r'"(https://[^"]+\.zip)"', body)
patches = re.findall(r'"@//third_party/xnnpack:([^"]+\.patch)"', body)
print(f"xnn_sha={shlex.quote(sha)}")
print(f"xnn_prefix={shlex.quote(prefix)}")
print("xnn_urls=(" + " ".join(shlex.quote(u) for u in urls) + ")")
print("xnn_patches=(" + " ".join(shlex.quote(p) for p in patches) + ")")
EOF
)"

archive="${work}/xnnpack.zip"
if [[ ! -f "${archive}" ]] ||
   ! echo "${xnn_sha}  ${archive}" | sha256sum -c --status; then
  rm -f "${archive}"
  for url in "${xnn_urls[@]}"; do
    echo "Downloading ${url}"
    if curl -fsSL --retry 3 -o "${archive}" "${url}" &&
       echo "${xnn_sha}  ${archive}" | sha256sum -c --status; then
      break
    fi
    echo "Download failed or checksum did not match; trying the next URL."
    rm -f "${archive}"
  done
  [[ -f "${archive}" ]] || { echo "No XNNPACK URL matched the pinned checksum." >&2; exit 1; }
fi

src="${work}/${xnn_prefix}"
rm -rf "${src}"
unzip -q "${archive}" -d "${work}"
for name in "${xnn_patches[@]}"; do
  echo "Applying ${name}"
  patch -d "${src}" -p1 -s --forward < "${repo}/third_party/xnnpack/${name}"
done

# The probe only needs pthreadpool's header.
pool_commit=15a6644ba1c45f1acc16ac1e883efc3e56c6bed2
pool_sha=df51638a20dd71b6b520827aa99867684f8fc25c792c1cebd116c6f2510da773
mkdir -p "${work}/pthreadpool"
curl -fsSL --retry 3 -o "${work}/pthreadpool/pthreadpool.h" \
  "https://raw.githubusercontent.com/google/pthreadpool/${pool_commit}/include/pthreadpool.h"
echo "${pool_sha}  ${work}/pthreadpool/pthreadpool.h" | sha256sum -c --status

# Every generated file from the patched template must match its generator.
echo "Regenerating kernels from src/qs8-gemm/MRx8c8-avxvnni.c.in"
(
  cd "${src}"
  checked=0
  while read -r line; do
    line="${line% &}"
    out="${line##* -o }"
    args="${line#tools/xngen }"
    args="${args% -o *}"
    # shellcheck disable=SC2086
    python3 tools/xngen ${args} -o "${work}/regen.c"
    if ! cmp -s "${work}/regen.c" "${out}"; then
      echo "Generated file is out of date with the template: ${out}" >&2
      exit 1
    fi
    checked=$((checked + 1))
  done < <(grep -E '^tools/xngen src/qs8-gemm/MRx8c8-avxvnni\.c\.in ' scripts/generate-qs8-gemm.sh)
  if (( checked == 0 )); then
    echo "No kernels were regenerated from the patched template." >&2
    exit 1
  fi
  echo "Template output matches ${checked} generated kernels"
)

flags=(-O3 -mavx2 -mfma -I "${src}" -I "${src}/include" -I "${work}/pthreadpool")
build_and_run() {
  local width="$1" prefix="$2" suffix="$3" symbol="$4" mode="$5"
  local define="LITERT_LM_COFFEELAKE_${width^^}"
  local kernel="${src}/src/${prefix}/gen/${prefix}-1x8c8-minmax-avx2-madd${suffix}.c"
  grep -q "${define}" "${kernel}"
  "${cc}" -std=c11 -DNDEBUG "${flags[@]}" -c "${kernel}" \
    -o "${work}/${prefix}-original.o"
  "${cc}" -std=c11 -DNDEBUG "${flags[@]}" "-D${define}" \
    "-D${symbol}=litert_lm_coffeelake_${width}_probe" -c "${kernel}" \
    -o "${work}/${prefix}-coffeelake.o"
  # shellcheck disable=SC2086
  "${cxx}" -std=c++20 "${flags[@]}" ${mode} "${repo}/tools/benchmark_cpu_${width}.cc" \
    "${work}/${prefix}-original.o" "${work}/${prefix}-coffeelake.o" \
    -o "${work}/${prefix}-probe"
  echo "${prefix}"
  if (( bench )); then
    "${work}/${prefix}-probe"
  else
    "${work}/${prefix}-probe" --check-only
  fi
}

build_and_run qc2w qd8-f32-qc2w-gemm "" \
  xnn_qd8_f32_qc2w_gemm_minmax_ukernel_1x8c8__avx2_madd ""
build_and_run qc2w qs8-qc2w-gemm "" \
  xnn_qs8_qc2w_gemm_minmax_fp32_ukernel_1x8c8__avx2_madd \
  -DQC2W_STATIC_QUANTIZATION
build_and_run qc4w qd8-f32-qc4w-gemm -prfm \
  xnn_qd8_f32_qc4w_gemm_minmax_ukernel_1x8c8__avx2_madd_prfm ""
build_and_run qc4w qs8-qc4w-gemm -prfm \
  xnn_qs8_qc4w_gemm_minmax_fp32_ukernel_1x8c8__avx2_madd_prfm \
  -DQC4W_STATIC_QUANTIZATION
echo "Coffee Lake INT2 and INT4 kernels match the original kernels bit for bit."
