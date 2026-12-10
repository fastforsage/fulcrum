# Собственный ROCm/HIP из исходников — без чужих образов.
#
# Зачем: до сих пор цель `gfx906` основного Dockerfile качала базу
# `mixa3607/rocm-gfx906:10.1-complete` — чужую сборку ROCm на 15 ГБ, в которой
# лежат rocBLAS, hipBLAS, MIOpen, rocFFT и прочее, чего наш движок не вызывает.
# Здесь мы собираем сами и только то, что нужно: HIP-рантайм (libamdhip64 +
# libhsa-runtime64 + libamd_comgr) и компилятор amdclang++, который умеет
# gfx906 — то есть собирать наши `.hsaco`.
#
# Мы НЕ собираем: rocBLAS/Tensile, hipBLAS/hipBLASLt, MIOpen, rocFFT, RCCL,
# composable_kernel, rocprofiler, rocm-smi. Движок зовёт собственное ядро через
# HIP API и BLAS не использует (docs/ROCM-STACK.md §1).
#
# Что внутри (все компоненты — из исходников, тег один на всё):
#   1. ROCm/llvm-project  → clang + lld, цели AMDGPU;X86 (gfx906 поддерживается)
#   2. …/amd/device-libs  → биткод ocml/ockl/oclc/hip для device-side кода
#   3. …/amd/comgr        → libamd_comgr (разбор code object'ов, нужен HIP)
#   4. ROCm/ROCR-Runtime  → libhsa-runtime64 (+ libhsakmt внутри)
#   5. ROCm/HIP           → заголовки HIP
#   6. ROCm/clr           → libamdhip64 (ROCclr), только HIP, без OpenCL
#
# Сборка долгая (LLVM — основной кусок): на 8 ядрах ≈ 60–90 мин, на 4 — 2–3 ч,
# ~25 ГБ места на диске. Поэтому это отдельный образ-фундамент: соберите его
# один раз, дальше `fulcrum:gfx906` собирается поверх за минуты.
#
#   ./scripts/build-rocm-src.sh              # собрать фундамент
#   ./scripts/build-rocm-src.sh --check      # проверить теги/план без сборки
#   docker build -f docker/rocm-hip-src.Dockerfile \
#       --build-arg ROCM_VERSION=rocm-7.2.4 -t fulcrum/rocm-hip-src:rocm-7.2.4 .
#
# ВАЖНО: ни одного `RUN --mount` и heredoc-а — на хостах бывает старый docker
# с legacy-билдером (см. scripts/tests/dockerfile-legacy.sh).

ARG ROCM_VERSION=rocm-7.2.4
ARG BASE=debian:12-slim

# ---------------------------------------------------------------------------
# 1. Сборка: LLVM → device-libs → comgr → HSA → HIP
# ---------------------------------------------------------------------------
FROM ${BASE} AS src

ARG ROCM_VERSION
ARG JOBS=4
ARG ROCM_PREFIX=/opt/rocm

LABEL org.opencontainers.image.title="fulcrum-rocm-hip-src" \
      org.opencontainers.image.description="HIP-рантайм и amdclang++ для gfx906, собранные из исходников ROCm" \
      org.opencontainers.image.source="https://github.com/fastforsage/fulcrum" \
      org.opencontainers.image.licenses="MIT AND NCSA"

ENV DEBIAN_FRONTEND=noninteractive \
    ROCM_PATH=${ROCM_PREFIX} \
    HIP_PATH=${ROCM_PREFIX} \
    HIP_PLATFORM=amd \
    LD_LIBRARY_PATH=${ROCM_PREFIX}/lib

# Зависимости сборки. libelf/libdrm/libnuma — для HSA, python3 — для сборки LLVM,
# perl — обязателен hipamd (`find_package(Perl REQUIRED)`).
RUN set -eux; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        cmake \
        git \
        libdrm-dev \
        libedit-dev \
        libelf-dev \
        libffi-dev \
        libnuma-dev \
        libssl-dev \
        libzstd-dev \
        ninja-build \
        perl \
        pkg-config \
        python3 \
        xz-utils \
        zlib1g-dev; \
    rm -rf /var/lib/apt/lists/*

ENV PATH=${ROCM_PREFIX}/llvm/bin:${ROCM_PREFIX}/bin:${PATH}
WORKDIR /src

# --- 1.1 LLVM: clang + lld, только AMDGPU и X86 ----------------------------
# Тег один на всё дерево ROCm: версии компонентов должны совпадать, иначе
# comgr не соберётся против LLVM (его API меняется от релиза к релизу).
RUN set -eux; \
    git init llvm-project; \
    cd llvm-project; \
    git remote add origin https://github.com/ROCm/llvm-project.git; \
    git fetch --depth 1 origin "refs/tags/${ROCM_VERSION}"; \
    git checkout --detach FETCH_HEAD; \
    git rev-parse HEAD > /src/llvm.rev; \
    rm -rf .git

RUN set -eux; \
    cmake -S llvm-project/llvm -B build/llvm -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=${ROCM_PREFIX}/llvm \
        -DLLVM_ENABLE_PROJECTS="clang;lld" \
        -DLLVM_TARGETS_TO_BUILD="AMDGPU;X86" \
        -DLLVM_ENABLE_ASSERTIONS=OFF \
        -DLLVM_INCLUDE_TESTS=OFF \
        -DLLVM_INCLUDE_EXAMPLES=OFF \
        -DLLVM_INCLUDE_BENCHMARKS=OFF \
        -DLLVM_ENABLE_ZLIB=OFF \
        -DLLVM_ENABLE_ZSTD=OFF \
        -DLLVM_ENABLE_LIBXML2=OFF \
        -DLLVM_ENABLE_TERMINFO=OFF \
        -DLLVM_PARALLEL_LINK_JOBS=1 \
        -DCLANG_ENABLE_STATIC_ANALYZER=OFF \
        -DCLANG_ENABLE_ARCMT=OFF; \
    cmake --build build/llvm -j "${JOBS}"; \
    cmake --install build/llvm; \
    rm -rf build/llvm

# --- 1.2 device-libs: биткод device-side функций (ocml, ockl, oclc, hip) ----
RUN set -eux; \
    cmake -S llvm-project/amd/device-libs -B build/device-libs -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_PREFIX_PATH=${ROCM_PREFIX}/llvm \
        -DCMAKE_INSTALL_PREFIX=${ROCM_PREFIX}; \
    cmake --build build/device-libs -j "${JOBS}"; \
    cmake --install build/device-libs; \
    rm -rf build/device-libs

# --- 1.3 comgr: разбор/линковка code object'ов, нужен HIP-рантайму ---------
RUN set -eux; \
    cmake -S llvm-project/amd/comgr -B build/comgr -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_PREFIX_PATH="${ROCM_PREFIX}/llvm;${ROCM_PREFIX}" \
        -DCMAKE_INSTALL_PREFIX=${ROCM_PREFIX}; \
    cmake --build build/comgr -j "${JOBS}"; \
    cmake --install build/comgr; \
    rm -rf build/comgr

# --- 1.4 ROCR-Runtime: libhsa-runtime64 (внутри — libhsakmt) ----------------
RUN set -eux; \
    git init rocr; \
    cd rocr; \
    git remote add origin https://github.com/ROCm/ROCR-Runtime.git; \
    git fetch --depth 1 origin "refs/tags/${ROCM_VERSION}"; \
    git checkout --detach FETCH_HEAD; \
    git rev-parse HEAD > /src/rocr.rev; \
    rm -rf .git; \
    cd /src; \
    cmake -S rocr -B build/rocr -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=${ROCM_PREFIX} \
        -DBUILD_SHARED_LIBS=ON; \
    cmake --build build/rocr -j "${JOBS}"; \
    cmake --install build/rocr; \
    rm -rf build/rocr

# --- 1.5 HIP: заголовки (их ставит hipamd из этого дерева) ------------------
RUN set -eux; \
    git init hip; \
    cd hip; \
    git remote add origin https://github.com/ROCm/HIP.git; \
    git fetch --depth 1 origin "refs/tags/${ROCM_VERSION}"; \
    git checkout --detach FETCH_HEAD; \
    git rev-parse HEAD > /src/hip.rev; \
    rm -rf .git; \
    cd /src; \
    mkdir -p ${ROCM_PREFIX}/include; \
    cp -a hip/include/hip ${ROCM_PREFIX}/include/

# --- 1.6 clr: HIP-рантайм (ROCclr). OpenCL не собираем ---------------------
RUN set -eux; \
    git init clr; \
    cd clr; \
    git remote add origin https://github.com/ROCm/clr.git; \
    git fetch --depth 1 origin "refs/tags/${ROCM_VERSION}"; \
    git checkout --detach FETCH_HEAD; \
    git rev-parse HEAD > /src/clr.rev; \
    rm -rf .git; \
    cd /src; \
    cmake -S clr -B build/clr -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=${ROCM_PREFIX} \
        -DCMAKE_PREFIX_PATH=${ROCM_PREFIX} \
        -DCLR_BUILD_HIP=ON \
        -DCLR_BUILD_OCL=OFF \
        -DHIP_PLATFORM=amd \
        -DHIP_COMMON_DIR=/src/hip; \
    cmake --build build/clr -j "${JOBS}"; \
    cmake --install build/clr; \
    rm -rf build

# --- 1.7 Провенанс: какие коммиты легли в образ (воспроизводимость) ---------
RUN set -eux; \
    { echo "ROCm ${ROCM_VERSION}, сборка из исходников"; \
      for f in /src/*.rev; do printf '  %-5s %s\n' "$(basename "$f" .rev)" "$(cat "$f")"; done; } \
        > ${ROCM_PREFIX}/rocm-src-revisions.txt; \
    cat ${ROCM_PREFIX}/rocm-src-revisions.txt

# --- 1.8 Проводка для clang: amdclang++ + биткод в каталоге ресурсов --------
# Наши скрипты ищут `hipcc`|`amdclang++`|`clang++`; amdclang++ — это clang++,
# переименованный как в ROCm. Биткод device-libs кладём туда, где clang ищет
# его сам (`<resource-dir>/lib/amdgcn/bitcode`), иначе `--genco` не найдёт ocml.
RUN set -eux; \
    mkdir -p ${ROCM_PREFIX}/bin; \
    ln -sf ${ROCM_PREFIX}/llvm/bin/clang++ ${ROCM_PREFIX}/bin/amdclang++; \
    ln -sf ${ROCM_PREFIX}/llvm/bin/clang    ${ROCM_PREFIX}/bin/amdclang; \
    res="$(${ROCM_PREFIX}/llvm/bin/clang -print-resource-dir)"; \
    bc="$(find ${ROCM_PREFIX} -name ocml.bc -print -quit)"; \
    [ -n "$bc" ] || { echo "биткод device-libs не найден — clang не соберёт ядро" >&2; exit 1; }; \
    src_bc="$(dirname "$bc")"; \
    mkdir -p "${res}/lib/amdgcn/bitcode"; \
    cp -a "$src_bc"/. "${res}/lib/amdgcn/bitcode"/; \
    echo "bitcode ${src_bc} → ${res}/lib/amdgcn/bitcode"

# --- 1.9 Смоук-тест прямо в сборке: наше ядро под gfx906 -------------------
# Если LLVM собран без gfx906 или биткод не на месте — падаем здесь, а не
# у пользователя на первом запуске.
COPY crates/fulcrum-runtime/kernels/hip/gemv_f32.hip /tmp/gemv_f32.hip
RUN set -eux; \
    ${ROCM_PREFIX}/bin/amdclang++ --genco -O3 --offload-arch=gfx906 \
        -o /tmp/gemv_f32.hsaco /tmp/gemv_f32.hip; \
    size="$(wc -c < /tmp/gemv_f32.hsaco)"; \
    echo "hsaco для gfx906 собран: ${size} Б"; \
    [ "${size}" -gt 1024 ] || { echo "hsaco подозрительно мал" >&2; exit 1; }

# ---------------------------------------------------------------------------
# 2. Чистый образ-фундамент: только рантайм-зависимости + /opt/rocm
# ---------------------------------------------------------------------------
FROM ${BASE} AS rocm

ARG ROCM_VERSION
ARG ROCM_PREFIX=/opt/rocm

LABEL org.opencontainers.image.title="fulcrum-rocm-hip-src" \
      org.opencontainers.image.description="HIP-рантайм и amdclang++ для gfx906, собранные из исходников ROCm" \
      org.opencontainers.image.source="https://github.com/fastforsage/fulcrum" \
      org.opencontainers.image.licenses="MIT AND NCSA"

ENV DEBIAN_FRONTEND=noninteractive \
    ROCM_PATH=${ROCM_PREFIX} \
    HIP_PATH=${ROCM_PREFIX} \
    HIP_PLATFORM=amd \
    LD_LIBRARY_PATH=${ROCM_PREFIX}/lib \
    PATH=${ROCM_PREFIX}/bin:${ROCM_PREFIX}/llvm/bin:${PATH}

# Рантайм-зависимости libamdhip64: libhsa-runtime64 (в нём libhsakmt → libdrm,
# libnuma, libelf), libamd_comgr, libstdc++.
RUN set -eux; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
        ca-certificates \
        libdrm2 \
        libelf1 \
        libnuma1 \
        libpciaccess0 \
        libstdc++6 \
        zlib1g; \
    rm -rf /var/lib/apt/lists/*

COPY --from=src ${ROCM_PREFIX} ${ROCM_PREFIX}

# Что получилось — видно в логе сборки, а не только «docker images».
RUN set -eux; \
    ls -l ${ROCM_PREFIX}/lib/libamdhip64.so* ${ROCM_PREFIX}/lib/libhsa-runtime64.so* ${ROCM_PREFIX}/lib/libamd_comgr.so*; \
    ${ROCM_PREFIX}/llvm/bin/clang++ --version | head -1; \
    du -sh ${ROCM_PREFIX}

# Смоук ещё раз, уже в чистом образе: ничего не потерялось при копировании.
COPY crates/fulcrum-runtime/kernels/hip/gemv_f32.hip /tmp/gemv_f32.hip
RUN set -eux; \
    ${ROCM_PREFIX}/bin/amdclang++ --genco -O3 --offload-arch=gfx906 \
        -o /tmp/gemv_f32.hsaco /tmp/gemv_f32.hip; \
    echo "готово: $(wc -c < /tmp/gemv_f32.hsaco) Б, ROCm ${ROCM_VERSION} из исходников"
