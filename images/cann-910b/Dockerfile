FROM l00580095-torch2.10-cann9.1-r1-arm64:r1
LABEL org.opencontainers.image.base.name="l00580095-torch2.10-cann9.1-r1-arm64:r1" \
      org.opencontainers.image.base.digest="sha256:99442d9e494fd9b7c7dd0c666c2598bcd076cf3084429a5f0967d4b6b1472c7f"

USER root
ARG OPS_SHA256=f57d48539e4b33033b81396478ffb757a373e9aa0addc4b99f150d477c14e6aa
RUN --mount=type=bind,source=Ascend-cann-910b-ops_9.1.0_linux-aarch64.run,target=/tmp/Ascend-cann-910b-ops_9.1.0_linux-aarch64.run,readonly \
    set -eu; cd /tmp; export HOME=/root TMPDIR=/tmp; \
    pkg=./Ascend-cann-910b-ops_9.1.0_linux-aarch64.run; \
    printf '%s  %s\n' "$OPS_SHA256" "$pkg" | sha256sum -c -; \
    bash "$pkg" --check; \
    bash "$pkg" --quiet --install --install-for-all --install-path=/usr/local/Ascend; \
    test -s "$ASCEND_OPP_PATH/built-in/op_impl/ai_core/tbe/kernel/config/ascend910b/ops_legacy/gather_v2.json"; \
    printf '%s\n' "$OPS_SHA256" > /etc/ascend-910b-ops.sha256; chmod 644 /etc/ascend-910b-ops.sha256
USER ma-user
