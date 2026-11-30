FROM mambaorg/micromamba:2.0.5
COPY --chown=$MAMBA_USER:$MAMBA_USER resp2_explicit.txt /tmp/spec.txt
RUN micromamba create -n resp2 --yes --file /tmp/spec.txt && micromamba clean --all --yes
ENV PATH=/opt/conda/envs/resp2/bin:$PATH
ENV PSI_SCRATCH=/tmp/psi4scr
RUN mkdir -p /tmp/psi4scr && chmod 1777 /tmp/psi4scr
WORKDIR /work
ENTRYPOINT ["/bin/bash", "-c"]
