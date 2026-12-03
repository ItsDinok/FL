# Image for the cluster runs. Build, push, then import as a squashfs:
#
#   docker build -t itsdinok/fl-experiment:latest .
#   docker push itsdinok/fl-experiment:latest
#   enroot import docker://itsdinok/fl-experiment:latest   # on the cluster
#
# which produces itsdinok+fl-experiment+latest.sqsh, the file the Slurm
# scripts point at.

FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Bake the ImageNet ViT-B/16 weights into the image, so compute nodes
# without internet access can still build the pretrained model.
ENV TORCH_HOME=/opt/torch-cache
RUN python -c "from torchvision.models import vit_b_16, ViT_B_16_Weights; \
vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)" \
    && chmod -R a+rX /opt/torch-cache

ENV PYTHONUNBUFFERED=1 \
    GRPC_VERBOSITY=ERROR \
    XDG_CACHE_HOME=/workspace/.cache

WORKDIR /workspace

CMD ["/bin/bash"]
