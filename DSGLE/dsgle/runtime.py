"""Runtime checks for the native Mamba backend."""


def select_device(name):
    import torch

    device = torch.device(name)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(
            "DSGLE full training/inference requires CUDA and the native mamba-ssm backend. "
            "Use a CUDA-enabled PyTorch installation and --device cuda (or cuda:0).")
    return device
