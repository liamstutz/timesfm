"""Check the backing storage of the returned quantile spread, not process RSS."""
import torch
from real import model
from timesfm.timesfm_2p5 import original_torch, spread_torch

torch.manual_seed(42)
for batch, context, horizon in [(1, 32, 12), (2, 512, 129), (32, 2048, 12)]:
    values = torch.randn(batch, context)
    masks = torch.zeros_like(values, dtype=torch.bool)
    masks[0, :context//4] = True
    results = [m.TimesFM_2p5_200M_torch_module.decode(model.model, horizon, values, masks)
               for m in (original_torch, spread_torch)]
    for x, y in zip(*results):
        if x is None:
            assert y is None
        else:
            assert torch.equal(x, y) and torch.isfinite(x).all()
    print(batch, context, horizon, [row[1].untyped_storage().nbytes() for row in results], flush=True)
