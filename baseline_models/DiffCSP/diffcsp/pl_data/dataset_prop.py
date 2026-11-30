# TopoConnect addition (not part of upstream DiffCSP).
# CrystDataset variant that attaches the two TopoConnect FOM labels (raw
# values; standardisation happens inside CSPDiffusionProp) to each graph.
# Missing labels are NaN and are routed to the null embedding by the model.
import torch

from diffcsp.pl_data.dataset import CrystDataset

PROPS = ("e_coh", "log_rho0_lambda")


class CrystDatasetProp(CrystDataset):
    """Reads e_coh / log_rho0_lambda columns from the CSV alongside the CIF."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._prop_table = {
            p: self.df[p].values if p in self.df.columns else None
            for p in PROPS
        }

    def __getitem__(self, index):
        data = super().__getitem__(index)
        for p in PROPS:
            col = self._prop_table[p]
            val = float("nan") if col is None else float(col[index])
            setattr(data, p, torch.tensor([val], dtype=torch.float))
        return data
