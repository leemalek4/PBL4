from .models.SalMM import SalMM
from .models.SalMM_v2 import SalMM_v2


def build_model(args=None):
    if args.seq_len == 1:
        if args.network == 'salmm':
            model = SalMM()
        elif args.network == 'salmm_v2':
            model = SalMM_v2()

    return model
